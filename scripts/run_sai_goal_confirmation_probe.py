"""SAI-41A manual resource probe on OLD development video, without new-panel predictions."""
import argparse
import gc
import math
from pathlib import Path
import time

import numpy as np
import torch

import prepare_sai_goal_confirmation as frozen
import cache_sai_goal_frame_full as bank_source
from cache_sai_goal_data import make_extractor
from video_event_highlights.data.clips import transform_frames
from video_event_highlights.features.native_batch import extract_native_batch
from video_event_highlights.features.preprocessing_reuse import SpatialFrameReuse
from video_event_highlights.video.sequential import SequentialWindows

ROOT,runner=frozen.ROOT,frozen.runner
WORK=ROOT/'runs/sai-goal-confirmation-probe'
BUDGET=ROOT/'configs/goal-confirmation-probe-budget.json'
DIMENSIONS={'resnet18':512,'x3d_s':2048,'slowfast_r50':2304}


def verify_freeze():
    plan=runner.read_json(frozen.WORK/'plan.json');proof=runner.read_json(frozen.WORK/'verification.json')
    if proof['protocol_sha256']!=runner.digest(frozen.WORK/'plan.json') or proof['candidate_count']!=8:
        raise ValueError('Candidate freeze not verified')
    for path,sha in plan['provenance'].items():
        if runner.digest(ROOT/path)!=sha: raise ValueError('Frozen source changed: '+path)
    return plan


def prepare():
    freeze=verify_freeze();budget=runner.read_json(BUDGET)
    old=runner.read_json(ROOT/'runs/sai-goal-combinations/plan.json')
    source=old['grouped'][old['half_order'][0]]
    rows=[r for r in source if budget['probe_start_ms']<=r['start_ms']<budget['probe_start_ms']+budget['probe_windows']*1000]
    if len(rows)!=budget['probe_windows'] or rows[0]['match_id'] not in freeze['development_matches']:
        raise ValueError('Resource inputs must be fixed old-development windows')
    layouts={};bytes_total=0
    for family in DIMENSIONS:
        config,_=bank_source.configs(family)
        keys,indices=bank_source.layout(rows,family,config)
        total_keys=0
        for video in freeze['confirmation_metadata']:
            all_keys,_=bank_source.layout(frozen.metadata_rows(video),family,config)
            total_keys+=len(all_keys)
        layouts[family]={'probe_unique_keys':len(keys),'confirmation_unique_keys':total_keys,
            'index_shape':list(indices.shape)}
        bytes_total+=(total_keys+12)*DIMENSIONS[family]*4
    paths=[Path(__file__),BUDGET,ROOT/'tests/test_goal_confirmation.py',
        frozen.WORK/'plan.json',frozen.WORK/'verification.json',ROOT/'scripts/cache_sai_goal_frame_full.py',
        ROOT/'scripts/cache_sai_goal_data.py',ROOT/'src/video_event_highlights/features/native_batch.py',
        ROOT/'src/video_event_highlights/features/preprocessing_reuse.py',ROOT/'src/video_event_highlights/features/full_frame_reuse.py',
        ROOT/'src/video_event_highlights/data/clips.py',ROOT/'src/video_event_highlights/video/sequential.py',
        ROOT/'src/video_event_highlights/features/resnet.py',ROOT/'src/video_event_highlights/features/video_models.py']
    return {'stage':'SAI-41A-resource-only','budget':budget,'freeze_sha256':runner.digest(frozen.WORK/'plan.json'),
        'old_development_rows':rows,'layouts':layouts,'nominal_confirmation_embedding_bank_bytes':bytes_total,
        'scope':'60 old-development windows/1s grid,32s context; deduplicated FP32 embedding banks. Shared ResNet crop for pooling+Transformer, X3D crop, SlowFast full-frame. Both frozen candidate lanes. No training/quality/new-panel predictions.',
        'forecast_limitations':'Embedding-bank and head timings only. Audio extraction/inference, filesystem writes, missing-PTS retries and long-run heat not measured. Extrapolation from one source is provisional; not a full-run budget authorization.',
        'confirmation_predictions_created':False,'confirmation_labels_used':False,'test_used':False,
        'provenance':{p.relative_to(ROOT).as_posix():runner.digest(p) for p in paths}}


def crop_bank(model,family,path,keys,duration,config,profile,guard):
    if family=='slowfast_r50':
        return bank_source.bank_chunk(model,family,path,keys,duration,config,profile,guard)[:2]
    intervals=[(k-.5,k+.5) for k in keys] if family=='resnet18' else keys
    frames=1 if family=='resnet18' else config[family]['frames']
    outputs=[];size=16 if family=='resnet18' else profile[family]['native_batch_size']
    spatial=None if family=='resnet18' else SpatialFrameReuse(config,family,profile['max_cache_bytes'])
    with SequentialWindows(path,intervals,duration,frames) as decoder:
        clips=iter(decoder)
        for start in range(0,len(keys),size):
            guard.check();batch=[next(clips) for _ in keys[start:start+size]]
            if any(any(c.padded) for c in batch): raise ValueError('Unexpected probe padding; no silent replacement')
            if family=='resnet18': outputs.append(model(transform_frames(np.concatenate([c.frames for c in batch]),config)))
            else: outputs.append(extract_native_batch(model,[spatial(c) for c in batch]))
    values=torch.cat(outputs)
    return values,torch.ones(len(keys),dtype=torch.bool)


def measure(plan,freeze,family,guard):
    rows=plan['old_development_rows'];row=rows[0];dataset=ROOT/freeze['dataset_root']
    source=bank_source.check_source(dataset,row)
    config,profile=bank_source.configs(family);keys,indices=bank_source.layout(rows,family,config)
    model=make_extractor(family)
    crop_bank(model,family,source,keys[:2],row['duration_ms'],config,profile,guard)  # excluded warmup
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    values=[];usable=[]
    for start in range(0,len(keys),plan['budget']['bank_chunk_size']):
        guard.check(boundary=True)
        chunk,ok=crop_bank(model,family,source,keys[start:start+plan['budget']['bank_chunk_size']],row['duration_ms'],config,profile,guard)
        values.append(chunk);usable.append(ok)
        print(f'SAI-41A {family}: bank {min(start+plan["budget"]["bank_chunk_size"],len(keys))}/{len(keys)}',flush=True)
    torch.cuda.synchronize();seconds=time.monotonic()-started
    bank=torch.cat([torch.zeros(1,DIMENSIONS[family]),*values]);ok=torch.cat([torch.zeros(1,dtype=torch.bool),*usable])
    x=bank[indices];mask=~ok[indices]
    flank=8 if family=='resnet18' else 1
    if mask[:,flank:-flank].any(): raise ValueError('Missing central probe tokens')
    for section in (slice(0,flank),slice(-flank,None)): mask[:,section]=mask[:,section].any(1,keepdim=True)
    x[mask]=0
    if not torch.isfinite(x).all(): raise ValueError('Nonfinite probe features')
    heads_started=time.monotonic();head_shapes={}
    names={'resnet18':('resnet-pooling','resnet-transformer'),'x3d_s':('x3d',),'slowfast_r50':('slowfast',)}[family]
    for cid,candidate in freeze['candidates'].items():
        if candidate['model'] not in names: continue
        guard.check();head=frozen.load_head(candidate).cuda()
        with torch.inference_mode():
            prediction=head(x.cuda(),mask.cuda())[:,0:1].sigmoid()
        if prediction.shape!=(len(rows),1) or not torch.isfinite(prediction).all(): raise ValueError('Invalid probe Goal outputs')
        head_shapes[cid]=list(prediction.shape)
        del head,prediction
    torch.cuda.synchronize();head_seconds=time.monotonic()-heads_started
    result={'family':family,'unique_keys':len(keys),'windows':len(rows),'bank_seconds':seconds,
        'head_seconds_including_strict_load':head_seconds,'head_shapes':head_shapes,
        'projected_confirmation_bank_seconds':seconds*plan['layouts'][family]['confirmation_unique_keys']/len(keys),
        'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved(),
        'quality_measured':False,'predictions_saved':False}
    del model,x,mask,bank;gc.collect();torch.cuda.empty_cache()
    return result


def run_cases(plan,freeze,guard):
    reports={}
    for family in DIMENSIONS:
        guard.check(boundary=True);path=WORK/f'{family}.json';sid=frozen.identity([plan,family])
        if not path.exists(): runner.atomic_json(path,{'identity':sid,**measure(plan,freeze,family,guard)})
        reports[family]=runner.read_json(path)
        if reports[family]['identity']!=sid: raise ValueError('Wrong completed probe identity')
    return reports


def main():
    parser=argparse.ArgumentParser(description=__doc__);action=parser.add_mutually_exclusive_group()
    action.add_argument('--check',action='store_true');action.add_argument('--resume',action='store_true')
    parser.add_argument('--session-minutes',type=float);args=parser.parse_args()
    if not args.check and (args.session_minutes is None or not math.isfinite(args.session_minutes) or args.session_minutes<=0): parser.error('Specify positive --session-minutes')
    runner.torch=torch;torch.set_num_threads(1);WORK.mkdir(parents=True,exist_ok=True)
    with runner.locked_session(WORK,args.resume):
        plan=prepare();runner.frozen_json(WORK/'plan.json',plan)
        if args.check:
            if torch.cuda.is_initialized(): raise ValueError('CPU preparation initialized CUDA')
            runner.atomic_json(WORK/'preparation-verification.json',{'protocol_sha256':runner.digest(WORK/'plan.json'),
                'layouts_verified':True,'gpu_used':False,'confirmation_predictions_created':False})
            print(f'SAI-41A CPU preparation complete: {WORK/"preparation-verification.json"}');return
        proof=runner.read_json(WORK/'preparation-verification.json')
        if proof['protocol_sha256']!=runner.digest(WORK/'plan.json'): raise ValueError('Preparation changed')
        frozen.transfer.previous.seed_everything(plan['budget']['seed'])
        freeze=verify_freeze()
        if not torch.cuda.is_available() or torch.cuda.get_device_name()!=freeze['environment']['gpu']: raise ValueError('Approved local GPU required')
        guard=frozen.transfer.combined.ArtifactBudget(plan['budget'],args.session_minutes,work=WORK,budget_file=BUDGET)
        try:
            reports=run_cases(plan,freeze,guard)
            runner.atomic_json(WORK/'summary.json',{'cases':reports,
                'projected_confirmation_bank_seconds':sum(r['projected_confirmation_bank_seconds'] for r in reports.values()),
                'nominal_confirmation_bank_bytes':plan['nominal_confirmation_embedding_bank_bytes'],
                'forecast_limitations':plan['forecast_limitations'],'confirmation_predictions_created':False,'test_used':False})
            print(f'SAI-41A resource probe complete: {WORK/"summary.json"}',flush=True)
        except runner.StopRun as error: print(str(error),flush=True)
        finally:guard.close()


if __name__=='__main__':main()
