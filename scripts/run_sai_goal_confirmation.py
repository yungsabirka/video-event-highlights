"""SAI-41B: manual resumable frozen Goal confirmation, no training or refitting."""
import argparse
import gc
import importlib.metadata
import math
from pathlib import Path
import shutil

import numpy as np
import torch

import run_sai_goal_confirmation_probe as probe
from video_event_highlights.data.protocol import normalise_events

frozen,runner,ROOT=probe.frozen,probe.runner,probe.ROOT
WORK=ROOT/'runs/sai-goal-confirmation'
BUDGET=ROOT/'configs/goal-confirmation-budget.json'
audio=frozen.transfer.audio


class ArtifactBudget(runner.Budget):
    def save(self,path,payload):
        data=runner.tensor_bytes(payload)
        used=sum(p.stat().st_size for p in self.work.rglob('*') if p.is_file())
        if used+len(data)>self.cache_cap:raise runner.StopRun('SAI-41 total artifact limit reached')
        if shutil.disk_usage(self.work).free<len(data)+256*2**20:raise runner.StopRun('Insufficient free disk space')
        self.check();runner.atomic_bytes(path,data)
        runner.atomic_json(sidecar(path),{'sha256':runner.digest(path)})
        self.cache_used=sum(p.stat().st_size for p in (self.work/'cache').rglob('*') if p.is_file())


def sidecar(path):return path.with_suffix(path.suffix+'.sha.json')


def existing(path,sid):
    if not path.exists() or not sidecar(path).exists():return None
    if runner.digest(path)!=runner.read_json(sidecar(path))['sha256']:raise ValueError(f'Checkpoint bytes changed: {path}')
    value=runner.load_tensor(path)
    if value['identity']!=sid:raise ValueError(f'Checkpoint identity changed: {path}')
    return value


def prepare():
    freeze=probe.verify_freeze();proof=runner.read_json(probe.WORK/'verification.json')
    if not proof['all_three_cases_verified']:raise ValueError('Audit resource probe first')
    for path,sha in proof['artifact_sha256'].items():
        if runner.digest(probe.WORK/path)!=sha:raise ValueError('Resource evidence changed')
    resource_plan=runner.read_json(probe.WORK/'plan.json')
    for path,sha in resource_plan['provenance'].items():
        if runner.digest(ROOT/path)!=sha:raise ValueError('Measured extraction implementation changed: '+path)
    for name,version in freeze['environment'].get('packages',{}).items():
        if importlib.metadata.version(name)!=version:raise ValueError('Frozen package changed: '+name)
    budget=runner.read_json(BUDGET)
    if budget['bank_chunk_size']!=64:raise ValueError('Keep measured bank recipe')
    task=frozen.transfer.base.previous.matched.toml('task.toml')
    labels=ROOT/freeze['dataset_root']/task['dataset']['validation_manifest']
    old=runner.read_json(frozen.transfer.WORK/'plan.json')
    if runner.digest(labels)!=old['provenance'][labels.relative_to(ROOT).as_posix()]:raise ValueError('Annotation manifest changed')
    videos=freeze['confirmation_metadata'];layouts={};count=0
    for video in videos:
        source=probe.bank_source.check_source(ROOT/freeze['dataset_root'],video)
        if source.stat().st_size!=video['bytes']:raise ValueError('Confirmation video size changed')
        count+=len(frozen.metadata_rows(video))
    for family in probe.DIMENSIONS:
        config,_=probe.bank_source.configs(family)
        layouts[family]=sum(len(probe.bank_source.layout(frozen.metadata_rows(v),family,config)[0]) for v in videos)
    resource=runner.read_json(probe.WORK/'summary.json')
    if layouts!={k:v['confirmation_unique_keys'] for k,v in runner.read_json(probe.WORK/'plan.json')['layouts'].items()}:
        raise ValueError('Confirmation schedule changed from forecast')
    paths=[Path(__file__),BUDGET,ROOT/'tests/test_goal_confirmation_full.py',probe.WORK/'verification.json',
        probe.WORK/'summary.json',Path(probe.__file__),labels,ROOT/'scripts/evaluate_sai19_validation_postprocessing.py',
        ROOT/'scripts/evaluate_sai19_spotting.py',ROOT/'scripts/run_sai19.py',
        ROOT/'runs/sai-goal-combinations/plan.json',ROOT/'src/video_event_highlights/data/protocol.py']
    plan={'stage':'SAI-41B-frozen-Goal-confirmation','budget':budget,'candidate_freeze_sha256':runner.digest(frozen.WORK/'plan.json'),
        'videos':videos,'windows':count,'layouts':layouts,'dataset_root':freeze['dataset_root'],
        'labels_path':labels.relative_to(ROOT).as_posix(),
        'forecast':{'bank_seconds':resource['projected_confirmation_bank_seconds'],
            'nominal_bank_bytes':resource['nominal_confirmation_bank_bytes'],
            'expected_active_hours':[7,10],'hard_cap_hours':12,
            'unmeasured_allowance':'Audio/offset/heads/I/O/retries and long-run speed variation. Prediction is provisional, not guaranteed.'},
        'metrics':{'class':'Goal','primary':'max_1_fp_per_match','matching_radius_ms':2500,
            'local_tight_delta_seconds':runner.read_json(ROOT/'runs/sai-goal-combinations/plan.json')['deltas'],
            'thresholds_and_audio_weights':'Frozen old-development values; never fit on confirmation. FP budget not a guarantee.'},
        'resume':'Durable SHA-checked64-key embedding chunks and128-window audio chunks; saved head/offset scores per half. Interrupted unfinished chunk/half score repeats. No model training.',
        'test_used':False,'new_training':False,'confirmation_labels_used_for_fitting':False,
        'annotation_policy':'Read Goal truth only during final report, after all frozen scores exist. Keep all26 references, no event/window removal.',
        'provenance':{p.relative_to(ROOT).as_posix():runner.digest(p) for p in paths}}
    plan['provenance'].update(resource_plan['provenance'])
    return freeze,plan


def valid_scores(x,count):
    if x.shape!=(count,1) or x.dtype!=torch.float32 or not torch.isfinite(x).all() or bool(((x<0)|(x>1)).any()):
        raise ValueError('Invalid Goal probabilities')


def extract_bank(model,family,source,keys,duration,config,profile,guard):
    try:
        values,ok=probe.crop_bank(model,family,source,keys,duration,config,profile,guard)
        return values,ok
    except probe.bank_source.DecodeError as error:
        if str(error)!='No frame within requested timestamp tolerance':raise
        values=torch.zeros(len(keys),probe.DIMENSIONS[family]);ok=torch.zeros(len(keys),dtype=torch.bool)
        for i,key in enumerate(keys):
            guard.check()
            try:features,available=probe.crop_bank(model,family,source,[key],duration,config,profile,guard)
            except probe.bank_source.DecodeError as individual:
                if str(individual)!='No frame within requested timestamp tolerance':raise
            else:values[i]=features[0];ok[i]=available[0]
        return values,ok


def half_audio(freeze,plan,rows,half,guard,run_id,device='cuda'):
    model=None;values=[];availability=[]
    try:
        for start in range(0,len(rows),plan['budget']['audio_chunk_windows']):
            guard.check(boundary=True);part=rows[start:start+plan['budget']['audio_chunk_windows']]
            path=WORK/'cache/audio'/f'half-{half:02d}'/f'{start:06d}.pt'
            sid=frozen.identity([run_id,'audio',half,start]);payload=existing(path,sid)
            if payload is None:
                if model is None:
                    model=audio.GoalAudio();model.load_state_dict(runner.load_tensor(ROOT/freeze['audio']['path'])['model'],strict=True)
                    model=model.to(device).eval()
                spectra,usable=audio.extract(ROOT/plan['dataset_root']/rows[0]['video_path'],part,audio.LogMel(),guard)
                scores=audio.score_audio(model,spectra,usable,plan['budget']['head_batch_size'],guard)
                payload={'identity':sid,'scores':scores,'usable':usable}
                guard.save(path,payload)
                print(f'SAI-41B audio half {half+1}/12: {min(start+len(part),len(rows))}/{len(rows)}',flush=True)
            valid_scores(payload['scores'],len(part))
            if payload['usable'].shape!=(len(part),) or payload['usable'].dtype!=torch.bool:raise ValueError('Bad audio mask')
            values.append(payload['scores']);availability.append(payload['usable'])
        return torch.cat(values),torch.cat(availability)
    finally:
        del model;gc.collect()
        if device=='cuda':torch.cuda.empty_cache()


def half_features(freeze,plan,rows,family,half,guard,run_id):
    config,profile=probe.bank_source.configs(family);keys,indices=probe.bank_source.layout(rows,family,config)
    source=probe.bank_source.check_source(ROOT/plan['dataset_root'],rows[0]);model=None
    bank=torch.zeros(1+len(keys),probe.DIMENSIONS[family]);usable=torch.zeros(1+len(keys),dtype=torch.bool)
    try:
        for start in range(0,len(keys),plan['budget']['bank_chunk_size']):
            guard.check(boundary=True);part=keys[start:start+plan['budget']['bank_chunk_size']]
            serialized=[list(k) if isinstance(k,tuple) else k for k in part]
            path=WORK/'cache/banks'/family/f'half-{half:02d}'/f'{start:06d}.pt'
            sid=frozen.identity([run_id,family,half,start]);payload=existing(path,sid)
            if payload is None:
                if model is None:model=probe.make_extractor(family)
                features,ok=extract_bank(model,family,source,part,rows[0]['duration_ms'],config,profile,guard)
                payload={'identity':sid,'keys':serialized,'features':features,'usable':ok};guard.save(path,payload)
                if start%256==0 or start+len(part)==len(keys):
                    print(f'SAI-41B {family} half {half+1}/12: bank {start+len(part)}/{len(keys)}',flush=True)
            probe.bank_source.valid_features(payload['features'],~payload['usable'],len(part),probe.DIMENSIONS[family])
            if payload['keys']!=serialized:raise ValueError('Token order changed')
            bank[start+1:start+1+len(part)]=payload['features'];usable[start+1:start+1+len(part)]=payload['usable']
        return assemble(bank,usable,indices,family)
    finally:
        del model;gc.collect();torch.cuda.empty_cache()


def assemble(bank,usable,indices,family):
    mask=~usable[indices];flank=8 if family=='resnet18' else 1
    if mask[:,flank:-flank].any():raise ValueError('Unavailable central token; stop without removing windows/events')
    for section in (slice(0,flank),slice(-flank,None)):mask[:,section]=mask[:,section].any(1,keepdim=True)
    features=bank[indices];features[mask]=0
    return features,mask


def half_heads(freeze,plan,features,mask,family,half,guard,run_id,device='cuda'):
    for cid,candidate in freeze['candidates'].items():
        if frozen.transfer.base.context32.family_for(candidate['model'])!=family:continue
        guard.check(boundary=True);path=WORK/'cache/scores'/cid/f'half-{half:02d}.pt';sid=frozen.identity([run_id,cid,half])
        if existing(path,sid) is not None:continue
        model=frozen.load_head(candidate).to(device);scores=[]
        with torch.inference_mode():
            for start in range(0,len(features),plan['budget']['head_batch_size']):
                guard.check(boundary=True)
                scores.append(model(features[start:start+plan['budget']['head_batch_size']].to(device),mask[start:start+plan['budget']['head_batch_size']].to(device))[:,:1].sigmoid().cpu())
        values=torch.cat(scores);valid_scores(values,len(features));guard.save(path,{'identity':sid,'scores':values})
        del model;print(f'SAI-41B scores {cid} half {half+1}/12 saved',flush=True)
    if family=='resnet18':
        path=WORK/'cache/offsets'/f'half-{half:02d}.pt';sid=frozen.identity([run_id,'offset',half])
        if existing(path,sid) is None:
            model=frozen.offset.make_head('resnet18',freeze['offset']['budget']).to(device).eval()
            model.load_state_dict(runner.load_tensor(ROOT/freeze['offset']['path'])['model'],strict=True)
            values=frozen.offset.predict(model,(features,mask),plan['budget']['head_batch_size'],guard)
            guard.save(path,{'identity':sid,'offsets_ms':values});del model
    gc.collect()
    if device=='cuda':torch.cuda.empty_cache()


def half_done(freeze,family,half,run_id):
    for cid,c in freeze['candidates'].items():
        if frozen.transfer.base.context32.family_for(c['model'])==family and existing(WORK/'cache/scores'/cid/f'half-{half:02d}.pt',frozen.identity([run_id,cid,half])) is None:return False
    return family!='resnet18' or existing(WORK/'cache/offsets'/f'half-{half:02d}.pt',frozen.identity([run_id,'offset',half])) is not None


def evaluate_fixed(grouped,truth,values,sound,usable,shifts,candidate,deltas):
    by_video={v:r[0]['match_id'] for v,r in grouped.items()};reports={}
    for mode,point in candidate['modes'].items():
        mixed=np.where(usable,(1-point['audio_weight'])*values+point['audio_weight']*sound,values)
        offsets=shifts if point['offset_regressor'] else np.zeros_like(values)
        predictions=frozen.screening.candidates(grouped,mixed,point['variant'],offsets)
        policies={}
        for policy,threshold in point['thresholds'].items():
            counts=audio.evaluate(predictions,truth,threshold);tp,fp,fn=[counts[k] for k in ('tp','fp','fn')]
            policies[policy]={'threshold':threshold,**counts,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                'precision':tp/(tp+fp) if tp+fp else 0.,'recall':tp/(tp+fn) if tp+fn else 0.,'fp_per_match':fp/len(set(by_video.values()))}
        primary=point['thresholds']['max_1_fp_per_match']
        detailed=audio.summarize({'Goal':predictions},{'Goal':truth},{'Goal':primary},deltas,by_video)
        reports[mode]={'frozen_audio_weight':point['audio_weight'],'policies':policies,
            'local_tight_ap':detailed['local_tight_average_map'],'per_match_primary':detailed['matches'],
            'event_details':detailed['classes']['Goal']}
    return reports


def final_reports(freeze,plan,guard,run_id):
    grouped={v['video_path']:frozen.metadata_rows(v) for v in plan['videos']};scores={};audio_scores=[];usable=[];shifts=[]
    for half,rows in enumerate(grouped.values()):
        guard.check(boundary=True)
        a,b=half_audio(freeze,plan,rows,half,guard,run_id);audio_scores.append(a);usable.append(b)
        off=existing(WORK/'cache/offsets'/f'half-{half:02d}.pt',frozen.identity([run_id,'offset',half]))
        if off is None:raise ValueError('Complete offsets before evaluation')
        shifts.append(off['offsets_ms'])
    for cid in freeze['candidates']:
        chunks=[]
        for half,rows in enumerate(grouped.values()):
            p=existing(WORK/'cache/scores'/cid/f'half-{half:02d}.pt',frozen.identity([run_id,cid,half]))
            if p is None:raise ValueError('Complete every candidate before opening truth')
            valid_scores(p['scores'],len(rows));chunks.append(p['scores'])
        scores[cid]=torch.cat(chunks).double().numpy()
    # First new-panel label read happens only here, with all frozen scores present.
    truth={v:[] for v in grouped};found=set()
    for item in runner.read_json(ROOT/plan['labels_path'])['data']:
        video=item['inputs'][0]['path']
        if video in grouped:
            found.add(video)
            events,_=normalise_events(item['events'],grouped[video][0]['duration_ms'])
            truth[video]=sorted({e['position_ms'] for e in events if e['head']=='action' and e['label']=='Goal'})
    if found!=set(grouped) or sum(map(len,truth.values()))!=26:raise ValueError('Expected all12 halves and26 predeclared Goal references')
    sound=torch.cat(audio_scores).double().numpy();available=torch.cat(usable).numpy()[:,None];shift=torch.cat(shifts).double().numpy()
    reports={}
    for cid,candidate in freeze['candidates'].items():
        guard.check(boundary=True);path=WORK/'reports'/f'{cid}.json'
        results=evaluate_fixed(grouped,truth,scores[cid],sound,available,shift,candidate,plan['metrics']['local_tight_delta_seconds'])
        runner.atomic_json(path,{'identity':run_id,'candidate':cid,'lane':candidate['lane'],'results':results,
            'thresholds_refitted':False,'test_used':False})
        reports[cid]={'path':path.relative_to(ROOT).as_posix(),'sha256':runner.digest(path)}
    runner.atomic_json(WORK/'summary.json',{'identity':run_id,'reports':reports,'all_eight_candidates_complete':True,
        'support':26,'matches':6,'audio_usable_windows':int(available.sum()),'windows':plan['windows'],
        'thresholds_refitted':False,'new_training':False,'test_used':False})


def main():
    parser=argparse.ArgumentParser(description=__doc__);action=parser.add_mutually_exclusive_group()
    action.add_argument('--check',action='store_true');action.add_argument('--resume',action='store_true')
    parser.add_argument('--session-minutes',type=float);args=parser.parse_args()
    if not args.check and (args.session_minutes is None or not math.isfinite(args.session_minutes) or args.session_minutes<=0):parser.error('Specify positive --session-minutes')
    runner.torch=torch;torch.set_num_threads(1);WORK.mkdir(parents=True,exist_ok=True)
    with runner.locked_session(WORK,args.resume):
        freeze,plan=prepare();runner.frozen_json(WORK/'plan.json',plan)
        if args.check:
            if torch.cuda.is_initialized():raise ValueError('CPU preparation initialized CUDA')
            runner.atomic_json(WORK/'preparation-verification.json',{'protocol_sha256':runner.digest(WORK/'plan.json'),
                'gpu_used':False,'new_confirmation_scores_created':False,'confirmation_labels_used_for_fitting':False})
            print(f'SAI-41B CPU preparation complete: {WORK/"preparation-verification.json"}');return
        if runner.read_json(WORK/'preparation-verification.json')['protocol_sha256']!=runner.digest(WORK/'plan.json'):raise ValueError('Preparation proof changed')
        frozen.transfer.previous.seed_everything(plan['budget']['seed'])
        if not torch.cuda.is_available() or torch.cuda.get_device_name()!=freeze['environment']['gpu'] or str(torch.__version__)!=freeze['environment']['torch']:raise ValueError('Frozen local environment required')
        guard=ArtifactBudget(plan['budget'],args.session_minutes,work=WORK,budget_file=BUDGET);run_id=frozen.identity(plan)
        try:
            guard.check(boundary=True)
            if (WORK/'summary.json').exists():
                summary=runner.read_json(WORK/'summary.json')
                if summary['identity']!=run_id or not summary['all_eight_candidates_complete']:raise ValueError('Wrong completed summary')
                for report in summary['reports'].values():
                    if runner.digest(ROOT/report['path'])!=report['sha256']:raise ValueError('Completed report changed')
                print('SAI-41B already complete');return
            remaining=max(0,plan['forecast']['nominal_bank_bytes']-guard.cache_used)
            if shutil.disk_usage(WORK).free<remaining+512*2**20:raise runner.StopRun('Insufficient confirmation cache space')
            for half,video in enumerate(plan['videos']):half_audio(freeze,plan,frozen.metadata_rows(video),half,guard,run_id)
            for family in probe.DIMENSIONS:
                for half,video in enumerate(plan['videos']):
                    guard.check(boundary=True)
                    if half_done(freeze,family,half,run_id):continue
                    rows=frozen.metadata_rows(video);x,mask=half_features(freeze,plan,rows,family,half,guard,run_id)
                    half_heads(freeze,plan,x,mask,family,half,guard,run_id);del x,mask;gc.collect()
            final_reports(freeze,plan,guard,run_id)
            print(f'SAI-41B Goal confirmation complete: {WORK/"summary.json"}',flush=True)
        except runner.StopRun as error:print(str(error),flush=True)
        finally:guard.close()


if __name__=='__main__':main()
