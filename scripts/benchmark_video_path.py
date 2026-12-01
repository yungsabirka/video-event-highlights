"""End-to-end 3D speed fixture. Diagnostic scores are NOT event predictions."""

import argparse
import json
import time
import tomllib
from pathlib import Path

import torch

from video_event_highlights.features.video_models import FrozenVideoExtractor, prepare_video_input, subclip_bounds
from video_event_highlights.video.decoder import decode_clip
from video_event_highlights.video.sequential import SequentialWindows
from video_event_highlights.inference.events import windows, select_events, context_intervals
from video_event_highlights.inference.pipeline import peak_process_working_set
from video_event_highlights.training.state import seed_everything
from video_event_highlights.video.export import probe, export_clip
from video_event_highlights.data.protocol import sha256, write_json
from video_event_highlights.features.preprocessing_reuse import SpatialFrameReuse
from video_event_highlights.features.native_batch import extract_native_batch, extract_native_batch_device
from video_event_highlights.inference.gpu_results import DeviceResults


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--family',choices=['x3d_s','slowfast_r50'],required=True)
    parser.add_argument('--decoder',choices=['legacy','sequential'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--duration',type=float,default=180.)
    parser.add_argument('--start',type=float,default=2308.631)
    parser.add_argument('--spatial-reuse',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--save-embeddings',action='store_true')
    parser.add_argument('--native-batch-size',type=int,choices=[1,2,4])
    parser.add_argument('--device-results',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--transfer-block-size',type=int,default=32)
    parser.add_argument('--precision', choices=['fp32', 'amp-fp16'], default='fp32')
    args=parser.parse_args()
    started=time.perf_counter();root=Path(__file__).resolve().parents[1]
    if args.output.exists(): raise ValueError('Preserve existing benchmark outputs')
    args.output.mkdir(parents=True)
    seed_everything(42);torch.set_num_threads(2)
    prior=json.loads((root/'outputs/sai-15-validation-demo/events.json').read_text())
    video=Path(prior['video']);family=args.family
    config=tomllib.loads((root/'configs/video-extractors.toml').read_text())
    profile_path=root/'configs/video-preprocessing.toml'
    profile=tomllib.loads(profile_path.read_text()) if profile_path.exists() else {}
    if args.spatial_reuse is None:
        args.spatial_reuse=profile.get(family,{}).get('spatial_reuse',False)
    batch_size=args.native_batch_size or profile.get(family,{}).get('native_batch_size',1)
    device_results=args.device_results if args.device_results is not None else profile.get(family,{}).get('device_results',False)
    recipe=config[family];weights=json.loads((root/'configs/video-weights.json').read_text())[family]
    ffmpeg=root/'.tools/ffmpeg/bin/ffmpeg.exe';ffprobe=root/'.tools/ffmpeg/bin/ffprobe.exe'
    info=probe(video,ffprobe);start=round(args.start*1000);end=min(info['duration_ms'],start+round(args.duration*1000))
    schedule=windows(start,end,8000,1000)
    model=FrozenVideoExtractor(family,root/weights['path'],weights['sha256']).cuda()
    head=torch.nn.Linear(recipe['feature_dim'],4).cuda().eval()
    timings={'startup':time.perf_counter()-started,'decode':0.,'transform':0.,'extract':0.,'head':0.}
    jobs=sorted((a,b,i,j) for i,(s,_) in enumerate(schedule) for j,(a,b) in enumerate(subclip_bounds(s,s+8000,recipe,4)))
    torch.cuda.reset_peak_memory_stats()
    stager=DeviceResults(head,schedule,args.transfer_block_size,args.save_embeddings) if device_results else None
    partial={};rows=stager.rows if stager else {};decoded=0;embeddings=[]
    reuse=SpatialFrameReuse(config,family,profile.get('max_cache_bytes',64*1024**2)) if args.spatial_reuse else None
    first_scores_seconds=None
    pending=[];extraction_batches=0;last_progress=0
    def finish_embedding(embedding,job):
        nonlocal first_scores_seconds,last_progress
        if stager:
            with torch.autocast("cuda", enabled=False):
                stager.push(embedding,job)
            if stager.first_publish_perf_counter is not None:
                first_scores_seconds=stager.first_publish_perf_counter-started
            if len(rows)>=last_progress+32:
                last_progress=len(rows);print(f'{family} device: {len(rows)}/{len(schedule)} windows',flush=True)
            return
        a,b,i,j=job
        if args.save_embeddings: embeddings.append(embedding)
        partial.setdefault(i,{})[j]=embedding
        if len(partial[i])==4:
            tick=time.perf_counter()
            with torch.inference_mode(), torch.autocast("cuda", enabled=False):scores=head(torch.stack([partial[i][k] for k in range(4)]).mean(0).cuda()).sigmoid().cpu().tolist()
            timings['head']+=time.perf_counter()-tick
            rows[i]={'start_ms':schedule[i][0],'end_ms':schedule[i][1],'scores':scores}
            if first_scores_seconds is None: first_scores_seconds=time.perf_counter()-started
            del partial[i]
            if len(rows)%32==0:print(f'{family} {args.decoder}: {len(rows)}/{len(schedule)} windows',flush=True)
    def flush():
        nonlocal extraction_batches
        if not pending:return
        tick=time.perf_counter()
        with torch.autocast('cuda', dtype=torch.float16, enabled=args.precision == 'amp-fp16'):
            values=(extract_native_batch_device if stager else extract_native_batch)(model,[x for x,_ in pending])
        values = values.float()
        timings['extract']+=time.perf_counter()-tick
        extraction_batches+=1
        for embedding,(_,job) in zip(values,pending):finish_embedding(embedding,job)
        pending.clear()
    def consume(clip,job):
        tick=time.perf_counter();inputs=reuse(clip) if reuse else prepare_video_input(clip.frames,config,family)
        timings['transform']+=time.perf_counter()-tick
        pending.append((inputs,job))
        if len(pending)==batch_size:flush()
    with torch.autocast('cuda', dtype=torch.float16, enabled=args.precision == 'amp-fp16'):
        if args.decoder=='sequential':
            with SequentialWindows(video,[(a,b) for a,b,_,_ in jobs],end,recipe['frames']) as decoder:
                iterator=iter(decoder)
                for job in jobs:
                    tick=time.perf_counter();clip=next(iterator);timings['decode']+=time.perf_counter()-tick
                    consume(clip,job)
                decoded=decoder.decoded_frames
                retained=decoder.peak_retained_frames
        else:
            for job in jobs:
                tick=time.perf_counter();clip=decode_clip(video,job[0],job[1],end,recipe['frames'])
                timings['decode']+=time.perf_counter()-tick;decoded+=clip.decoded_frames
                consume(clip,job)
            retained=recipe['frames']
        flush()
    if stager:
        stager.flush()
        if stager.partial:raise ValueError('Incomplete device window aggregation')
        timings['head']=stager.head_seconds
        timings['result_transfer_and_validation']=stager.transfer_seconds
        embeddings=stager.embeddings
    ordered=[rows[i] for i in range(len(schedule))]
    tick=time.perf_counter()
    diagnostic_events=select_events(ordered,['Goal','Substitution','Corner','Shots on target'],[.5]*4,4000)
    context_intervals(diagnostic_events,info['duration_ms'],10000,10000)
    timings['postprocess']=time.perf_counter()-tick
    # A fixed, pessimistic export fixture avoids pretending random scores detect events.
    tick=time.perf_counter()
    export_clip(video,args.output/'fixture.mp4',start,end,ffmpeg,ffprobe,'fast',20)
    timings['export_and_full_decode_verification']=time.perf_counter()-tick
    write_json(args.output/'diagnostic_scores.json',ordered)
    if args.save_embeddings: torch.save({'jobs':jobs,'features':torch.stack(embeddings)},args.output/'embeddings.pt')
    report={'ok':True,'family':family,'decoder':args.decoder,'head':'random_seed42_diagnostic_NOT_trained_event_detector',
            'export_policy':'fixed_entire_analysed_interval_NOT_model_highlights','quality_evaluated':False,
            'test_used':False,'video':str(video),'video_width':info['width'],'video_height':info['height'],
            'analysis_start_ms':start,'analysis_end_ms':end,'windows':len(schedule),'subclips_per_window':4,
            'decoded_frames':decoded,'peak_retained_rgb_frames':retained,'timing_seconds':timings,
            'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_process_working_set_bytes':peak_process_working_set(),
            'weights_sha256':weights['sha256'],'recipe':config,
            'implementation_sha256':{name:sha256(root/name) for name in ['scripts/benchmark_video_path.py','src/video_event_highlights/video/sequential.py','src/video_event_highlights/features/video_models.py']}}
    report['end_to_end_seconds']=time.perf_counter()-started
    report['spatial_reuse']=args.spatial_reuse
    report['native_batch_size']=batch_size
    report['device_results']=device_results
    report['precision']=args.precision
    report['transfer_counters']={'feature_downloads':stager.feature_transfers if stager else extraction_batches,
        'score_downloads':stager.score_transfers if stager else len(rows),'head_feature_uploads':0 if stager else len(rows)}
    report['transfer_block_size']=args.transfer_block_size if stager else None
    report['timing_note']='device extract timer measures enqueue; waits accounted in transfer/validation; compare complete process wall time' if stager else 'synchronous reference'
    report['preprocessing_profile_sha256']=sha256(profile_path) if profile_path.exists() else None
    report['first_scores_seconds_excluding_imports']=first_scores_seconds
    report['spatial_cache']={'transformed_frames':reuse.transformed_frames,'reused_frames':reuse.reused_frames,'peak_cached_bytes':reuse.peak_cached_bytes} if reuse else None
    report['real_time_factor']=report['end_to_end_seconds']/((end-start)/1000)
    write_json(args.output/'events.json',report)


if __name__=='__main__':main()
