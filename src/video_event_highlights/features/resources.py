"""Bounded synchronized resource pilot; no full extraction or quality training."""

import json
import shutil
import statistics
import time
import tomllib
from pathlib import Path

import torch
from torch import nn

from .resnet import FrozenResNet18
from .video_models import FrozenVideoExtractor, prepare_video_input, subclip_bounds
from ..data.clips import transform_frames
from ..data.protocol import sha256, write_json
from ..models.temporal_transformer import TemporalTransformer
from ..models.pooling import PoolingHead
from ..training.state import seed_everything
from ..training.tracking import LocalRun
from ..video.decoder import decode_clip


def summarise(values):
    ordered=sorted(values)
    return {"samples":values,"median":statistics.median(values),"mean":statistics.mean(values),
            "p90":ordered[min(len(ordered)-1,int(.9*len(ordered)))],"min":min(values),"max":max(values)}


def timed(operation):
    torch.cuda.synchronize(); start=time.perf_counter()
    value=operation()
    torch.cuda.synchronize()
    return value,time.perf_counter()-start


def resource_pilot(root:Path,output:Path):
    cfg_path=root/'configs/resource-pilot.toml'; cfg=tomllib.loads(cfg_path.read_text())
    if cfg['device']!='cuda' or cfg['dtype']!='float32' or not torch.cuda.is_available():
        raise ValueError('This protocol requires CUDA FP32')
    if not 1<=cfg['train_windows']<=8 or not 1<=cfg['validation_windows']<=8:
        raise ValueError('Resource selection must remain small')
    seed_everything(cfg['seed']); torch.set_num_threads(cfg['cpu_threads'])
    manifest=root/'experiments/manifests/soccernet-v1'
    selected=[]
    for split,limit in [('train',cfg['train_windows']),('valid',cfg['validation_windows'])]:
        selected+=json.loads((manifest/f'pilot.{split}.json').read_text())[:limit]
    videos={r['video_path']:r for r in json.loads((manifest/'videos.json').read_text())}
    vcfg=tomllib.loads((root/'configs/video-extractors.toml').read_text())
    rcfg=tomllib.loads((root/'configs/resnet18-input.toml').read_text())
    rw=json.loads((root/'configs/resnet18-weights.json').read_text())
    vw=json.loads((root/'configs/video-weights.json').read_text())
    report={'scope':'resource_pilot_not_quality_training','device':torch.cuda.get_device_name(),
            'vram_bytes':torch.cuda.get_device_properties(0).total_memory,'torch':str(torch.__version__),
            'config':cfg,'config_sha256':sha256(cfg_path),'selected_windows':selected,
            'free_disk_bytes':shutil.disk_usage(root).free,'extractors':{},'heads':{},'oom':[], 'test_used':False}
    scratch=root/'.cache/resource-pilot'; scratch.mkdir(parents=True,exist_ok=True)
    first_features={}
    for family in ('resnet18','x3d_s','slowfast_r50'):
        info=rw if family=='resnet18' else vw[family]
        model=(FrozenResNet18(root/info['path'],info['sha256']) if family=='resnet18' else
               FrozenVideoExtractor(family,root/info['path'],info['sha256'])).cuda()
        def prepare(window):
            intervals=[(window['start_ms'],window['end_ms'])] if family=='resnet18' else subclip_bounds(window['start_ms'],window['end_ms'],vcfg[family],vcfg['subclips'])
            decoded=[]; duration=videos[window['video_path']]['duration_ms']
            for a,b in intervals:
                decoded.append(decode_clip(root/'SoccerNet/videos-224p'/window['video_path'],a,b,duration,
                                          rcfg['frames'] if family=='resnet18' else vcfg[family]['frames']).frames)
            return decoded
        def transform(decoded):
            return [transform_frames(rgb,rcfg) if family=='resnet18' else prepare_video_input(rgb,vcfg,family) for rgb in decoded]
        def extract(inputs):
            return model(inputs[0],8) if family=='resnet18' else torch.cat([model(x) for x in inputs])
        try:
            first_inputs=transform(prepare(selected[0]))
            for _ in range(cfg['warmup']): extract(first_inputs)
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            decode_times=[]; transform_times=[]; extract_times=[]; write_times=[]; read_times=[]; sizes=[]
            for i,window in enumerate(selected):
                decoded,dt=timed(lambda:prepare(window))
                inputs,tt=timed(lambda:transform(decoded))
                features,et=timed(lambda:extract(inputs))
                payload={'features':features,'target':window['target'],'window':window}
                path=scratch/f'{family}-{i}.pt'
                _,wt=timed(lambda:torch.save(payload,path))
                _,rt=timed(lambda:torch.load(path,map_location='cpu',weights_only=True))
                decode_times.append(dt);transform_times.append(tt);extract_times.append(et);write_times.append(wt);read_times.append(rt);sizes.append(path.stat().st_size)
                if i==0:first_features[family]=features.clone()
            wrapper_times=[]
            for _ in range(cfg['repeats']):
                _,duration=timed(lambda:extract(first_inputs));wrapper_times.append(duration)
            # GPU-resident input, no H2D/D2H; report all native subclips / all 16 frames per window.
            resident=[]
            for inp in first_inputs:
                resident.append([x[None].cuda() for x in inp] if isinstance(inp,list) else
                                inp.cuda() if family=='resnet18' else inp[None].cuda())
            def resident_forward():
                with torch.inference_mode():
                    if family=='resnet18': return torch.cat([model.backbone(batch) for batch in resident[0].split(8)])
                    # SlowFast mutates its pathway list; reuse tensors via a fresh list each call.
                    return [model.backbone(list(inp) if isinstance(inp,list) else inp) for inp in resident]
            for _ in range(cfg['warmup']): resident_forward()
            resident_times=[]
            for _ in range(cfg['repeats']):
                _,duration=timed(resident_forward);resident_times.append(duration)
            report['extractors'][family]={'decode_seconds':summarise(decode_times),'transform_seconds':summarise(transform_times),
                                         'extract_with_transfer_seconds':summarise(extract_times),'write_seconds':summarise(write_times),
                                         'read_seconds':summarise(read_times),'warm_wrapper_seconds':summarise(wrapper_times),
                                         'gpu_resident_seconds':summarise(resident_times),
                                         'per_window_pipeline_mean_seconds':statistics.mean([sum(x) for x in zip(decode_times,transform_times,extract_times,write_times)]),
                                         'shard_bytes_mean':statistics.mean(sizes),'feature_shape':list(first_features[family].shape),
                                         'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()}
            print(f'{family}: measured {len(selected)} windows',flush=True)
            del first_inputs,inputs,resident,inp,_
        except torch.cuda.OutOfMemoryError as error:
            report['oom'].append({'family':family,'error':str(error),'action':'stop_configuration_no_automatic_substitution'})
        finally:
            del model; torch.cuda.empty_cache()
    for family in ('pooling','transformer','x3d_head','slowfast_head'):
        source='resnet18' if family in ('pooling','transformer') else 'x3d_s' if family=='x3d_head' else 'slowfast_r50'
        if source not in first_features:continue
        sample=first_features[source]
        model=(TemporalTransformer() if family=='transformer' else PoolingHead(sample.shape[-1])).cuda()
        features=sample[None].repeat(cfg['head_batch_size'],1,1).cuda()
        padded=torch.zeros(features.shape[:2],dtype=torch.bool,device='cuda')
        target=torch.zeros(cfg['head_batch_size'],4,device='cuda')
        optimizer=torch.optim.Adam(model.parameters(),lr=.001)
        def predict():return model(features,padded) if family=='transformer' else model(features.mean(1))
        def step():
            model.train();optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.binary_cross_entropy_with_logits(predict(),target);loss.backward();optimizer.step()
        for _ in range(cfg['warmup']):step()
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        train_times=[]
        for _ in range(cfg['head_training_steps']):
            _,duration=timed(step);train_times.append(duration)
        model.eval(); inference_times=[]
        with torch.inference_mode():
            for _ in range(cfg['warmup']):predict()
            for _ in range(cfg['repeats']):
                _,duration=timed(predict);inference_times.append(duration)
        report['heads'][family]={'batch_size':cfg['head_batch_size'],'parameters':sum(p.numel() for p in model.parameters()),
                                 'training_step_seconds':summarise(train_times),'inference_batch_seconds':summarise(inference_times),
                                 'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
                                 'input_shape':list(features.shape),'training_data':'repeated_single_cached_example_synthetic_zero_targets_not_quality'}
        del model,optimizer,features,padded,target;torch.cuda.empty_cache()
    report['ok']=not report['oom'] and len(report['heads'])==4
    output.parent.mkdir(parents=True,exist_ok=True);write_json(output,report)
    with LocalRun(root/'runs/mlflow','resource-pilot','rtx2060-fp32') as run:
        run.client.set_tag(run.run_id,'scope',report['scope']);run.client.log_artifact(run.run_id,str(output))
    return report
