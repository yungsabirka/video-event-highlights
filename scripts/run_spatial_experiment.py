"""Serial paired optimization tests; record all outcomes before adoption."""

import argparse
import json
import shutil
import statistics
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import torch

from video_event_highlights.data.protocol import write_json, sha256
from video_event_highlights.training.smoke import source_snapshot
from video_event_highlights.training.tracking import LocalRun


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cpu-sensors',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=Path('configs/optimization/o01-spatial-reuse.toml'))
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    config_path=args.config.resolve() if args.config.is_absolute() else root/args.config
    
    config=tomllib.loads(config_path.read_text())
    work=root/'runs/optimization'/config['experiment_id']
    if work.exists(): raise ValueError('Preserve previous experiment')
    work.mkdir(parents=True)
    registry=root/'experiments/optimization/registry.jsonl'
    def record(status,**fields):
        with registry.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps({'experiment_id':config['experiment_id'],'status':status,
                'config_sha256':sha256(config_path),'work_directory':work.relative_to(root).as_posix(),
                'test_used':False,**fields},ensure_ascii=False)+'\n')
    snapshot=source_snapshot(root,work/'source')
    for name in ('benchmark_inference.py','benchmark_video_path.py','run_spatial_experiment.py'):
        dest=work/'source/scripts'/name;dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(root/'scripts'/name,dest)
    for path in (config_path, root/'configs/video-preprocessing.toml',
                 root/'configs/video-extractors.toml', root/'configs/video-weights.json'):
        dest=work/'source'/path.relative_to(root)
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dest)
    write_json(work/'resolved.json',{'config':config,'snapshot':snapshot,'torch':str(torch.__version__)})
    record('running',hypothesis=config.get('hypothesis','reuse exact FP32 spatial frames to reduce duplicated preprocessing'))
    started=time.monotonic();runs=[];decisions={}
    with LocalRun(root/'runs/mlflow','optimization',config['experiment_id']) as tracked:
        tracked.param('config_sha256',sha256(config_path))
        tracked.param('scope','paired_speed_and_embedding_parity_not_sport_quality')
        try:
            for family in config['families']:
                by_variant={'baseline':[],'candidate':[]}
                all_parity=True; reports_by_variant={'baseline':[],'candidate':[]}
                for repeat,order in enumerate(config['orders']):
                    pair={}
                    for variant in order:
                        remaining=config['wall_limit_seconds']-(time.monotonic()-started)
                        if remaining<=0: raise RuntimeError('Experiment wall budget exhausted')
                        label=f"{config.get('label_prefix','o01')}-{family}-r{repeat}-{variant}"
                        command=[sys.executable,str(root/'scripts/benchmark_inference.py'),
                            '--family',family,'--mode','sequential','--duration',str(config['duration_seconds']),
                            '--start',str(config['start_seconds']),'--label',label,'--save-embeddings',
                            '--cpu-sensors',str(args.cpu_sensors.resolve())]
                        if config.get('factor') == 'accepted_profile':
                            optimized = variant == 'candidate'
                            command += ['--native-batch-size', str(config['native_batch_by_family'][family] if optimized else 1),
                                        '--transfer-block-size', str(config['transfer_block_size']), '--precision', 'fp32']
                            command.append('--spatial-reuse' if optimized else '--no-spatial-reuse')
                            command.append('--device-results' if optimized and config['device_results_by_family'][family] else '--no-device-results')
                        elif config.get('factor') == 'precision':
                            command += ['--spatial-reuse', '--native-batch-size', str(config['native_batch_by_family'][family]),
                                        '--transfer-block-size', str(config['transfer_block_size']),
                                        '--precision', 'amp-fp16' if variant == 'candidate' else 'fp32']
                            command.append('--device-results' if config['device_results_by_family'][family] else '--no-device-results')
                        elif config.get('factor')=='device_results':
                            command+=['--spatial-reuse','--native-batch-size',str(config['native_batch_by_family'][family]),
                                '--transfer-block-size',str(config['transfer_block_size'])]
                            command.append('--device-results' if variant=='candidate' else '--no-device-results')
                        elif config.get('factor')=='native_batch':
                            batch=config['candidate_batch_size'] if variant=='candidate' else config['baseline_batch_size']
                            command+=['--spatial-reuse','--native-batch-size',str(batch),'--no-device-results']
                        else:
                            command.append('--spatial-reuse' if variant=='candidate' else '--no-spatial-reuse')
                            # Preserve the O01 reference when the serving profile adopts batching.
                            command+=['--native-batch-size',str(config.get('batch_size',1))]
                            command.append('--no-device-results')
                        print(f'Starting {label}',flush=True)
                        with (work/f'{label}.log').open('w',encoding='utf-8') as log:
                            process=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
                            try:code=process.wait(timeout=remaining)
                            except BaseException:
                                subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True)
                                process.wait();raise
                        if code:raise RuntimeError(f'Run failed; preserve {label} logs')
                        report=json.loads((root/f'docs/checks/{label}.json').read_text())
                        pair[variant]=report
                        reports_by_variant[variant].append(report)
                        runs.append({'label':label,'family':family,'repeat':repeat,'variant':variant,
                                     'seconds':report['process_wall_seconds'],'report':f'docs/checks/{label}.json'})
                        by_variant[variant].append(report['process_wall_seconds'])
                        used=sum(p.stat().st_size for run in runs for p in (root/'outputs'/run['label']).rglob('*') if p.is_file())
                        if used>config['artifact_limit_bytes']:raise RuntimeError('Experiment artifact budget exceeded')
                        record('run_completed',**runs[-1])
                        print(f"Completed {label}: {report['process_wall_seconds']:.2f}s",flush=True)
                    left,right=[root/pair[v]['output'] for v in ('baseline','candidate')]
                    a,b=[torch.load(p/'embeddings.pt',weights_only=True) for p in (left,right)]
                    if a['jobs']!=b['jobs']:raise RuntimeError('Native subclip coordinates changed')
                    try:
                        torch.testing.assert_close(a['features'],b['features'],atol=config['embedding_atol'],rtol=config['embedding_rtol'])
                        embedding_pass=True
                    except AssertionError:
                        embedding_pass=False
                    scores=[json.loads((p/'diagnostic_scores.json').read_text()) for p in (left,right)]
                    if [(s['start_ms'],s['end_ms']) for s in scores[0]] != [(s['start_ms'],s['end_ms']) for s in scores[1]]:
                        raise RuntimeError('Window coordinates changed')
                    delta=max(abs(x-y) for l,r in zip(*scores) for x,y in zip(l['scores'],r['scores']))
                    parity=embedding_pass and delta<=config['score_atol']
                    all_parity=all_parity and parity
                    write_json(work/f'{family}-pair-{repeat}.json',{
                        'embedding_bitwise_equal':torch.equal(a['features'],b['features']),
                        'embedding_max_absolute_difference':float((a['features']-b['features']).abs().max()),
                        'score_max_absolute_difference':delta,'parity_passed':parity})
                base=statistics.median(by_variant['baseline']);candidate=statistics.median(by_variant['candidate'])
                faster=sum(c<b for b,c in zip(by_variant['baseline'],by_variant['candidate']))
                first={v:statistics.median(p['inference']['first_scores_seconds_excluding_imports'] for p in reports_by_variant[v]) for v in by_variant}
                latency_pass=first['candidate']<=first['baseline']*config.get('maximum_first_scores_ratio',float('inf'))+config.get('maximum_first_scores_extra_seconds',0)
                memory_pass=all(p['inference']['peak_cuda_allocated_bytes']<=config.get('maximum_cuda_allocation_bytes',float('inf')) for p in reports_by_variant['candidate'])
                speed_pass = base/candidate >= config['minimum_median_speedup'] and faster >= config['minimum_faster_pairs']
                exploratory = config.get('factor') == 'precision'
                accepted = all_parity and latency_pass and memory_pass and speed_pass and not exploratory
                if exploratory:
                    reason = 'exploratory precision pilot; trained-head quality evaluation pending'
                elif accepted:
                    reason = 'speed and parity gates passed on measured pairs'
                else:
                    reason = 'speed/latency/memory/parity gate not passed; keep reference'
                decisions[family]={'baseline_seconds':by_variant['baseline'],'candidate_seconds':by_variant['candidate'],
                    'baseline_median_seconds':base,'candidate_median_seconds':candidate,'speedup':base/candidate,
                    'faster_pairs':faster,'parity_passed':all_parity,'latency_passed':latency_pass,'memory_passed':memory_pass,'first_window_scores_median_seconds_excluding_imports':first,'accepted_for_fp32_path':accepted,
                    'speed_passed': speed_pass,
                    'reason': reason}
                print(f'{family}: {decisions[family]}',flush=True)
            summary={'config':config,'decisions':decisions,'runs':runs,'test_used':False,
                     'quality_scope':'all reference embeddings and diagnostic scores; no trained3D event-quality claim',
                     'mlflow_run_id':tracked.run_id,'wall_seconds':time.monotonic()-started}
            write_json(work/'result.json',summary)
            write_json(root/'docs/checks'/config.get('report_name','spatial-reuse.windows.json'),summary)
            tracked.artifacts(work)
            record('completed',decisions=decisions,mlflow_run_id=tracked.run_id)
        except BaseException as error:
            write_json(work/'failure.json',{'error':repr(error),'completed_runs':runs})
            record('failed',error=repr(error),completed_runs=runs)
            raise


if __name__=='__main__':main()
