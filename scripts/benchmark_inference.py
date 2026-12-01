"""Fresh-process validation benchmark, including startup, export and telemetry."""

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['legacy', 'sequential'], required=True)
    parser.add_argument('--family', choices=['pooling','transformer','x3d_s','slowfast_r50'], default='pooling')
    parser.add_argument('--spatial-reuse',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--save-embeddings',action='store_true')
    parser.add_argument('--native-batch-size',type=int,choices=[1,2,4])
    parser.add_argument('--device-results',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--transfer-block-size',type=int,default=32)
    parser.add_argument('--precision', choices=['fp32', 'amp-fp16'], default='fp32')
    parser.add_argument('--duration', type=float)
    parser.add_argument('--start', type=float, default=0.)
    parser.add_argument('--label', required=True)
    parser.add_argument('--cpu-sensors', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    old = json.loads((root/'outputs/sai-15-validation-demo/events.json').read_text())
    output = root/'outputs'/args.label
    report_file = root/'docs/checks'/f'{args.label}.json'
    if output.exists() or report_file.exists():
        raise ValueError('Choose new benchmark paths')
    folder = root/'.cache/acceleration'
    folder.mkdir(parents=True, exist_ok=True)
    config = folder/f'{args.label}.toml'
    if config.exists():
        raise ValueError('Benchmark configuration already exists; choose a new label')
    text = (root/('configs/inference-transformer.toml' if args.family=='transformer' else 'configs/inference.toml')).read_text(encoding='utf-8')
    setting = f'sequential_decode = {str(args.mode == "sequential").lower()}'
    if re.search(r'^sequential_decode\s*=', text, flags=re.MULTILINE):
        text = re.sub(r'^sequential_decode\s*=.*$', setting, text, flags=re.MULTILINE)
    else:
        text += '\n'+setting+'\n'
    config.write_text(text, encoding='utf-8')
    command = [sys.executable, '-m', 'video_event_highlights', 'analyse-video', old['video'],
               '--output', str(output), '--config', str(config), '--start-seconds', str(args.start)]
    if args.duration is not None:
        command += ['--duration-seconds', str(args.duration)]
    if args.family in ('x3d_s','slowfast_r50'):
        command=[sys.executable,str(root/'scripts/benchmark_video_path.py'),'--family',args.family,
                 '--decoder',args.mode,'--output',str(output),'--start',str(args.start),
                 '--duration',str(args.duration or 180.)]
        if args.spatial_reuse is not None:
            command.append('--spatial-reuse' if args.spatial_reuse else '--no-spatial-reuse')
        if args.save_embeddings: command.append('--save-embeddings')
        if args.native_batch_size: command+=['--native-batch-size',str(args.native_batch_size)]
        if args.device_results is not None:
            command.append('--device-results' if args.device_results else '--no-device-results')
        command+=['--transfer-block-size',str(args.transfer_block_size)]
        command+=['--precision',args.precision]
    def temperature():
        lines = args.cpu_sensors.read_text(encoding='utf-8-sig').splitlines()
        latest = None
        for line in reversed(lines[-3:]):
            try:
                latest = json.loads(line); break
            except json.JSONDecodeError:
                continue
        if latest is None:
            raise RuntimeError('No CPU readings')
        age = (datetime.now(timezone.utc)-datetime.fromisoformat(latest['utc'].replace('Z','+00:00'))).total_seconds()
        values = [s['value'] for s in latest.get('sensors', []) if s['type']=='Temperature' and 0<s['value']<150]
        if age > 10 or not latest.get('is_admin') or not values:
            raise RuntimeError('Fresh CPU temperature unavailable')
        return max(values)
    temperature()  # Do not launch an unobserved job.
    started = time.perf_counter()
    samples = []
    log = root/'.cache/acceleration'/f'{args.label}.log'
    with log.open('w',encoding='utf-8') as stream:
        process = subprocess.Popen(command,cwd=root,stdout=stream,stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                cpu = temperature()
                result = subprocess.run(['nvidia-smi','--query-gpu=temperature.gpu,memory.used',
                                         '--format=csv,noheader,nounits'],check=True,capture_output=True,text=True,timeout=5)
                gpu, memory = [float(v.strip()) for v in result.stdout.strip().split(',')]
                samples.append({'elapsed_seconds':time.perf_counter()-started,'cpu_c':cpu,'gpu_c':gpu,
                                'gpu_memory_mib':memory})
                print(f"{args.label}: {samples[-1]}",flush=True)
                # Bound this validation run to the already approved short monitoring interval.
                if time.perf_counter()-started > 540:
                    raise RuntimeError('Benchmark wall-clock limit reached')
                try: process.wait(timeout=5)
                except subprocess.TimeoutExpired: pass
            elapsed = time.perf_counter()-started
            if process.returncode:
                raise RuntimeError(f'Inference failed; see {log}')
        except BaseException:
            # Terminate the child and its FFmpeg descendants; preserve logs/output.
            subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True)
            process.wait()
            raise
    report = json.loads((output/'events.json').read_text())
    # OS file cache is intentionally not flushed; no persisted feature cache is used.
    summary = {'mode':args.mode,'family':args.family,'output':str(output.relative_to(root)),
               'process_wall_seconds':elapsed,'process_real_time_factor':elapsed/((report['analysis_end_ms']-report['analysis_start_ms'])/1000),
               'file_cache_state':'uncontrolled; validation source previously read; no persisted feature cache',
               'startup':'fresh Python process; pretrained weights read in that process',
               'test_used':False,'cpu_temperature_max_c':max(s['cpu_c'] for s in samples),
               'gpu_temperature_max_c':max(s['gpu_c'] for s in samples),
               'inference_peak_working_set_bytes':report.get('peak_process_working_set_bytes'),
               'telemetry':samples,'inference':report}
    report_file.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('telemetry','inference')},indent=2))


if __name__ == '__main__':
    main()
