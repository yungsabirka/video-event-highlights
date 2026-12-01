"""Read-only telemetry around a bounded real extraction workload, no thermal policy changes."""

import ctypes
import argparse
import json
import statistics
import subprocess
import threading
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import torch

from video_event_highlights.data.protocol import write_json
from video_event_highlights.features.video_models import FrozenVideoExtractor, prepare_video_input, subclip_bounds
from video_event_highlights.video.decoder import decode_clip


def cpu_times():
    values=[ctypes.c_ulonglong() for _ in range(3)]
    if not ctypes.windll.kernel32.GetSystemTimes(*(ctypes.byref(v) for v in values)):
        raise ctypes.WinError()
    idle,kernel,user=[v.value for v in values]
    return idle,kernel+user


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cpu-sensor-file',type=Path)
    parser.add_argument('--load-seconds',type=int,default=600)
    parser.add_argument('--baseline-seconds',type=int,default=30)
    parser.add_argument('--recovery-seconds',type=int,default=60)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    label='thermal-cpu-gpu' if args.cpu_sensor_file else 'thermal-observation'
    folder=root/'.cache'/label; folder.mkdir(parents=True,exist_ok=True)
    log=folder/'samples.jsonl'
    if log.exists(): raise ValueError('Previous observation exists; preserve it before a new run')
    state={'phase':'baseline','windows':0}; samples=[]; failures=[]; stop=threading.Event()
    origin=time.monotonic()
    def monitor():
        previous=cpu_times()
        while not stop.is_set():
            try:
                now=cpu_times(); delta=now[1]-previous[1]
                cpu=100*(1-(now[0]-previous[0])/delta) if delta else None
                previous=now
                result=subprocess.run(['nvidia-smi','--query-gpu=temperature.gpu,utilization.gpu,power.draw,memory.used,clocks.sm',
                                       '--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=5)
                data=[v.strip() for v in result.stdout.strip().split(',')]
                row={'utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-origin,
                     'phase':state['phase'],'windows':state['windows'],'cpu_system_load_percent':cpu,
                     'cpu_temperature_c':None,'gpu_temperature_c':float(data[0]),'gpu_load_percent':float(data[1]),
                     'gpu_power_w':float(data[2]),'gpu_memory_mib':float(data[3]),'gpu_sm_clock_mhz':float(data[4])}
                if args.cpu_sensor_file:
                    candidates=[]
                    for line in args.cpu_sensor_file.read_text(encoding='utf-8-sig').splitlines()[-3:]:
                        try: candidates.append(json.loads(line))
                        except json.JSONDecodeError: pass
                    latest=candidates[-1]
                    age=(datetime.now(timezone.utc)-datetime.fromisoformat(latest['utc'].replace('Z','+00:00'))).total_seconds()
                    temperatures=[s['value'] for s in latest.get('sensors',[]) if s['type']=='Temperature' and 0<s['value']<150]
                    if not latest.get('is_admin') or not temperatures or age>10:
                        raise RuntimeError('Fresh valid CPU temperature unavailable')
                    row['cpu_temperature_c']=max(temperatures)
                    row['cpu_package_power_w']=next((s['value'] for s in latest['sensors'] if s['type']=='Power' and s['id']=='/amdcpu/0/power/0'),None)
                samples.append(row)
                with log.open('a',encoding='utf-8') as file:file.write(json.dumps(row)+'\n')
                if len(samples)%6==0:
                    print(f"{state['phase']} t={row['elapsed_seconds']:.0f}s GPU {row['gpu_temperature_c']:.0f}C "
                          f"{row['gpu_power_w']:.1f}W CPU temp {row['cpu_temperature_c']}C load {cpu:.0f}% windows={state['windows']}",flush=True)
            except Exception as error:failures.append(str(error))
            stop.wait(5)
    worker=threading.Thread(target=monitor,daemon=True);worker.start()
    model=None; load_start=None; load_end=None
    try:
        time.sleep(args.baseline_seconds)
        if args.cpu_sensor_file and (not samples or samples[-1]['cpu_temperature_c'] is None):
            raise RuntimeError('Cannot start workload without CPU telemetry')
        state['phase']='initialisation'
        config=tomllib.loads((root/'configs/video-extractors.toml').read_text())
        weights=json.loads((root/'configs/video-weights.json').read_text())['slowfast_r50']
        torch.set_num_threads(2) # Same existing extraction setting as the resource pilot.
        model=FrozenVideoExtractor('slowfast_r50',root/weights['path'],weights['sha256']).cuda()
        manifest=root/'experiments/manifests/soccernet-v1'
        rows=json.loads((manifest/'pilot.train.json').read_text())[:8]
        videos={r['video_path']:r for r in json.loads((manifest/'videos.json').read_text())}
        state['phase']='load';load_start=time.monotonic();deadline=load_start+args.load_seconds
        while time.monotonic()<deadline:
            if args.cpu_sensor_file and (not samples or time.monotonic()-origin-samples[-1]['elapsed_seconds']>15):
                raise RuntimeError('CPU telemetry lost; stopping workload because observation is unavailable')
            row=rows[state['windows']%len(rows)]
            for a,b in subclip_bounds(row['start_ms'],row['end_ms'],config['slowfast_r50'],config['subclips']):
                clip=decode_clip(root/'SoccerNet/videos-224p'/row['video_path'],a,b,
                                 videos[row['video_path']]['duration_ms'],config['slowfast_r50']['frames'])
                features=model(prepare_video_input(clip.frames,config,'slowfast_r50'))
            state['windows']+=1
        torch.cuda.synchronize();load_end=time.monotonic()
        state['phase']='recovery';del model;model=None;torch.cuda.empty_cache()
        time.sleep(args.recovery_seconds)
    finally:
        stop.set();worker.join(timeout=10)
        phases={}
        for phase in ('baseline','initialisation','load','recovery'):
            selected=[r for r in samples if r['phase']==phase]
            if not selected:continue
            phases[phase]={'samples':len(selected)}
            for key in ('gpu_temperature_c','gpu_load_percent','gpu_power_w','cpu_temperature_c','cpu_package_power_w','cpu_system_load_percent','gpu_memory_mib'):
                values=[r[key] for r in selected if r.get(key) is not None]
                phases[phase][key]={'min':min(values),'mean':statistics.mean(values),'max':max(values),
                                   'first':values[0],'last':values[-1]} if values else None
        load_rows=[r for r in samples if r['phase']=='load']
        tail=load_rows[-12:]
        report={'completed':load_end is not None,'workload':'slowfast_r50_real_decode_transform_frozen_extract_four_native_subclips',
                'requested_load_seconds':args.load_seconds,'actual_load_seconds':load_end-load_start if load_end else None,
                'windows':state['windows'],'phases':phases,'telemetry_errors':failures,
                'last_minute_gpu_temperature_mean_c':statistics.mean(r['gpu_temperature_c'] for r in tail) if tail else None,
                'cpu_temperature_available':bool(args.cpu_sensor_file),'cpu_temperature_note':'LibreHardwareMonitor CPU Tctl/Tdie via elevated PawnIO reader' if args.cpu_sensor_file else 'No Windows/WMI CPU temperature provider found; load is not temperature',
                'automatic_temperature_stop':False,'power_settings_changed':False,'samples_file':log.relative_to(root).as_posix()}
        if args.cpu_sensor_file: Path(str(args.cpu_sensor_file)+'.stop').touch()
        write_json(root/f'docs/checks/{label}.windows.json',report)
        print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
