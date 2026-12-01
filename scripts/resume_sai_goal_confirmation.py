"""Resume SAI-41B with bounded Windows file-lock retries; keep original protocol IDs."""
import argparse
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import time
from unittest.mock import patch

import torch
import run_sai_goal_confirmation as original

runner,ROOT,WORK=original.runner,original.ROOT,original.WORK


def retry_permission(operation):
    """Retry only access/lock errors; corruption, missing files and bad IDs still fail."""
    for attempt in range(9):
        try:return operation()
        except PermissionError:
            if attempt==8:raise
            time.sleep(min(.1*2**attempt,1.))


def read_bytes(path):return retry_permission(lambda:Path(path).read_bytes())
def digest(path):return hashlib.sha256(read_bytes(path)).hexdigest()
def read_json(path):return json.loads(read_bytes(path).decode('utf-8'))
def load_tensor(path):return torch.load(io.BytesIO(read_bytes(path)),map_location='cpu',weights_only=True)


def atomic_bytes(path,content):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    def publish():
        with temporary.open('wb') as stream:
            stream.write(content);stream.flush();os.fsync(stream.fileno())
        temporary.replace(path)
    retry_permission(publish)


def save(self,path,payload):
    data=runner.tensor_bytes(payload)
    used=sum(p.stat().st_size for p in self.work.rglob('*') if p.is_file())
    if used+len(data)>self.cache_cap:raise runner.StopRun('SAI-41 total artifact limit reached')
    if shutil.disk_usage(self.work).free<len(data)+256*2**20:raise runner.StopRun('Insufficient free disk space')
    self.check();atomic_bytes(path,data)
    # Hash the exact serialized bytes already written; a new file need not be
    # reopened while Windows scanners may have acquired it. Resume still hashes disk bytes.
    runner.atomic_json(original.sidecar(path),{'sha256':hashlib.sha256(data).hexdigest()})
    self.cache_used=sum(p.stat().st_size for p in (self.work/'cache').rglob('*') if p.is_file())


@contextmanager
def patched_io():
    with patch.multiple(runner,atomic_bytes=atomic_bytes,digest=digest,read_json=read_json,load_tensor=load_tensor), \
         patch.object(original.ArtifactBudget,'save',save):yield


def record_repair():
    plan=read_json(WORK/'plan.json')
    launcher=Path(original.__file__).resolve();key=launcher.relative_to(ROOT).as_posix()
    if digest(launcher)!=plan['provenance'][key]:raise ValueError('Original frozen launcher changed')
    record={'original_protocol_sha256':digest(WORK/'plan.json'),'original_launcher_sha256':digest(launcher),
        'wrapper_sha256':digest(Path(__file__)),'tests_sha256':digest(ROOT/'tests/test_goal_confirmation_io.py'),
        'scope':'I/O-only wrapper: nine bounded PermissionError attempts, original atomic write/fsync/replace, serialized-byte SHA for new writes. Resume validates actual disk SHA/identity as before.',
        'model_sampling_thresholds_cache_identity_budget_changed':False}
    runner.frozen_json(WORK/'io-repair.json',record)
    return plan


def main():
    parser=argparse.ArgumentParser(description=__doc__);action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--check',action='store_true');action.add_argument('--resume',action='store_true')
    parser.add_argument('--session-minutes',type=float);args=parser.parse_args()
    runner.torch=torch;torch.set_num_threads(1)
    with patched_io():
        with runner.locked_session(WORK,False):
            saved=record_repair();_,current=original.prepare()
            if current!=saved:raise ValueError('Original protocol was not preserved')
            if args.check:
                if torch.cuda.is_initialized():raise ValueError('CPU repair check initialized CUDA')
                runner.atomic_json(WORK/'io-repair-verification.json',{
                    'original_protocol_sha256':digest(WORK/'plan.json'),'protocol_reproduced_exactly':True,
                    'repair_sha256':digest(WORK/'io-repair.json'),'gpu_used':False})
                print('SAI-41B I/O repair verified; original plan and cache identities preserved');return
        # The original CLI owns the actual session lock, GPU work and budget.
        # Its source and frozen plan are unchanged; only byte-level I/O is patched.
        original.main()


if __name__=='__main__':main()
