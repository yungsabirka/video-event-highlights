"""SAI-40D resource gate: frozen versus trainable X3D suffix, full six-token input.

Manual short GPU probe only; its loss is mechanical, not a quality result.
No production weights, feature caches or dataset annotations are written.
"""
import argparse
import gc
import hashlib
import math
from pathlib import Path
import time
import warnings
from unittest.mock import patch

import torch
from torch import nn

import run_sai_multilabel_factorial as parent
from video_event_highlights.features.video_models import FrozenVideoExtractor, prepare_video_input
from video_event_highlights.video.sequential import SequentialWindows

ROOT, runner = parent.ROOT, parent.runner
WORK = ROOT/'runs/sai-x3d-adaptation-probe'
BUDGET = ROOT/'configs/x3d-adaptation-probe-budget.json'
ALLOWED_WARNING = 'avg_pool3d_backward_cuda'


class ArtifactBudget(runner.Budget):
    def check(self, boundary=False):
        super().check(boundary=boundary)
        if boundary and sum(p.stat().st_size for p in self.work.rglob('*') if p.is_file()) > self.cache_cap:
            raise runner.StopRun('SAI-40D report/artifact disk limit reached')


def cpu_extractor():
    weights = runner.read_json(ROOT/'configs/video-weights.json')['x3d_s']
    return FrozenVideoExtractor('x3d_s', ROOT/weights['path'], weights['sha256'])


def configure(backbone, adapt):
    backbone.eval().requires_grad_(False)
    backbone.blocks[4].requires_grad_(adapt)
    return [p for p in backbone.parameters() if p.requires_grad]


def backward(loss, adapt):
    if not adapt:
        loss.backward(); return []
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            torch.use_deterministic_algorithms(True, warn_only=True)
            loss.backward()
        messages = list(dict.fromkeys(str(w.message) for w in caught))
        if any(ALLOWED_WARNING not in m for m in messages):
            raise RuntimeError(f'Unexpected backward warning: {messages}')
        return messages
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def embeddings(backbone, clips):
    # Retain gradients only through the selected suffix. Process native clips
    # sequentially, then classify all six embeddings in a single temporal head.
    return torch.stack([backbone(x.unsqueeze(0)) for x in clips], dim=1)


def prepare():
    context, previous = parent.prepare()
    if previous != runner.read_json(parent.WORK/'plan.json'):
        raise ValueError('Verified B protocol changed')
    cwork = ROOT/'runs/sai-tdeed-multilabel'
    proof = runner.read_json(cwork/'verification.json')
    if not proof['all_four_class_reports_reproduced_exactly']:
        raise ValueError('Verify C before the new adaptation cycle')
    for file, sha in proof['artifact_sha256'].items():
        if runner.digest(cwork/file) != sha:
            raise ValueError('Verified C artifact changed')
    config = parent.previous.base.previous.matched.toml('video-extractors.toml')
    candidates = []
    for i, row in enumerate(context['rows'][:4096]):
        left, central, right = parent.combined.data.cache.windows_for(row, 'x3d_s', config)
        if left is not None and right is not None and bool(context['labels'][i, 1:3].any()):
            candidates.append((i, row, [left, *central, right]))
    if not candidates:
        raise ValueError('No positive training row with all six native intervals')
    i, row, intervals = candidates[0]
    dataset = context['A']['previous'][0][0][0]['dataset']
    path = dataset/row['video_path']
    if path.stat().st_mtime_ns != row['source_mtime_ns']:
        raise ValueError('Probe training video changed')
    budget = runner.read_json(BUDGET)
    with patch.object(torch.cuda, 'is_available', return_value=False):
        parent.previous.previous.seed_everything(budget['seed'])
        extractor = cpu_extractor()
        if extractor.backbone.blocks[-1].activation is not None:
            raise ValueError('Expected raw X3D embeddings without classifier activation')
        backbone_sha = parent.base.state_digest(extractor.backbone)
        trainable = configure(extractor.backbone, True)
        suffix_parameters = sum(p.numel() for p in trainable)
        head = parent.make_head()
        initial_head = parent.base.state_digest(head)
    weights = runner.read_json(ROOT/'configs/video-weights.json')['x3d_s']
    paths = [Path(__file__), BUDGET, ROOT/'tests/test_x3d_adaptation_probe.py',
             ROOT/'configs/video-weights.json', ROOT/'configs/video-extractors.toml', ROOT/weights['path'],
             ROOT/'src/video_event_highlights/features/video_models.py', ROOT/'scripts/cache_sai_goal_data.py',
             parent.WORK/'plan.json', parent.WORK/'verification.json', cwork/'verification.json']
    plan = {'stage': 'SAI-40D-resource', 'budget': budget, 'row_index': i, 'row': row,
        'dataset_root': dataset.relative_to(ROOT).as_posix(),
        'intervals': [list(x) for x in intervals], 'labels': context['labels'][i:i+1].tolist(), 'classes': list(parent.CLASSES),
        'input_recipe': config, 'environment': previous['environment'],
        'initial_backbone_sha256': backbone_sha, 'initial_head_sha256': initial_head,
        'trainable_suffix_parameters': suffix_parameters, 'suffix': 'backbone.blocks[4]',
        'scope': 'One full32s contextual window: six native13-frame182crop clips, sequential native forwards, one four-output head, effective window batch1, FP32. Not batch16 or a quality experiment.',
        'normalization': 'BatchNorm running buffers fixed in eval; affine parameters in suffix may train',
        'backward_policy': 'Strict by default; adapt backward only temporarily warn_only, only avg_pool3d_backward_cuda warnings allowed; restore flags afterwards',
        'output': 'Resource JSON only. Temporary parameters discarded; no production weights/features saved.',
        'test_used': False, 'confirmation_panel_used': False,
        'provenance': {p.relative_to(ROOT).as_posix(): runner.digest(p) for p in paths}}
    del extractor, head
    return plan


def inputs(plan):
    row = plan['row']; path = ROOT/plan['dataset_root']/row['video_path']
    if path.stat().st_mtime_ns != row['source_mtime_ns']:
        raise ValueError('Training video changed')
    clips = []
    with SequentialWindows(path, [tuple(x) for x in plan['intervals']], row['duration_ms'], 13) as decoder:
        for clip in decoder:
            if any(clip.padded):
                raise ValueError('Unexpected padding in full-window resource probe')
            clips.append(prepare_video_input(clip.frames, plan['input_recipe'], 'x3d_s'))
    if len(clips) != 6 or any(x.shape != (3, 13, 182, 182) or not torch.isfinite(x).all() for x in clips):
        raise ValueError('Unexpected six-clip input')
    return clips


def case(plan, adapt, clips, guard):
    parent.previous.previous.seed_everything(plan['budget']['seed'])
    extractor = cpu_extractor()
    if parent.base.state_digest(extractor.backbone) != plan['initial_backbone_sha256']:
        raise ValueError('Backbone initial state changed')
    backbone = extractor.backbone.cuda()
    trainable = configure(backbone, adapt)
    head = parent.make_head().cuda()
    if parent.base.state_digest(head) != plan['initial_head_sha256']:
        raise ValueError('Paired head initial state changed')
    optimizer = torch.optim.Adam([{'params': head.parameters(), 'lr': plan['budget']['head_lr']},
                                  {'params': trainable, 'lr': plan['budget']['suffix_lr']}])
    labels = torch.tensor(plan['labels'], device='cuda'); padded = torch.zeros(1, 6, dtype=torch.bool, device='cuda')
    frozen = {n: p.detach().cpu().clone() for n, p in backbone.named_parameters() if not p.requires_grad}
    buffers = {n: b.detach().cpu().clone() for n, b in backbone.named_buffers()}
    suffix_before = [p.detach().clone() for p in trainable]
    torch.cuda.reset_peak_memory_stats()
    seconds, losses, messages = [], [], []
    for step in range(plan['budget']['warmup_steps']+plan['budget']['measured_steps']):
        guard.check(boundary=True)
        torch.cuda.synchronize(); started = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.binary_cross_entropy_with_logits(head(embeddings(backbone, clips), padded), labels)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite mechanical probe loss')
        messages.extend(backward(loss, adapt)); optimizer.step()
        torch.cuda.synchronize()
        if step >= plan['budget']['warmup_steps']:
            seconds.append(time.monotonic()-started); losses.append(float(loss.detach()))
    if any(not torch.equal(p.cpu(), frozen[n]) for n, p in backbone.named_parameters() if n in frozen):
        raise ValueError('Frozen backbone parameters changed')
    if any(not torch.equal(b.cpu(), buffers[n]) for n, b in backbone.named_buffers()):
        raise ValueError('Frozen BatchNorm buffers changed')
    changed = any(not torch.equal(a, b) for a, b in zip(suffix_before, trainable))
    if adapt and not changed:
        raise ValueError('Unfrozen suffix did not receive an update')
    return {'outcome': 'complete', 'adapt_suffix': adapt, 'step_seconds': seconds,
        'mean_step_seconds': sum(seconds)/len(seconds),
        'losses_mechanical_only': losses, 'trainable_suffix_parameters': sum(p.numel() for p in trainable),
        'suffix_updated': changed, 'frozen_parameters_unchanged': True, 'bn_buffers_unchanged': True,
        'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
        'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(), 'backward_warnings': sorted(set(messages)),
        'production_weights_saved': False, 'quality_measured': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(); action.add_argument('--check', action='store_true'); action.add_argument('--resume', action='store_true')
    parser.add_argument('--session-minutes', type=float); args = parser.parse_args()
    if not args.check and (args.session_minutes is None or not math.isfinite(args.session_minutes) or args.session_minutes <= 0):
        parser.error('Specify positive --session-minutes')
    runner.torch = torch; torch.set_num_threads(1); plan = prepare(); WORK.mkdir(parents=True, exist_ok=True)
    with runner.locked_session(WORK, args.resume):
        runner.frozen_json(WORK/'plan.json', plan)
        cpu_inputs = inputs(plan)
        input_sha = [hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in cpu_inputs]
        if args.check:
            if torch.cuda.is_initialized(): raise ValueError('CPU preparation started CUDA')
            runner.atomic_json(WORK/'preparation-verification.json', {'protocol_sha256': runner.digest(WORK/'plan.json'),
                'input_shapes': [list(x.shape) for x in cpu_inputs], 'input_sha256': input_sha,
                'backbone_strict_load': True, 'gpu_used': False, 'forward_executed': False, 'training_executed': False})
            print(f'SAI-40D CPU preparation complete: {WORK/"preparation-verification.json"}'); return
        if not torch.cuda.is_available() or torch.cuda.get_device_name() != plan['environment']['gpu']:
            raise ValueError('Approved local GPU required')
        prep = runner.read_json(WORK/'preparation-verification.json')
        if prep['protocol_sha256'] != runner.digest(WORK/'plan.json') or prep['input_sha256'] != input_sha:
            raise ValueError('Verified probe input changed')
        guard = ArtifactBudget(plan['budget'], args.session_minutes, work=WORK, budget_file=BUDGET)
        try:
            gpu_inputs = [x.cuda() for x in cpu_inputs]; reports = {}
            for adapt in (False, True):
                name = 'adapt_suffix' if adapt else 'frozen'; path = WORK/f'{name}.json'
                guard.check(boundary=True)
                if not path.exists():
                    try: result = case(plan, adapt, gpu_inputs, guard)
                    except torch.cuda.OutOfMemoryError: result = {'outcome': 'oom', 'adapt_suffix': adapt, 'quality_measured': False}
                    runner.atomic_json(path, {'identity': parent.previous.audio.baseline.extractors.identity([plan, name]), **result})
                reports[name] = runner.read_json(path)
                if reports[name]['identity'] != parent.previous.audio.baseline.extractors.identity([plan, name]):
                    raise ValueError('Wrong saved resource case')
                gc.collect(); torch.cuda.empty_cache()
            runner.atomic_json(WORK/'summary.json', {'cases': reports, 'scope': plan['scope'],
                'production_weights_saved': False, 'quality_measured': False, 'test_used': False, 'confirmation_panel_used': False})
            print(f'SAI-40D resource probe complete: {WORK/"summary.json"}', flush=True)
        except runner.StopRun as error: print(str(error), flush=True)
        finally: gc.collect(); torch.cuda.empty_cache(); guard.close()


if __name__ == '__main__': main()
