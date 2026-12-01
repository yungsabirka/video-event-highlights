"""SAI-40E: manual paired quality screen with cached frozen-prefix feature maps.

Agent preparation is CPU-only (--check). GPU extraction/training is user-run.
Selected-window AP is a screen, never a substitute for full-match event metrics.
"""
import argparse
from collections import Counter
from contextlib import ExitStack, nullcontext
import gc
import math
from pathlib import Path
import shutil
import time
from unittest.mock import patch

import numpy as np
from sklearn.metrics import average_precision_score
import torch
from torch import nn

import run_sai_x3d_adaptation_probe as probe
from video_event_highlights.training.state import rng_state, restore_rng, seed_everything

parent, runner, ROOT = probe.parent, probe.runner, probe.ROOT
WORK = ROOT/'runs/sai-x3d-adaptation-pilot'
BUDGET = ROOT/'configs/x3d-adaptation-pilot-budget.json'
identity = parent.previous.audio.baseline.extractors.identity


class ArtifactBudget(probe.ArtifactBudget):
    def check(self, boundary=False):
        runner.Budget.check(self, boundary=boundary)
        if boundary and sum(p.stat().st_size for p in self.work.rglob('*') if p.is_file()) > self.cache_cap:
            raise runner.StopRun('SAI-40E total artifact disk limit reached')

    def cache_write(self, path, value):
        data = runner.tensor_bytes(value)
        used = sum(p.stat().st_size for p in self.work.rglob('*') if p.is_file())
        # Include temporary and final bytes during atomic replacement.
        if used+len(data) > self.cache_cap:
            raise runner.StopRun('SAI-40E total artifact disk limit reached')
        if shutil.disk_usage(self.work).free < len(data)+128*2**20:
            raise runner.StopRun('Insufficient free disk space')
        self.check()
        runner.atomic_bytes(path, data)
        self.cache_used = sum(p.stat().st_size for p in (self.work/'cache').rglob('*') if p.is_file())


def key(row):
    return row['video_path'], row['start_ms'], row['end_ms']


def centre(row):
    return (row['start_ms']+row['end_ms'])/2


def points(events, row, label):
    return sorted({e['position_ms'] for e in events[row['video_path']] if e['label'] == label})


def select_train(rows, labels, weights, events, budget):
    """Spread positives over distinct events/matches, then unambiguous negatives."""
    if any(r['split'] != 'train' for r in rows): raise ValueError('Only official train rows may be selected')
    rng = np.random.default_rng(budget['seed'])
    order = rng.permutation(len(rows)).tolist()
    chosen, counts, seen = [], Counter(), set()
    used = [set() for _ in parent.CLASSES]

    def add(i):
        row = rows[i]
        if key(row) in seen or counts[row['match_id']] >= budget['max_train_windows_per_match']:
            return False
        # Avoid almost identical overlapping windows within each half.
        if any(r['video_path'] == row['video_path'] and
               max(0, min(r['end_ms'], row['end_ms'])-max(r['start_ms'], row['start_ms'])) > 4000
               for r in (rows[j] for j in chosen)):
            return False
        chosen.append(i); seen.add(key(row)); counts[row['match_id']] += 1
        for c, label in enumerate(parent.CLASSES):
            if labels[i, c]:
                point = min(points(events, row, label), key=lambda t: abs(t-centre(row)))
                used[c].add((row['video_path'], point))
        return True

    for c in (1, 2, 0, 3):
        for i in order:
            if len(used[c]) >= budget['positive_quotas'][c]: break
            if labels[i, c]:
                point = min(points(events, rows[i], parent.CLASSES[c]), key=lambda t: abs(t-centre(rows[i])))
                if (rows[i]['video_path'], point) not in used[c]: add(i)
        if len(used[c]) < budget['positive_quotas'][c]:
            raise ValueError('Insufficient distinct positive training events under spread constraints')
    for i in order:
        if len(chosen) >= budget['train_windows']: break
        if not labels[i].any() and bool((weights[i] == 1).all()): add(i)
    if len(chosen) != budget['train_windows']:
        raise ValueError('Insufficient unambiguous background under spread constraints')
    return sorted(chosen)


def select_calibration(rows, labels, events, budget):
    selected = set()
    for video in sorted({r['video_path'] for r in rows}):
        indices = [i for i, r in enumerate(rows) if r['video_path'] == video]
        for c, label in enumerate(parent.CLASSES):
            for point in points(events, rows[indices[0]], label):
                i = min(indices, key=lambda j: abs(centre(rows[j])-point))
                if not labels[i, c] or abs(centre(rows[i])-point) > 2500:
                    raise ValueError('Calibration event is not covered by the fixed window grid')
                selected.add(i)
    _, distance = parent.previous.targets(rows, events)
    for i in np.random.default_rng(budget['seed']).permutation(len(rows)).tolist():
        if len(selected) >= budget['calibration_windows']: break
        if not labels[i].any() and bool((distance[i] >= 8000).all()): selected.add(i)
    if len(selected) != budget['calibration_windows']:
        raise ValueError('Cannot create prescribed calibration panel')
    return sorted(selected)


class ReadOnly:
    def check(self, boundary=False): pass
    def cache_write(self, *args, **kwargs): raise ValueError('Source caches are read-only')


def make_model(plan, adapt):
    backbone = probe.cpu_extractor().backbone
    model = PilotModel(nn.Sequential(*list(backbone.blocks)[4:]), parent.make_head(), adapt)
    model.head.load_state_dict(runner.load_tensor(ROOT/plan['head_source']['path'])['model'], strict=True)
    return model


class PilotModel(nn.Module):
    def __init__(self, suffix, head, adapt):
        super().__init__()
        self.suffix, self.head = suffix, head
        self.suffix.requires_grad_(False)
        self.suffix[0].requires_grad_(adapt)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.suffix.eval()  # BN buffers always fixed; trainable affine parameters still receive gradients.
        return self

    def forward(self, prefix, mask):
        values = []
        for j in range(len(prefix)):
            values.append(prefix.new_zeros((1, 2048)) if bool(mask[0, j]) else self.suffix(prefix[j:j+1]))
        return self.head(torch.stack(values, dim=1), mask)


def prepare():
    proof = runner.read_json(probe.WORK/'verification.json')
    if not proof['resource_gate_passed']: raise ValueError('D resource gate failed')
    for file, sha in proof['artifact_sha256'].items():
        if runner.digest(probe.WORK/file) != sha: raise ValueError('Verified D changed')
    context, bplan = parent.prepare()
    bproof = runner.read_json(parent.WORK/'verification.json')
    for file, sha in bproof['artifact_sha256'].items():
        if runner.digest(parent.WORK/file) != sha: raise ValueError('Verified B artifact changed')
    budget = runner.read_json(BUDGET)
    source = context['A']['previous'][0]
    dataset = source[0][0]['dataset']
    cal_rows = [r for rows in source[5]['validation_rows']['calibration'].values() for r in rows]
    cal_labels = context['A']['validation_labels']['calibration']
    events = context['A']['events']
    train_ids = select_train(context['rows'], context['labels'], context['weights'], events, budget)
    cal_ids = select_calibration(cal_rows, cal_labels, events, budget)
    train, calibration = parent.load_training(context, bplan, 8192, ReadOnly())
    recipe = parent.previous.base.previous.matched.toml('video-extractors.toml')
    panels = {}
    for split, rows, ids, labels, masks in [
            ('train', context['rows'], train_ids, context['labels'], train[1]),
            ('calibration', cal_rows, cal_ids, cal_labels, calibration[1])]:
        panels[split] = []
        for i in ids:
            row = rows[i]
            left, central, right = parent.combined.data.cache.windows_for(row, 'x3d_s', recipe)
            intervals = [left, *central, right]
            mask = masks[i].tolist()
            if any(mask[1:5]) or any(x is None and not m for x, m in zip(intervals, mask)):
                raise ValueError('Invalid legacy native-clip mask')
            panels[split].append({'source_index': i, 'row': row, 'mask': mask,
                'intervals': [list(x) if x is not None else None for x in intervals],
                'labels': labels[i].tolist(),
                'weights': context['weights'][i].tolist() if split == 'train' else [1.]*4})
    if {x['row']['match_id'] for x in panels['train']} & {x['row']['match_id'] for x in panels['calibration']}:
        raise ValueError('Train/calibration match leakage')
    head_path = parent.WORK/'joint-8192/best.pt'
    plan = {'stage': 'SAI-40E-paired-quality-screen', 'budget': budget, 'classes': list(parent.CLASSES),
        'panels': panels, 'input_recipe': recipe, 'dataset_root': dataset.relative_to(ROOT).as_posix(),
        'environment': bplan['environment'], 'head_source': {'path': head_path.relative_to(ROOT).as_posix(), 'sha256': runner.digest(head_path)},
        'prefix_shape': [6, 96, 13, 12, 12], 'prefix_dtype': 'float32',
        'prefix': 'Frozen X3D blocks0..3; cache unpooled maps, NOT old2048 feature vectors. Same182crop/32s/six native clips in both arms.',
        'training': 'Seed42; warm-start same B joint8192 head, same generic X3D suffix. Frozen vs train blocks4 only. Fixed BN, FP32, Adam, effective16 via exact weighted-loss accumulation; epoch0 eligible, unweighted four-class selected-calibration BCE selection.',
        'selection': '512 train: distinct-event positive quotas and max4 windows/match; fill distant four-class background.128 calibration: nearest window for every calibration event plus distant background. Selection is stratified; window AP is NOT full-match event AP/F1.',
        'gate': 'Adapt minus frozen: mean AP(Substitution,Corner)>=+0.05 and Goal AP>=-0.03. Engineering screen on selected calibration; follow with one full-event validation only if passed. No automatic deployment.',
        'resume': 'Prefix cache per window; training checkpoint each epoch. Pause at optimizer-group boundary; interrupted epoch repeats from saved checkpoint. Hard total2h includes cache and training after preflight; no automatic extension.',
        'test_used': False, 'confirmation_panel_used': False}
    with patch.object(torch.cuda, 'is_available', return_value=False):
        seed_everything(budget['seed'])
        model = make_model(plan, True)
        plan['initial_model_sha256'] = parent.base.state_digest(model)
    if sum(p.numel() for p in model.suffix.parameters() if p.requires_grad) != 1347440:
        raise ValueError('Unexpected suffix parameter count')
    paths = [Path(__file__), BUDGET, ROOT/'tests/test_x3d_adaptation_pilot.py', Path(probe.__file__),
        ROOT/'scripts/verify_sai_x3d_adaptation_probe.py', probe.WORK/'verification.json',
        parent.WORK/'plan.json', parent.WORK/'verification.json', head_path,
        ROOT/'src/video_event_highlights/training/state.py']
    plan['provenance'] = {p.relative_to(ROOT).as_posix(): runner.digest(p) for p in paths}
    plan['provenance'].update(runner.read_json(probe.WORK/'plan.json')['provenance'])
    return plan


def decode(plan, item):
    row = item['row']; path = ROOT/plan['dataset_root']/row['video_path']
    if path.stat().st_mtime_ns != row['source_mtime_ns']: raise ValueError('Selected source video changed')
    indices = [j for j, masked in enumerate(item['mask']) if not masked]
    with probe.SequentialWindows(path, [tuple(item['intervals'][j]) for j in indices], row['duration_ms'], 13) as decoder:
        clips = []
        for clip in decoder:
            if any(clip.padded): raise ValueError('Selected native interval unexpectedly padded; no silent replacement')
            clips.append(probe.prepare_video_input(clip.frames, plan['input_recipe'], 'x3d_s'))
    if len(clips) != len(indices): raise ValueError('Missing native input')
    return list(zip(indices, clips))


def cache_path(split, i):
    return WORK/'cache'/split/f'{i:05d}.pt'


def load_prefix(plan, split, i, run_id):
    item = plan['panels'][split][i]
    payload = runner.load_tensor(cache_path(split, i))
    x = payload['prefix']
    if (payload['identity'] != identity([run_id, split, i]) or payload['window_key'] != list(key(item['row'])) or
            payload['mask'] != item['mask'] or list(x.shape) != plan['prefix_shape'] or
            x.dtype != torch.float32 or not bool(torch.isfinite(x).all()) or
            bool(x[torch.tensor(item['mask'])].count_nonzero())):
        raise ValueError('Invalid prefix cache provenance/shape/mask')
    return x


def cache_prefixes(plan, guard, run_id):
    prefix = None
    hashes = {}
    started = time.monotonic(); generated = 0
    try:
        for split, items in plan['panels'].items():
            for i, item in enumerate(items):
                guard.check(boundary=True); path = cache_path(split, i)
                if not path.exists():
                    if prefix is None:
                        prefix = nn.Sequential(*list(probe.cpu_extractor().backbone.blocks)[:4]).eval().requires_grad_(False).cuda()
                    values = torch.zeros(plan['prefix_shape'])
                    for j, x in decode(plan, item):
                        guard.check()
                        with torch.inference_mode(): z = prefix(x.unsqueeze(0).cuda()).cpu()[0]
                        if list(z.shape) != plan['prefix_shape'][1:]: raise ValueError('Prefix shape changed')
                        values[j] = z
                    guard.cache_write(path, {'identity': identity([run_id, split, i]),
                        'window_key': list(key(item['row'])), 'mask': item['mask'], 'prefix': values})
                    generated += 1
                    print(f'E prefix {split} {i+1}/{len(items)}', flush=True)
                load_prefix(plan, split, i, run_id)
                hashes[path.relative_to(WORK).as_posix()] = runner.digest(path)
        manifest = {'identity': run_id, 'files': hashes}
        runner.frozen_json(WORK/'cache-manifest.json', manifest)
        runner.atomic_json(WORK/'cache-session.json', {'generated_windows': generated,
            'elapsed_seconds_including_integrity_reads': time.monotonic()-started,
            'quality_measured': False})
        return runner.digest(WORK/'cache-manifest.json')
    finally:
        del prefix; gc.collect(); torch.cuda.empty_cache()


def evaluation(model, plan, run_id, guard, device):
    model.eval(); logits = []
    with torch.no_grad():
        for i, item in enumerate(plan['panels']['calibration']):
            guard.check()
            x = load_prefix(plan, 'calibration', i, run_id).to(device)
            mask = torch.tensor([item['mask']], device=device)
            logits.append(model(x, mask).cpu())
    logits = torch.cat(logits)
    labels = torch.tensor([x['labels'] for x in plan['panels']['calibration']])
    if not torch.isfinite(logits).all(): raise ValueError('Nonfinite calibration logits')
    return {'bce': float(nn.functional.binary_cross_entropy_with_logits(logits, labels)),
        'window_AP': [float(average_precision_score(labels[:, c], logits.sigmoid()[:, c])) for c in range(4)],
        'positive_windows': labels.sum(0).tolist()}, logits


def accumulated_step(model, optimizer, group, loader, labels, weights, adapt, check):
    optimizer.zero_grad(set_to_none=True)
    denominator = weights[group].sum()
    if denominator <= 0: raise ValueError('Zero weighted-loss denominator')
    warnings = set()
    for i in group:
        check()
        value, mask = loader(i)
        loss = (nn.functional.binary_cross_entropy_with_logits(model(value, mask), labels[i:i+1], reduction='none')*weights[i:i+1]).sum()/denominator
        if not torch.isfinite(loss): raise ValueError('Nonfinite pilot loss')
        warnings.update(probe.backward(loss, adapt))
    optimizer.step()
    return warnings


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def fit_arm(plan, adapt, run_id, manifest_sha, guard, device='cuda'):
    # CPU synthetic verification must also suppress Adam's CUDA graph health query.
    with patch.object(torch.cuda, 'is_available', return_value=False) if device == 'cpu' else nullcontext():
        return _fit_arm(plan, adapt, run_id, manifest_sha, guard, device)


def _fit_arm(plan, adapt, run_id, manifest_sha, guard, device):
    started = time.monotonic()
    name = 'adapt_suffix' if adapt else 'frozen'; folder = WORK/name; folder.mkdir(exist_ok=True)
    sid = identity([run_id, name, manifest_sha]); report_path = folder/'report.json'
    if report_path.exists():
        report = runner.read_json(report_path)
        if report['identity'] != sid or runner.digest(folder/'best.pt') != report['weights_sha256'] or runner.digest(folder/'calibration-scores.pt') != report['scores_sha256']:
            raise ValueError('Completed pilot arm changed')
        return report
    if device == 'cpu':
        with patch.object(torch.cuda, 'is_available', return_value=False): seed_everything(plan['budget']['seed'])
    else:
        seed_everything(plan['budget']['seed'])
    if device == 'cuda': torch.cuda.reset_peak_memory_stats()
    model = make_model(plan, adapt).to(device)
    if parent.base.state_digest(model) != plan['initial_model_sha256']: raise ValueError('Unpaired initial state')
    optimizer = torch.optim.Adam([{'params': model.head.parameters(), 'lr': plan['budget']['head_lr']},
        {'params': [p for p in model.suffix.parameters() if p.requires_grad], 'lr': plan['budget']['suffix_lr']}])
    frozen = {n: p.detach().cpu().clone() for n, p in model.suffix.named_parameters() if not p.requires_grad}
    buffers = {n: b.detach().cpu().clone() for n, b in model.suffix.named_buffers()}
    suffix_before = {n: p.detach().cpu().clone() for n, p in model.suffix[0].named_parameters()}
    checkpoint = folder/'checkpoint.pt'
    if checkpoint.exists():
        state = runner.load_tensor(checkpoint)
        if state['identity'] != sid: raise ValueError('Wrong training checkpoint')
        model.load_state_dict(state['model'], strict=True); optimizer.load_state_dict(state['optimizer']); restore_rng(state['rng'])
    else:
        initial, _ = evaluation(model, plan, run_id, guard, device)
        state = {'identity': sid, 'epoch': 0, 'best_epoch': 0, 'best_bce': initial['bce'],
            'best_model': cpu_state(model), 'history': [initial], 'stale': 0, 'warnings': []}
        state.update(model=cpu_state(model), optimizer=optimizer.state_dict(), rng=rng_state())
        guard.cache_write(checkpoint, state)
    labels = torch.tensor([x['labels'] for x in plan['panels']['train']], device=device)
    weights = torch.tensor([x['weights'] for x in plan['panels']['train']], device=device)
    def loader(i):
        x = load_prefix(plan, 'train', i, run_id).to(device)
        return x, torch.tensor([plan['panels']['train'][i]['mask']], device=device)
    for epoch in range(state['epoch']+1, plan['budget']['max_epochs']+1):
        if state['stale'] >= plan['budget']['patience']: break
        model.train()
        order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(plan['budget']['seed']+epoch)).tolist()
        warnings = set(state['warnings'])
        for start in range(0, len(order), plan['budget']['effective_batch_size']):
            guard.check(boundary=True)
            group = order[start:start+plan['budget']['effective_batch_size']]
            warnings.update(accumulated_step(model, optimizer, group, loader, labels, weights, adapt, guard.check))
        result, _ = evaluation(model, plan, run_id, guard, device)
        state['epoch'] = epoch; state['history'].append(result); state['stale'] += 1; state['warnings'] = sorted(warnings)
        if result['bce'] < state['best_bce']:
            state.update(best_bce=result['bce'], best_epoch=epoch, best_model=cpu_state(model), stale=0)
        state.update(model=cpu_state(model), optimizer=optimizer.state_dict(), rng=rng_state())
        guard.cache_write(checkpoint, state)
        print(f'E {name} epoch {epoch}/{plan["budget"]["max_epochs"]}: cal BCE {result["bce"]:.6f}, AP {result["window_AP"]}', flush=True)
    if any(not torch.equal(p.detach().cpu(), frozen[n]) for n, p in model.suffix.named_parameters() if n in frozen):
        raise ValueError('Frozen suffix parameter changed')
    if any(not torch.equal(b.cpu(), buffers[n]) for n, b in model.suffix.named_buffers()): raise ValueError('BN buffer changed')
    changed = any(not torch.equal(p.detach().cpu(), suffix_before[n]) for n, p in model.suffix[0].named_parameters())
    if adapt and not changed: raise ValueError('Suffix did not receive updates')
    model.load_state_dict(state['best_model'], strict=True)
    best_result, scores = evaluation(model, plan, run_id, guard, device)
    guard.cache_write(folder/'best.pt', {'identity': sid, 'epoch': state['best_epoch'], 'model': cpu_state(model)})
    guard.cache_write(folder/'calibration-scores.pt', {'identity': sid, 'logits': scores})
    report = {'identity': sid, 'adapt_suffix': adapt, 'epochs_completed': state['epoch'], 'best_epoch': state['best_epoch'],
        'selected_calibration': best_result, 'history': state['history'], 'suffix_updated_during_training': changed,
        'frozen_parameters_unchanged': True, 'bn_buffers_unchanged': True, 'backward_warnings': state['warnings'],
        'completion_session_seconds': time.monotonic()-started,
        'completion_session_peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated() if device == 'cuda' else 0,
        'completion_session_peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved() if device == 'cuda' else 0,
        'weights_sha256': runner.digest(folder/'best.pt'), 'scores_sha256': runner.digest(folder/'calibration-scores.pt')}
    runner.atomic_json(report_path, report)
    del model, optimizer; gc.collect()
    if device == 'cuda': torch.cuda.empty_cache()
    return report


def screen(reports, budget):
    a = reports['adapt_suffix']['selected_calibration']['window_AP']
    f = reports['frozen']['selected_calibration']['window_AP']
    delta = [x-y for x, y in zip(a, f)]
    return {'per_class_window_AP_change': delta, 'mean_sub_corner_AP_gain': (delta[1]+delta[2])/2,
        'passed': (delta[1]+delta[2])/2 >= budget['minimum_mean_sub_corner_AP_gain'] and delta[0] >= -budget['maximum_goal_AP_drop'],
        'interpretation': 'Heuristic selected-window calibration screen only; no full-match event quality or production acceptance.'}


def validate_plan(plan):
    for path, sha in plan['provenance'].items():
        if runner.digest(ROOT/path) != sha: raise ValueError(f'Pinned source changed: {path}')
    for items in plan['panels'].values():
        for item in items:
            row = item['row']
            if (ROOT/plan['dataset_root']/row['video_path']).stat().st_mtime_ns != row['source_mtime_ns']:
                raise ValueError('Selected source video changed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(); action.add_argument('--check', action='store_true'); action.add_argument('--resume', action='store_true')
    parser.add_argument('--session-minutes', type=float); args = parser.parse_args()
    if not args.check and (args.session_minutes is None or not math.isfinite(args.session_minutes) or args.session_minutes <= 0): parser.error('Specify positive --session-minutes')
    runner.torch = torch; torch.set_num_threads(1); WORK.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for work in (probe.WORK, parent.WORK, WORK): stack.enter_context(runner.locked_session(work, args.resume))
        if args.check:
            plan = prepare(); runner.frozen_json(WORK/'plan.json', plan)
            # One bounded real CPU forward to verify the prefix split, not training or cache generation.
            item = next(x for x in plan['panels']['train'] if not any(x['mask']))
            clip = decode(plan, item)[0][1].unsqueeze(0)
            backbone = probe.cpu_extractor().backbone.eval()
            with torch.inference_mode():
                z = clip
                for block in list(backbone.blocks)[:4]: z = block(z)
                y = z
                for block in list(backbone.blocks)[4:]: y = block(y)
                error = float((y-backbone(clip)).abs().max())
            if list(z.shape)[1:] != plan['prefix_shape'][1:] or error > 1e-6 or torch.cuda.is_initialized(): raise ValueError('CPU prefix split parity failed')
            runner.atomic_json(WORK/'preparation-verification.json', {'protocol_sha256': runner.digest(WORK/'plan.json'),
                'prefix_shape_per_clip': list(z.shape), 'split_forward_max_abs_error': error,
                'nominal_prefix_cache_bytes': math.prod(plan['prefix_shape'])*4*sum(map(len, plan['panels'].values())),
                'initial_model_sha256': plan['initial_model_sha256'], 'gpu_used': False, 'training_executed': False,
                'support': {s: {'windows': len(items), 'positive_windows': np.asarray([x['labels'] for x in items]).sum(0).tolist(),
                    'matches': len({x['row']['match_id'] for x in items})} for s, items in plan['panels'].items()}})
            print(f'SAI-40E CPU preparation complete: {WORK/"preparation-verification.json"}'); return
        plan = runner.read_json(WORK/'plan.json'); validate_plan(plan)
        prep = runner.read_json(WORK/'preparation-verification.json')
        if prep['protocol_sha256'] != runner.digest(WORK/'plan.json'): raise ValueError('Preparation proof mismatch')
        seed_everything(plan['budget']['seed'])  # CUBLAS policy before the first CUDA operation, including prefix extraction.
        if not torch.cuda.is_available() or torch.cuda.get_device_name() != plan['environment']['gpu']: raise ValueError('Approved local GPU required')
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        guard = ArtifactBudget(plan['budget'], args.session_minutes, work=WORK, budget_file=BUDGET)
        run_id = identity(plan)
        try:
            remaining = max(0, prep['nominal_prefix_cache_bytes']-guard.cache_used)
            if shutil.disk_usage(WORK).free < remaining+256*2**20: raise runner.StopRun('Insufficient prefix-cache disk space')
            guard.check(boundary=True); manifest_sha = cache_prefixes(plan, guard, run_id)
            reports = {}
            for adapt in (False, True):
                guard.check(boundary=True)
                reports['adapt_suffix' if adapt else 'frozen'] = fit_arm(plan, adapt, run_id, manifest_sha, guard)
            runner.atomic_json(WORK/'summary.json', {'identity': run_id, 'cases': reports, 'screen': screen(reports, plan['budget']),
                'full_event_quality_measured': False, 'test_used': False, 'confirmation_panel_used': False})
            print(f'SAI-40E paired quality screen complete: {WORK/"summary.json"}', flush=True)
        except runner.StopRun as error: print(str(error), flush=True)
        finally: guard.close()


if __name__ == '__main__': main()
