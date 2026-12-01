"""SAI-40B: manual X3D head/selection x train-volume comparison on read-only caches."""
import argparse
from contextlib import ExitStack
import gc
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import run_sai_multilabel as previous

ROOT, runner, base, combined = previous.ROOT, previous.runner, previous.base, previous.combined
WORK = ROOT/'runs/sai-multilabel-factorial'
BUDGET = ROOT/'configs/multilabel-factorial-budget.json'
CLASSES = previous.CLASSES
SLUGS = ('goal', 'substitution', 'corner', 'shots-on-target')


def stages(size, separate):
    return ([{'id': f'binary-{size}-{slug}', 'size': size, 'indices': [i], 'separate': True}
             for i, slug in enumerate(SLUGS)] if separate else
            [{'id': f'joint-{size}', 'size': size, 'indices': list(range(4)), 'separate': False}])


def all_stages():
    return stages(8192, False)+stages(4096, True)+stages(8192, True)


def make_head(index=None):
    """Binary row starts at exactly its corresponding fresh four-output state."""
    joint = previous.make_head('x3d')
    if index is None:
        return joint
    if index not in range(len(CLASSES)):
        raise ValueError('Unknown output row')
    with torch.random.fork_rng(devices=[]):
        binary = base.make_head('x3d')
    source = joint.state_dict()
    state = {}
    for key, value in binary.state_dict().items():
        if source[key].shape != (4, *value.shape[1:]) or value.shape[0] != 1:
            raise ValueError('Expected an X3D head with independent linear output rows')
        state[key] = source[key][index:index+1].clone()
    binary.load_state_dict(state, strict=True)
    return binary


def expanded_rows(base_rows, extra_rows):
    keys = lambda rows: [(r['video_path'], r['start_ms'], r['end_ms']) for r in rows]
    rows = list(base_rows)+list(extra_rows)
    if len(set(keys(rows))) != len(rows):
        raise ValueError('Base/extra train windows must be unique and disjoint')
    if any(r['split'] != 'train' for r in rows):
        raise ValueError('Expanded sample contains non-training data')
    return rows


class ArtifactBudget(runner.Budget):
    def check(self, boundary=False):
        super().check(boundary=boundary)
        if boundary and sum(p.stat().st_size for p in self.work.rglob('*') if p.is_file()) > self.cache_cap:
            raise runner.StopRun('SAI-40B checkpoint/artifact disk limit reached')


def prepare():
    context, parent = previous.prepare()
    if parent != runner.read_json(previous.WORK/'plan.json'):
        raise ValueError('SAI-40A source protocol changed')
    proof = runner.read_json(previous.WORK/'verification.json')
    for flag in ('all_five_checkpoint_epoch_selections_verified', 'all_five_cpu_calibration_bce_verified',
                 'all_40_event_reports_reproduced_exactly', 'macro_and_goal_reference_statistics_verified'):
        if not proof[flag]:
            raise ValueError('Complete and verify SAI-40A first')
    for file, sha in proof['artifact_sha256'].items():
        if runner.digest(previous.WORK/file) != sha:
            raise ValueError('Verified SAI-40A artifact changed')
    budget = runner.read_json(BUDGET)
    for field in ('seed', 'head_batch_size', 'max_epochs', 'patience', 'learning_rate', 'positive_radius_ms', 'outer_radius_ms'):
        if budget[field] != parent['budget'][field]:
            raise ValueError('Keep optimizer/selection settings of the paired control')
    source = context['previous'][0]
    h06 = source[4]
    rows = expanded_rows(h06['samples']['base4096'], h06['samples']['extra4096'])
    if len(rows) != 8192:
        raise ValueError('Expected exactly 8192 existing train windows')
    labels, distance = previous.targets(rows, context['events'])
    weights = previous.loss_weights(labels, distance, True, budget)
    if (not torch.equal(labels[:4096], context['labels']['x3d'])
            or not torch.equal(weights[:4096], context['weights']['x3d'])
            or not torch.equal(labels[:, :1], source[3])):
        raise ValueError('Base targets/weights or H06 Goal row order changed')
    validation_matches = {r['match_id'] for split in source[5]['validation_rows'].values() for rr in split.values() for r in rr}
    if {r['match_id'] for r in rows} & validation_matches:
        raise ValueError('Expanded train sample overlaps calibration/development')
    reference = runner.read_json(previous.WORK/'x3d/comparison.json')
    audio_reference = runner.read_json(previous.WORK/'audio/comparison.json')
    for name, report in [('x3d', reference), ('audio', audio_reference)]:
        if runner.digest(previous.WORK/name/'comparison.json') != runner.read_json(previous.WORK/'summary.json')['stages'][name]['report_sha256']:
            raise ValueError('Verified reference report changed')
        for file, key in [('best.pt', 'weights_sha256'), ('assessment-scores.pt', 'scores_sha256')]:
            if runner.digest(previous.WORK/name/file) != report[key] or report[key] != proof['stages'][name][key]:
                raise ValueError('Reference weights/scores changed')
    initial = {}
    for index in (None, 0, 1, 2, 3):
        with patch.object(torch.cuda, 'is_available', return_value=False):
            previous.previous.seed_everything(budget['seed'])
            initial['joint' if index is None else SLUGS[index]] = base.state_digest(make_head(index))
    if initial['joint'] != parent['initial_state_sha256']['x3d']:
        raise ValueError('Joint initialization differs from existing 4096 control')
    paths = [Path(__file__), BUDGET, ROOT/'tests/test_multilabel_factorial.py',
             ROOT/'scripts/run_sai_multilabel.py', ROOT/'scripts/run_sai_goal_context_loss.py',
             ROOT/'scripts/run_sai_goal_data.py', ROOT/'scripts/cache_sai_goal_data.py',
             ROOT/'src/video_event_highlights/training/contextual.py', ROOT/'src/video_event_highlights/training/state.py',
             previous.WORK/'plan.json', previous.WORK/'verification.json', previous.WORK/'summary.json',
             previous.WORK/'x3d/comparison.json', previous.WORK/'x3d/best.pt', previous.WORK/'x3d/assessment-scores.pt',
             previous.WORK/'audio/comparison.json', previous.WORK/'audio/assessment-scores.pt']
    # Pin the existing 4096 extra X3D row caches, without copying/extracting them.
    extra_root = combined.data.WORK/'cache/x3d_s'
    if not extra_root.is_dir():
        raise FileNotFoundError(f'Restore completed H06 X3D caches: {extra_root}')
    extra_paths = [extra_root/f'{i:05d}.pt' for i in range(4096)]
    extra_sha = {p.relative_to(ROOT).as_posix(): runner.digest(p) for p in extra_paths}
    audit = {'base4096': previous.describe(rows[:4096], context['events'], labels[:4096], distance[:4096]),
             'extra4096': previous.describe(rows[4096:], context['events'], labels[4096:], distance[4096:]),
             'expanded8192': previous.describe(rows, context['events'], labels, distance)}
    plan = {'stage': 'SAI-40B', 'model': 'x3d', 'classes': list(CLASSES), 'budget': budget,
        'groups': [{'size': 8192, 'separate': False}, {'size': 4096, 'separate': True}, {'size': 8192, 'separate': True}],
        'stages': all_stages(), 'initial_state_sha256': initial, 'environment': parent['environment'],
        'source_A_identity': previous.audio.baseline.extractors.identity(parent),
        'source_A_verification_sha256': runner.digest(previous.WORK/'verification.json'),
        'reference_joint4096': {'path': 'runs/sai-multilabel/x3d/comparison.json', 'sha256': runner.digest(previous.WORK/'x3d/comparison.json')},
        'audio_scores': {'path': 'runs/sai-multilabel/audio/assessment-scores.pt', 'sha256': audio_reference['scores_sha256']},
        'audit': audit, 'rows_identity': previous.audio.baseline.extractors.identity(rows),
        'labels_identity': previous.audio.baseline.extractors.identity(labels.tolist()),
        'weights_identity': previous.audio.baseline.extractors.identity(weights.tolist()),
        'extra_cache_sha256': extra_sha, 'h06_identity': context['previous'][1]['h06_identity'],
        'training': 'Fresh seed42 linear X3D temporal heads. Joint selection: unweighted macro calibration BCE; binary: own class calibration BCE. Same Adam/batch16/max100/patience15/context weighting. Matching initial output rows and epoch shuffles; epoch0 eligible.',
        'interpretation': 'Factors are data volume and head-training/selection scheme. X3D output rows have no shared learned temporal layers. Binary class-wise loss normalization and checkpoint selection differ from joint; this is not isolation of competition between classes. Equal epoch cap gives8192 more updates, not compute-matched training.',
        'evaluation': 'Frozen A postprocessing, audio4 scores and old Goal-audio diagnostic for every cell; class-wise LOMO fit on other five only. No audio retraining or new recipe search. Keep all four cells and all seeds; no production winner selected automatically.',
        'new_feature_extraction': False, 'test_used': False, 'confirmation_panel_used': False,
        'provenance': {p.relative_to(ROOT).as_posix(): runner.digest(p) for p in paths}}
    return {'A': context, 'A_plan': parent, 'labels': labels, 'weights': weights, 'rows': rows}, plan


def load_training(context, plan, size, guard):
    source = context['A']['previous'][0]
    prepared, _, _, goal_labels, h06, _, _, _ = source
    with combined.frozen_features_only(), patch.object(torch.cuda, 'empty_cache'):
        train = combined.data.base_data(prepared, h06, 'x3d', 0, combined.ReadOnly(guard))
        if size == 8192:
            extra = combined.data.cache.read_extra(prepared, h06, 'x3d_s', goal_labels, combined.ReadOnly(guard), plan['h06_identity'])
            train = tuple(torch.cat((a, b)) for a, b in zip(train, extra, strict=True))
        calibration = combined.data.base_data(prepared, h06, 'x3d', 1, combined.ReadOnly(guard))
    if not torch.equal(train[2], context['labels'][:size, :1]):
        raise ValueError('Feature order differs from expanded annotation targets')
    return ((train[0], train[1], context['labels'][:size]),
            (calibration[0], calibration[1], context['A']['validation_labels']['calibration']))


def stage_identity(identity, spec):
    return previous.audio.baseline.extractors.identity([identity, spec])


def train_group(context, plan, specs, guard, identity, *, device='cuda'):
    pending = [s for s in specs if not (WORK/s['id']/'best.pt').exists()]
    if not pending:
        return
    train, calibration = load_training(context, plan, specs[0]['size'], guard)
    for spec in pending:
        guard.check(boundary=True)
        folder = WORK/spec['id']; folder.mkdir(parents=True, exist_ok=True)
        previous.previous.seed_everything(plan['budget']['seed'])
        index = spec['indices'][0] if spec['separate'] else None
        model = make_head(index)
        initial = plan['initial_state_sha256'][SLUGS[index] if index is not None else 'joint']
        if base.state_digest(model) != initial:
            raise ValueError('Paired initial output state changed')
        model = model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=plan['budget']['learning_rate'])
        subset = lambda data: (data[0], data[1], data[2][:, spec['indices']])
        print(f'SAI-40B training {spec["id"]}: {len(train[2])} windows, max100/patience15', flush=True)
        sid = stage_identity(identity, spec)
        epoch = base.fit(model, optimizer, subset(train), subset(calibration),
                         context['weights'][:spec['size'], spec['indices']], guard, folder, sid, plan['budget'])
        runner.atomic_bytes(folder/'best.pt', runner.tensor_bytes({'identity': sid, 'epoch': epoch, 'model': model.state_dict()}))
        del model, optimizer
        gc.collect()
    del train, calibration
    gc.collect()


def validate_report(folder, sid):
    report = runner.read_json(folder/'comparison.json')
    if report['identity'] != sid:
        raise ValueError('Wrong completed stage identity')
    for file, key in [('best.pt', 'weights_sha256'), ('assessment-scores.pt', 'scores_sha256')]:
        if runner.digest(folder/file) != report[key]:
            raise ValueError('Completed stage artifact changed')
    return report


def assess_group(context, plan, specs, guard, identity):
    pending = [s for s in specs if not (WORK/s['id']/'comparison.json').exists()]
    for spec in specs:
        if spec not in pending:
            validate_report(WORK/spec['id'], stage_identity(identity, spec))
    if not pending:
        return
    data = None
    sound = runner.load_tensor(ROOT/plan['audio_scores']['path'])
    if runner.digest(ROOT/plan['audio_scores']['path']) != plan['audio_scores']['sha256']:
        raise ValueError('Shared frozen audio changed')
    for spec in pending:
        guard.check(boundary=True)
        folder = WORK/spec['id']; sid = stage_identity(identity, spec)
        path = folder/'assessment-scores.pt'
        checkpoint = runner.load_tensor(folder/'best.pt')
        if checkpoint['identity'] != sid:
            raise ValueError('Wrong best-model identity')
        if not path.exists():
            if data is None:
                data = previous.load_video(context['A'], context['A_plan'], 'x3d', 2, guard)
            model = make_head(spec['indices'][0] if spec['separate'] else None).cuda().eval()
            model.load_state_dict(checkpoint['model'], strict=True)
            subset = (data[0], data[1], data[2][:, spec['indices']])
            values = base.predict(model, subset, plan['budget']['head_batch_size'], guard)[1]
            runner.atomic_bytes(path, runner.tensor_bytes({'identity': sid, 'scores': values}))
            del model
        payload = runner.load_tensor(path); values = payload['scores']
        if (payload['identity'] != sid or values.shape != (33107, len(spec['indices']))
                or not torch.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all()):
            raise ValueError('Invalid cached class probabilities')
        results = {CLASSES[j]: previous.evaluate_class(context['A'], context['A_plan'], 'x3d', j,
                   values[:, column:column+1].double().numpy(), sound['scores'][:, j:j+1].double().numpy(),
                   sound['usable'].numpy(), guard) for column, j in enumerate(spec['indices'])}
        runner.atomic_json(folder/'comparison.json', {'identity': sid, 'stage': spec, 'best_epoch': checkpoint['epoch'],
            'results': results, 'weights_sha256': runner.digest(folder/'best.pt'), 'scores_sha256': runner.digest(path)})
        print(f'SAI-40B stage complete: {spec["id"]}', flush=True)
    del data
    gc.collect()


def aggregate(cells):
    if set(cells) != {'joint4096', 'joint8192', 'binary4096', 'binary8192'}:
        raise ValueError('All four factorial cells are required')
    metrics = {}
    for cell, results in cells.items():
        if set(results) != set(CLASSES):
            raise ValueError('Missing per-class result')
        metrics[cell] = {'classes': results,
            'macro_f1': {mode: float(np.mean([results[c][mode]['summary'][previous.screening.PRIMARY]['f1'] for c in CLASSES]))
                         for mode in previous.screening.MODES},
            'macro_local_tight_ap': {mode: float(np.mean([results[c][mode]['local_tight_ap'] for c in CLASSES]))
                                    for mode in previous.screening.MODES}}
    deltas = {}
    for name, after, before in [('volume_joint', 'joint8192', 'joint4096'), ('volume_binary', 'binary8192', 'binary4096'),
                                 ('separation4096', 'binary4096', 'joint4096'), ('separation8192', 'binary8192', 'joint8192')]:
        deltas[name] = {c: {mode: {'f1': cells[after][c][mode]['summary'][previous.screening.PRIMARY]['f1']-cells[before][c][mode]['summary'][previous.screening.PRIMARY]['f1'],
                                  'local_tight_ap': cells[after][c][mode]['local_tight_ap']-cells[before][c][mode]['local_tight_ap']}
                           for mode in cells[after][c]} for c in CLASSES}
    return metrics, deltas


def summary(plan, identity):
    reference = plan['reference_joint4096']
    if runner.digest(ROOT/reference['path']) != reference['sha256']:
        raise ValueError('Existing factorial control changed')
    cells = {'joint4096': runner.read_json(ROOT/reference['path'])['results']}
    stages_manifest = {}
    for size, separate in ((8192, False), (4096, True), (8192, True)):
        results = {}
        for spec in stages(size, separate):
            folder = WORK/spec['id']
            report = validate_report(folder, stage_identity(identity, spec))
            results.update(report['results'])
            stages_manifest[spec['id']] = {'path': (folder/'comparison.json').relative_to(ROOT).as_posix(),
                                         'sha256': runner.digest(folder/'comparison.json')}
        cells[f'{"binary" if separate else "joint"}{size}'] = results
    metrics, deltas = aggregate(cells)
    runner.atomic_json(WORK/'summary.json', {'identity': identity, 'cells': metrics, 'deltas': deltas,
        'stages': stages_manifest, 'all_nine_new_trainings_complete': True, 'control_joint4096_reused': reference,
        'best_cell_selected': False, 'test_used': False, 'confirmation_panel_used': False})


def check(context, plan):
    train, calibration = load_training(context, plan, 8192, combined.ReadOnly())
    oracle = []
    for row in context['rows']:
        center = (row['start_ms']+row['end_ms'])/2
        events = context['A']['events'][row['video_path']]
        oracle.append([float(any(e['head'] == 'action' and e['label'] == c and abs(e['position_ms']-center) <= 2500
                                 for e in events)) for c in CLASSES])
    if not torch.equal(torch.tensor(oracle), context['labels']):
        raise ValueError('Expanded labels disagree with independent annotation loop')
    checks = {}
    for index in (None, 0, 1, 2, 3):
        with patch.object(torch.cuda, 'is_available', return_value=False):
            previous.previous.seed_everything(plan['budget']['seed']); model = make_head(index).eval()
            previous.previous.seed_everything(plan['budget']['seed']); joint = make_head().eval()
        indices = list(range(4)) if index is None else [index]
        with torch.inference_mode():
            logits = model(calibration[0][:8], calibration[1][:8])
            control = joint(calibration[0][:8], calibration[1][:8])[:, indices]
        error = float((logits-control).abs().max())
        if error > 1e-5 or not torch.isfinite(logits).all():
            raise ValueError('Initial binary output differs from its joint row')
        key = 'joint' if index is None else SLUGS[index]
        if base.state_digest(model) != plan['initial_state_sha256'][key]:
            raise ValueError('Initial CPU head changed')
        checks[key] = {'initial_state_sha256': base.state_digest(model), 'initial_max_abs_logit_error': error,
                       'cpu_calibration_sample_bce': float(torch.nn.functional.binary_cross_entropy_with_logits(logits, calibration[2][:8, indices]))}
    if torch.cuda.is_initialized():
        raise ValueError('CPU preparation initialized CUDA')
    runner.atomic_json(WORK/'preparation-verification.json', {'identity': previous.audio.baseline.extractors.identity(plan),
        'checks': checks, 'expanded_train_shape': list(train[0].shape), 'calibration_shape': list(calibration[0].shape),
        'expanded_positive_windows': train[2].sum(0).tolist(), 'all_8192_labels_independently_verified': True,
        'all_source_caches_read_only': True, 'gpu_used': False, 'optimizer_steps_on_research_data': 0,
        'protocol_sha256': runner.digest(WORK/'plan.json')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--prepare', action='store_true'); action.add_argument('--check', action='store_true')
    action.add_argument('--resume', action='store_true')
    parser.add_argument('--session-minutes', type=float)
    args = parser.parse_args()
    if not (args.prepare or args.check) and (args.session_minutes is None or not math.isfinite(args.session_minutes) or args.session_minutes <= 0):
        parser.error('Specify positive --session-minutes')
    runner.torch = torch; torch.set_num_threads(1)
    context, plan = prepare()
    WORK.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for work, resume in ((previous.WORK, False), (combined.data.WORK, False), (WORK, args.resume)):
            stack.enter_context(runner.locked_session(work, resume))
        runner.frozen_json(WORK/'plan.json', plan)
        if args.check:
            check(context, plan)
            print(f'SAI-40B CPU preparation complete: {WORK/"preparation-verification.json"}', flush=True)
            return
        if args.prepare:
            print(f'SAI-40B prepared without training: {WORK/"plan.json"}', flush=True)
            return
        if not torch.cuda.is_available() or torch.cuda.get_device_name() != plan['environment']['gpu']:
            raise ValueError('Approved local GPU required')
        guard = ArtifactBudget(plan['budget'], args.session_minutes, work=WORK, budget_file=BUDGET)
        try:
            identity = previous.audio.baseline.extractors.identity(plan)
            for group in plan['groups']:
                specs = stages(group['size'], group['separate'])
                guard.check(boundary=True)
                train_group(context, plan, specs, guard, identity)
                assess_group(context, plan, specs, guard, identity)
            summary(plan, identity)
            print(f'SAI-40B complete: {WORK/"summary.json"}', flush=True)
        except runner.StopRun as error:
            print(str(error), flush=True)
        finally:
            gc.collect(); torch.cuda.empty_cache(); guard.close()


if __name__ == '__main__':
    main()
