"""SAI-40A: manual four-label recipe transfer on completed, read-only caches.

One sigmoid per event, not a softmax. Stage A is an initial transfer experiment;
poor results require error analysis before deciding whether to keep Goal only.
"""
import argparse
from contextlib import ExitStack
import gc
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import run_sai_goal_repeats as previous
from video_event_highlights.data.protocol import normalise_events

ROOT, runner, base, combined = previous.ROOT, previous.runner, previous.base, previous.combined
audio, screening = combined.audio, previous.screening
WORK = ROOT / 'runs/sai-multilabel'
BUDGET = ROOT / 'configs/multilabel-budget.json'
CLASSES = ('Goal', 'Substitution', 'Corner', 'Shots on target')
MODELS = previous.MODELS
SPLITS = ('train', 'calibration', 'assessment')


def widen(linear):
    """Keep the binary control's Goal initialization and CPU RNG stream."""
    with torch.random.fork_rng(devices=[]):
        result = nn.Linear(linear.in_features, len(CLASSES), bias=linear.bias is not None)
    with torch.no_grad():
        result.weight[0].copy_(linear.weight[0])
        if linear.bias is not None:
            result.bias[0].copy_(linear.bias[0])
        if torch.count_nonzero(linear.weight) == 0:
            result.weight.zero_()
    return result


def make_head(name):
    model = audio.GoalAudio() if name == 'audio' else base.make_head(name)
    if name == 'audio':
        model.features[-1] = widen(model.features[-1])
    elif name == 'resnet-transformer':
        model.head.classifier = widen(model.head.classifier)
    else:
        head = model if name == 'slowfast' else model.head
        for attribute in ('classifier', 'order', 'outer'):
            setattr(head, attribute, widen(getattr(head, attribute)))
    return model


def canonical_points(events):
    """Collapse exact same-class timestamps, retaining nearby distinct events."""
    return {label: sorted({e['position_ms'] for e in events
                          if e['head'] == 'action' and e['label'] == label}) for label in CLASSES}


def targets(rows, events, radius=2500):
    distances = np.full((len(rows), len(CLASSES)), np.inf, dtype=np.float32)
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row['video_path'], []).append(i)
    for video, indices in groups.items():
        centers = np.array([(rows[i]['start_ms'] + rows[i]['end_ms']) / 2 for i in indices])
        for j, points in enumerate(canonical_points(events[video]).values()):
            if points:
                distances[indices, j] = np.min(np.abs(centers[:, None] - np.array(points)[None, :]), axis=1)
    distance = torch.from_numpy(distances)
    return (distance <= radius).float(), distance


def loss_weights(labels, distances, contextual, budget):
    if not contextual:
        return torch.ones_like(labels)
    return torch.cat([base.context_weights(distances[:, j:j+1], labels[:, j:j+1],
                     budget['positive_radius_ms'], budget['outer_radius_ms']) for j in range(len(CLASSES))], 1)


def describe(rows, events, labels, distances):
    points = {video: canonical_points(events[video]) for video in {r['video_path'] for r in rows}}
    covered = {label: set() for label in CLASSES}
    for row in rows:
        video, center = row['video_path'], (row['start_ms'] + row['end_ms']) / 2
        for label in CLASSES:
            covered[label].update((video, p) for p in points[video][label] if abs(p-center) <= 2500)
    per_class = {}
    for j, label in enumerate(CLASSES):
        raw = sum(e['head'] == 'action' and e['label'] == label for video in points for e in events[video])
        unique = sum(len(p[label]) for p in points.values())
        per_class[label] = {'positive_windows': int(labels[:, j].sum()),
            'negative_windows': int((labels[:, j] == 0).sum()), 'raw_annotations': raw,
            'unique_event_timestamps': unique, 'exact_duplicate_annotations': raw-unique,
            'events_covered_by_centered_windows': len(covered[label]),
            'close_pairs_within_5s': sum(b-a <= 5000 for p in points.values()
                                       for a, b in zip(p[label], p[label][1:])),
            'near_negative_windows_2p5_to_8s': int(((distances[:, j] > 2500) & (distances[:, j] < 8000)).sum())}
    keys = [(r['video_path'], r['start_ms'], r['end_ms']) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate input windows')
    if not ((labels.sum(0) > 0) & (labels.sum(0) < len(labels))).all():
        raise ValueError('Every class needs both positive and negative windows')
    return {'windows': len(rows), 'unique_windows': len(set(keys)),
        'matches': len({r['match_id'] for r in rows}), 'video_halves': len(points),
        'multilabel_windows': int((labels.sum(1) > 1).sum()), 'background_windows': int((labels.sum(1) == 0).sum()),
        'classes': per_class}


def prepare():
    source_context, repeat_plan = previous.prepare()
    proof = runner.read_json(previous.WORK / 'verification.json')
    for field in ('all_8_checkpoint_and_epoch_selections_verified', 'all_8_event_reports_reproduced_exactly',
                  'seed_and_match_statistics_verified', 'frozen_recipes_verified', 'no_best_seed_selection'):
        if not proof[field]:
            raise ValueError('Complete and verify SAI-39C first')
    for path, sha in proof['artifact_sha256'].items():
        if runner.digest(previous.WORK / path) != sha:
            raise ValueError('Verified SAI-39C artifact changed')
    source, bplan, _, parent = source_context
    prepared, sound, train_events, _, h06, h07, _, _ = source
    budget = runner.read_json(BUDGET)
    for field in ('head_batch_size', 'max_epochs', 'patience', 'learning_rate', 'positive_radius_ms', 'outer_radius_ms'):
        if budget[field] != repeat_plan['budget'][field]:
            raise ValueError('Keep inherited training settings for the transfer control')
    if budget['seed'] != 42 or tuple(prepared[0]['classes']) != CLASSES:
        raise ValueError('Unexpected output order or seed')
    val_rows = {split: [r for half in h07['validation_rows'][split].values() for r in half]
                for split in SPLITS[1:]}
    base_rows = h06['samples']['base4096']
    task = base.previous.matched.toml('task.toml')
    annotation_path = prepared[0]['dataset'] / task['dataset']['validation_manifest']
    wanted = {r['video_path']: r['duration_ms'] for rr in val_rows.values() for r in rr}
    events = dict(train_events)
    for item in runner.read_json(annotation_path)['data']:
        video = item['inputs'][0]['path']
        if video in wanted:
            events[video] = normalise_events(item['events'], wanted[video])[0]
    if not set(wanted) <= set(events):
        raise ValueError('Missing validation annotations')
    rows_by_model = {name: previous.training_rows(repeat_plan['recipes'][name]['training_kind'], source)
                     for name in MODELS}
    rows_by_model['audio'] = base_rows
    labels, distances, weights, audit = {}, {}, {}, {}
    for name, rows in rows_by_model.items():
        labels[name], distances[name] = targets(rows, events)
        contextual = name != 'audio' and '_context_' in repeat_plan['recipes'][name]['training_kind']
        weights[name] = loss_weights(labels[name], distances[name], contextual, budget)
        audit[name] = describe(rows, events, labels[name], distances[name])
        if not torch.equal(labels[name][:, :1], prepared[2][0]):
            raise ValueError('Centered Goal labels changed')
        if name != 'audio' and not torch.equal(weights[name][:, :1], source_context[2][name]):
            raise ValueError('Inherited Goal loss weights changed')
    val_labels, truth = {}, {}
    for i, (split, rows) in enumerate(val_rows.items(), 1):
        val_labels[split], distance = targets(rows, events)
        if not torch.equal(val_labels[split][:, :1], prepared[2][i]):
            raise ValueError('Goal validation row order or labels changed')
        audit[split] = describe(rows, events, val_labels[split], distance)
        truth[split] = {label: {v: canonical_points(events[v])[label] for v in h07['validation_rows'][split]
                                if canonical_points(events[v])[label]}
                        for label in CLASSES}
    if val_rows['assessment'] != [r for video in parent['half_order'] for r in parent['grouped'][video]]:
        raise ValueError('Development rows are not aligned with inherited sources')
    if truth['assessment']['Goal'] != parent['truth']:
        raise ValueError('Goal truth differs from SAI-39')
    match_sets = [{r['match_id'] for r in rr} for rr in (base_rows, *val_rows.values())]
    if any(a & b for i, a in enumerate(match_sets) for b in match_sets[i+1:]):
        raise ValueError('Train/calibration/development overlap')
    # Pin every raw log-mel cache, including held-out development. No decoder fallback.
    fusion = combined.data.previous
    audio_sources = {p.relative_to(ROOT).as_posix(): runner.digest(p) for i in range(3)
                     for p in fusion.audio_cache_paths(prepared, i)}
    initials = {}
    for name in (*MODELS, 'audio'):
        with patch.object(torch.cuda, 'is_available', return_value=False):
            previous.seed_everything(budget['seed'])
            initials[name] = base.state_digest(make_head(name))
    paths = [Path(__file__), BUDGET, ROOT/'tests/test_multilabel.py', ROOT/'configs/task.toml',
             previous.WORK/'verification.json', previous.WORK/'analysis.json', previous.WORK/'plan.json',
             ROOT/'scripts/run_sai_goal_repeats.py', ROOT/'scripts/run_sai_goal_context_loss.py',
             ROOT/'scripts/run_sai_goal_fusion.py', annotation_path,
             prepared[0]['dataset']/task['dataset']['train_manifest'],
             ROOT/'src/video_event_highlights/data/protocol.py']
    plan = {'stage': 'SAI-40A', 'classes': list(CLASSES), 'models': list(MODELS), 'budget': budget,
        'environment': repeat_plan['environment'], 'source_repeat_identity': audio.baseline.extractors.identity(repeat_plan),
        'recipes': repeat_plan['recipes'], 'initial_state_sha256': initials, 'audit': audit,
        'train_rows_identity': {name: audio.baseline.extractors.identity(rows) for name, rows in rows_by_model.items()},
        'train_labels_identity': {name: audio.baseline.extractors.identity(y.tolist()) for name, y in labels.items()},
        'train_weights_identity': {name: audio.baseline.extractors.identity(w.tolist()) for name, w in weights.items()},
        'truth': truth, 'half_order': {split: list(h07['validation_rows'][split]) for split in SPLITS[1:]},
        'deltas': parent['deltas'],
        'audio_cache_sha256': audio_sources,
        'training': 'Four independent sigmoid outputs; fresh seed42 heads, inherited data routes/losses, same unweighted macro calibration BCE and early stopping. Fresh shared four-output audio CNN on cached base4096 log-mels.',
        'initialization': 'Goal output and shared layers match the binary fresh control; expanding output rows preserves CPU RNG. No trained binary weights used to initialize.',
        'labels': 'Center within +/-2500ms inclusive per class; exact same-video/class/timestamp annotations collapse to one scene event. Other close timestamps retained, raw manifests unchanged.',
        'postprocessing': 'Goal uses frozen SAI-39 mode-specific recipes/compatible Goal offset; other classes fixed smooth3/hard4s/center. LOMO class-wise thresholds and audio grid fit only on other five matches.',
        'goal_control': 'Report seed42 binary and seed43/44 reference separately. Also use old frozen Goal audio to distinguish changes in audio from joint video-head transfer. Shared epoch selection and new audio prevent a pure architecture-only claim.',
        'fallback': 'If four-class quality remains weak after bounded, justified improvements, final product may use Goal only. Do not decide from this first transfer run alone.',
        'new_feature_extraction': False, 'test_used': False, 'confirmation_panel_used': False,
        'provenance': {p.relative_to(ROOT).as_posix(): runner.digest(p) for p in paths}}
    context = {'previous': source_context, 'rows': rows_by_model, 'labels': labels, 'weights': weights,
               'validation_labels': val_labels, 'events': events}
    return context, plan


def load_video(context, plan, name, index, guard):
    source_context = context['previous']
    source, bplan, _, _ = source_context
    prepared, _, _, _, h06, h07, _, _ = source
    if index in (0, 1):
        # The existing loader validates Goal labels; replace them only afterwards.
        train, calibration = previous.load_training(source_context, {'recipes': plan['recipes']}, name, guard)
        data = train if index == 0 else calibration
        return data[0], data[1], context['labels'][name] if index == 0 else context['validation_labels']['calibration']
    with combined.frozen_features_only(), patch.object(torch.cuda, 'empty_cache'):
        data = combined.data.base_data(prepared, h06, name, 2, combined.ReadOnly(guard))
    return data[0], data[1], context['validation_labels']['assessment']


def load_audio(context, index, guard):
    prepared, sound = context['previous'][0][:2]
    spectra, usable = combined.data.previous.read_audio_cache(prepared, index, guard, sound['identity'])
    labels = context['labels']['audio'] if index == 0 else context['validation_labels'][SPLITS[index]]
    return spectra, usable, labels


def valid_scores(values, count):
    if values.shape != (count, len(CLASSES)) or not torch.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
        raise ValueError('Invalid aligned four-label probabilities')


def stage_scores(context, plan, name, model, guard, identity, folder):
    path = folder/'assessment-scores.pt'
    if not path.exists():
        if name == 'audio':
            spectra, usable, labels = load_audio(context, 2, guard)
            values = torch.zeros(len(labels), len(CLASSES))
            values[usable] = base.predict(model, (spectra[usable], torch.zeros(int(usable.sum()), 1, dtype=torch.bool), labels[usable]),
                                          plan['budget']['head_batch_size'], guard)[1]
            payload = {'identity': identity, 'scores': values, 'usable': usable}
        elif name == 'slowfast':
            source, bplan, _, _ = context['previous']
            h07 = source[5]
            chunks = []
            with combined.frozen_features_only(), patch.object(torch.cuda, 'empty_cache'):
                for i, rows in enumerate(h07['validation_rows']['assessment'].values()):
                    half_path = folder/f'assessment-half-{i:02}.pt'
                    if not half_path.exists():
                        x, mask = combined.full.cache.half_data(source[0], h07, 'slowfast_r50', 'assessment', i, rows,
                                                               combined.ReadOnly(guard), bplan['h07_identity'])
                        values = base.predict(model, (x, mask, torch.zeros(len(rows), len(CLASSES))),
                                              plan['budget']['head_batch_size'], guard)[1]
                        runner.atomic_bytes(half_path, runner.tensor_bytes({'identity': identity, 'scores': values}))
                        del x, mask
                    half = runner.load_tensor(half_path)
                    if half['identity'] != identity:
                        raise ValueError('Wrong half checkpoint identity')
                    valid_scores(half['scores'], len(rows)); chunks.append(half['scores'])
                    guard.check(boundary=True)
            payload = {'identity': identity, 'scores': torch.cat(chunks)}
        else:
            values = base.predict(model, load_video(context, plan, name, 2, guard), plan['budget']['head_batch_size'], guard)[1]
            payload = {'identity': identity, 'scores': values}
        runner.atomic_bytes(path, runner.tensor_bytes(payload))
    saved = runner.load_tensor(path)
    if saved['identity'] != identity:
        raise ValueError('Wrong assessment score identity')
    valid_scores(saved['scores'], plan['audit']['assessment']['windows'])
    return saved


def semantic_report(report, label):
    # Legacy one-class metric helpers use "Goal" as an internal key only.
    report['class'] = label
    for fold in report['folds'].values():
        for row in fold['diagnostics']['selected']:
            row['class'] = label
    return report


def evaluate_class(context, plan, name, j, scores, audio_scores, usable, guard):
    label = CLASSES[j]
    parent = context['previous'][3]
    single = {**parent, 'truth': plan['truth']['assessment'][label]}
    variants = runner.read_json(screening.previous.BUDGET)['variants']
    results, memo = {}, {}
    for mode in screening.MODES:
        post = plan['recipes'][name]['modes'][mode] if label == 'Goal' else {'variant': 'control', 'offset': False}
        key = (post['variant'], post['offset'])
        if key not in memo:
            offsets = runner.load_tensor(ROOT/parent['offsets']['resnet18']['path'])['offsets_ms'].double().numpy() if post['offset'] else np.zeros_like(scores)
            memo[key] = screening.compare(single, scores, audio_scores, usable[:, None], variants[post['variant']], offsets, guard)
        results[mode] = semantic_report(memo[key][mode], label)
    if label == 'Goal':
        old_audio = context['previous'][0][1]
        post = plan['recipes'][name]['modes']['video_plus_audio']
        offsets = runner.load_tensor(ROOT/parent['offsets']['resnet18']['path'])['offsets_ms'].double().numpy() if post['offset'] else np.zeros_like(scores)
        old = screening.compare(single, scores, old_audio['scores'].double().numpy(), old_audio['usable'].numpy()[:, None],
                                variants[post['variant']], offsets, guard)
        results['video_plus_frozen_goal_audio'] = semantic_report(old['video_plus_audio'], label)
    return results


def audio_report(context, plan, scores, usable, guard):
    parent = context['previous'][3]
    grouped = {v: parent['grouped'][v] for v in parent['half_order']}
    variant = runner.read_json(screening.previous.BUDGET)['variants']['control']
    matches = {rows[0]['match_id'] for rows in grouped.values()}
    result = {}
    for j, label in enumerate(CLASSES):
        guard.check(boundary=True)
        candidates = screening.candidates(grouped, scores[:, j:j+1], variant, available=usable[:, None])
        result[label] = semantic_report(screening.previous.evaluate_mode(
            {**parent, 'truth': plan['truth']['assessment'][label]}, {0.: candidates}, dict.fromkeys(matches, 0.)), label)
    return result


def run_stage(context, plan, name, guard, run_id):
    folder = WORK/name
    folder.mkdir(parents=True, exist_ok=True)
    identity = audio.baseline.extractors.identity([run_id, name])
    report_path = folder/'comparison.json'
    if report_path.exists():
        saved = runner.read_json(report_path)
        if (saved['identity'] != identity or saved['weights_sha256'] != runner.digest(folder/'best.pt')
                or saved['scores_sha256'] != runner.digest(folder/'assessment-scores.pt')):
            raise ValueError('Completed four-label stage changed')
        print(f'SAI-40A already complete: {name}', flush=True)
        return
    if not (folder/'best.pt').exists():
        print(f'SAI-40A {name}: reading completed caches (no feature extraction)', flush=True)
        if name == 'audio':
            data = []
            for index in (0, 1):
                x, usable, y = load_audio(context, index, guard)
                data.append((x[usable], torch.zeros(int(usable.sum()), 1, dtype=torch.bool), y[usable]))
            train, calibration = data
            weights = torch.ones_like(train[2])
        else:
            train, calibration = previous.load_training(context['previous'], {'recipes': plan['recipes']}, name, guard)
            train = (train[0], train[1], context['labels'][name])
            calibration = (calibration[0], calibration[1], context['validation_labels']['calibration'])
            weights = context['weights'][name]
        previous.seed_everything(plan['budget']['seed'])
        model = make_head(name)
        if base.state_digest(model) != plan['initial_state_sha256'][name]:
            raise ValueError('Four-label initialization changed')
        model = model.cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=plan['budget']['learning_rate'])
        print(f'SAI-40A {name}: training four-output head, max100/patience15', flush=True)
        epoch = base.fit(model, optimizer, train, calibration, weights, guard, folder, identity, plan['budget'])
        runner.atomic_bytes(folder/'best.pt', runner.tensor_bytes({'identity': identity, 'epoch': epoch, 'model': model.state_dict()}))
        del train, calibration, weights, model, optimizer
        if name == 'audio':
            del data, x, usable, y
        gc.collect()
    checkpoint = runner.load_tensor(folder/'best.pt')
    if checkpoint['identity'] != identity:
        raise ValueError('Wrong four-label weights identity')
    model = make_head(name).cuda().eval()
    model.load_state_dict(checkpoint['model'], strict=True)
    payload = stage_scores(context, plan, name, model, guard, identity, folder)
    del model
    guard.check(boundary=True)
    values = payload['scores'].double().numpy()
    if name == 'audio':
        results = audio_report(context, plan, values, payload['usable'].numpy(), guard)
    else:
        sound = runner.load_tensor(WORK/'audio/assessment-scores.pt')
        audio_id = audio.baseline.extractors.identity([run_id, 'audio'])
        if sound['identity'] != audio_id:
            raise ValueError('Wrong shared multi-label audio predictions')
        results = {label: evaluate_class(context, plan, name, j, values[:, j:j+1],
                   sound['scores'][:, j:j+1].double().numpy(), sound['usable'].numpy(), guard) for j, label in enumerate(CLASSES)}
    runner.atomic_json(report_path, {'identity': identity, 'model': name, 'seed': plan['budget']['seed'],
        'classes': list(CLASSES), 'best_epoch': checkpoint['epoch'], 'results': results,
        'weights_sha256': runner.digest(folder/'best.pt'), 'scores_sha256': runner.digest(folder/'assessment-scores.pt')})
    print(f'SAI-40A stage complete: {name}', flush=True)


def summary(context, plan, identity):
    reports = {name: runner.read_json(WORK/name/'comparison.json') for name in ('audio', *MODELS)}
    references = runner.read_json(previous.WORK/'summary.json')['models']
    models = {}
    for name in MODELS:
        result = reports[name]['results']
        models[name] = {'classes': result,
            'macro_f1': {mode: float(np.mean([result[c][mode]['summary'][screening.PRIMARY]['f1'] for c in CLASSES]))
                         for mode in screening.MODES},
            'macro_local_tight_ap': {mode: float(np.mean([result[c][mode]['local_tight_ap'] for c in CLASSES]))
                                    for mode in screening.MODES},
            'goal_binary_reference': references[name]}
    runner.atomic_json(WORK/'summary.json', {'identity': identity, 'stage': 'SAI-40A', 'models': models,
        'audio_only': reports['audio']['results'], 'all_five_trainings_complete': True,
        'stages': {n: {'report_sha256': runner.digest(WORK/n/'comparison.json')} for n in reports},
        'decision': 'Initial transfer only. Audit errors/balance/class interactions and Goal regression before a bounded next experiment or Goal-only decision.',
        'test_used': False, 'confirmation_panel_used': False})


def check_inputs(context, plan):
    """Bounded CPU preparation check: real train/calibration and sample logits."""
    checks = {}
    guard = combined.ReadOnly()
    for name in (*MODELS, 'audio'):
        if name == 'audio':
            train_x, usable, train_y = load_audio(context, 0, guard)
            cal_x, cal_usable, cal_y = load_audio(context, 1, guard)
            train = (train_x[usable], torch.zeros(int(usable.sum()), 1, dtype=torch.bool), train_y[usable])
            cal = (cal_x[cal_usable], torch.zeros(int(cal_usable.sum()), 1, dtype=torch.bool), cal_y[cal_usable])
            coverage = {'train': int(usable.sum()), 'calibration': int(cal_usable.sum())}
        else:
            train, cal = previous.load_training(context['previous'], {'recipes': plan['recipes']}, name, guard)
            train = (train[0], train[1], context['labels'][name])
            cal = (cal[0], cal[1], context['validation_labels']['calibration'])
            coverage = None
        if train[0].shape[0] != len(train[2]) or cal[0].shape[0] != len(cal[2]):
            raise ValueError('Feature/target row mismatch')
        if not ((train[2].sum(0) > 0) & (cal[2].sum(0) > 0)).all():
            raise ValueError('No positive support after audio availability filtering')
        with patch.object(torch.cuda, 'is_available', return_value=False):
            previous.seed_everything(plan['budget']['seed']); model = make_head(name).eval()
            if base.state_digest(model) != plan['initial_state_sha256'][name]:
                raise ValueError('CPU initial state changed')
            previous.seed_everything(plan['budget']['seed'])
            binary = (audio.GoalAudio() if name == 'audio' else base.make_head(name)).eval()
        with torch.inference_mode():
            logits = model(cal[0][:4], cal[1][:4])
            control = binary(cal[0][:4], cal[1][:4])
        if logits.shape != (4, 4) or not torch.isfinite(logits).all():
            raise ValueError('Invalid four-class CPU sample')
        error = float((logits[:, :1]-control).abs().max())
        if error > 1e-5:
            raise ValueError('Initial Goal logits differ from paired binary head')
        checks[name] = {'train_shape': list(train[0].shape), 'calibration_shape': list(cal[0].shape),
            'positive_train_windows': train[2].sum(0).tolist(), 'initial_goal_max_abs_error': error,
            'audio_usable': coverage, 'initial_state_sha256': base.state_digest(model)}
        del train, cal, model, binary
        if name == 'audio':
            del train_x, cal_x, train_y, cal_y
        gc.collect()
        print(f'SAI-40A CPU input check complete: {name}', flush=True)
    if torch.cuda.is_initialized():
        raise ValueError('CPU preparation unexpectedly initialized CUDA')
    runner.atomic_json(WORK/'preparation-verification.json', {'identity': audio.baseline.extractors.identity(plan),
        'checks': checks, 'gpu_used': False, 'optimizer_steps': 0,
        'protocol_sha256': runner.digest(WORK/'plan.json')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--check', action='store_true')
    action.add_argument('--resume', action='store_true')
    parser.add_argument('--session-minutes', type=float)
    args = parser.parse_args()
    if not (args.prepare or args.check) and (args.session_minutes is None or not math.isfinite(args.session_minutes) or args.session_minutes <= 0):
        parser.error('Specify positive --session-minutes')
    runner.torch = torch
    torch.set_num_threads(1)
    context, plan = prepare()
    WORK.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        # Sources are completed/immutable; acquire their existing run locks too.
        for work, resume in ((previous.WORK, False), (combined.WORK, False),
                             (combined.data.WORK, False), (combined.full.WORK, False), (WORK, args.resume)):
            stack.enter_context(runner.locked_session(work, resume))
        runner.frozen_json(WORK/'plan.json', plan)
        if args.check:
            with combined.frozen_features_only(), patch.object(torch.cuda, 'empty_cache'):
                check_inputs(context, plan)
            print(f'SAI-40A CPU preparation complete: {WORK/"preparation-verification.json"}', flush=True)
            return
        if args.prepare:
            print(f'SAI-40A prepared without training: {WORK/"plan.json"}', flush=True)
            return
        if not torch.cuda.is_available() or torch.cuda.get_device_name() != plan['environment']['gpu']:
            raise ValueError('Approved local GPU required')
        guard = combined.ArtifactBudget(plan['budget'], args.session_minutes, work=WORK, budget_file=BUDGET)
        try:
            identity = audio.baseline.extractors.identity(plan)
            for name in ('audio', *MODELS):
                guard.check(boundary=True)
                run_stage(context, plan, name, guard, identity)
            summary(context, plan, identity)
            print(f'SAI-40A complete: {WORK/"summary.json"}', flush=True)
        except runner.StopRun as error:
            print(str(error), flush=True)
        finally:
            gc.collect(); torch.cuda.empty_cache(); guard.close()


if __name__ == '__main__':
    main()
