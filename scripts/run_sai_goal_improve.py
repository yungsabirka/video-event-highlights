"""Goal improvement (Dec 2026): pick systems on dev v2, freeze them, then score them once on the test panel.

dev v2 = the 6 old development matches + the 6 SAI-41B confirmation matches (12 matches, 42 goals).
Every choice (normalisation, ensemble members, audio weight, thresholds) is made on dev v2 only.
Systems are compared by leave-one-match-out (LOMO) F1 over the 12 matches; the final audio weight and
thresholds are then fit once on all 12 and frozen in runs/sai-goal-improve/selection.json.

  python scripts/run_sai_goal_improve.py --select               CPU, about 10-20 min, no test labels
  python scripts/run_sai_goal_improve.py --evaluate              CPU, opens the test labels once

Extra heads (SAI-38 expanded8192, twice the training windows) join automatically once the confirmation
matches are re-scored (run_sai_goal_panel_banks.py --panel confirmation); that run must also reproduce the
SAI-41B/41C scores of the frozen heads. --select can be repeated until --evaluate has run once; after that
the selection is locked. --evaluate needs every head scored on the test panel
(scripts/run_sai_goal_panel_banks.py --panel test).
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

import resume_sai_goal_confirmation as resume
import run_sai_goal_confirmation as conf
import run_sai_goal_panel_banks as banks
from video_event_highlights.data.protocol import normalise_events

probe, frozen, runner, ROOT = conf.probe, conf.frozen, conf.runner, conf.ROOT
audio, screening = frozen.transfer.audio, frozen.screening
WORK = ROOT/'runs/sai-goal-improve'
SELECTION, OPENED = WORK/'selection.json', WORK/'test-labels-opened.json'
CONF = ROOT/'runs/sai-goal-confirmation'
SEEDS_WORK = ROOT/'runs/sai-goal-confirmation-seeds'
RESCORE_TOLERANCE = 1e-4  # max |score difference| allowed when re-scoring frozen heads on the confirmation matches
MODELS, SEEDS = banks.MODELS, (42, 43, 44)
PRIMARY = screening.PRIMARY  # max_1_fp_per_match
ENSEMBLE_VARIANT = {'method': 'hard', 'peak_radius': 0, 'radius_ms': 4000, 'smooth_radius': 2}  # smooth5, as SAI-41
# Normalisation: per-half or per-match shift (and optional scale) of logit scores so that the chosen
# quantiles match those of the fit matches. 'none' keeps the raw scores.
QUANTILES = {'t99': (95, 99, 99.5), 't95': (90, 95, 99)}
NORMALISATIONS = (('none', 'half'), ('t99', 'match'), ('t95', 'half'))
MIN_SEGMENT = 50


def cid(model, seed): return f'{model}-seed{seed}'


def systems(extra):
    """Predeclared systems: name -> list of head ids. extra: extra head ids (one per model)."""
    out = {}
    for m in MODELS:
        for s in SEEDS: out[f'{m}-s{s}'] = [cid(m, s)]
    for m in MODELS: out[f'{m}-avg3'] = [cid(m, s) for s in SEEDS]
    out['x3d+slowfast-s42'] = [cid('x3d', 42), cid('slowfast', 42)]
    for name, ms in (('x3d+slowfast-avg', ('x3d', 'slowfast')), ('slowfast+pool-avg', ('slowfast', 'resnet-pooling')),
                     ('x3d+slowfast+pool-avg', ('x3d', 'slowfast', 'resnet-pooling')), ('all4-avg', MODELS)):
        out[name] = [cid(m, s) for m in ms for s in SEEDS]
    for h in sorted(extra): out[h] = [h]
    return out


def eligible(heads):
    """Primary candidates may not pick one seed of the standard recipe by its score: every standard-recipe
    model in the system uses all three seeds. Extra-recipe heads exist with one seed only and are eligible."""
    by = {}
    for h in heads:
        if '-seed' in h: by.setdefault(h.rsplit('-seed', 1)[0], []).append(h)
    return all(len(v) == 3 for v in by.values())


# ---------------------------------------------------------------- data

def load(path):
    value = runner.load_tensor(path)
    return value['scores'] if isinstance(value, dict) else value


def checked(ref):
    path = ROOT/ref['path']
    if runner.digest(path) != ref['sha256']: raise ValueError(f'File changed: {path}')
    return load(path).double().numpy()


def old_dev(freeze, seeds_plan):
    parent = runner.read_json(ROOT/'runs/sai-goal-combinations/plan.json')
    grouped = {v: parent['grouped'][v] for v in parent['half_order']}
    count = sum(map(len, grouped.values()))
    snd = runner.load_tensor(ROOT/parent['audio_scores'])
    off = runner.load_tensor(ROOT/parent['offsets']['resnet18']['path'])['offsets_ms'].double().numpy()
    scores = {}
    for m in MODELS:
        scores[cid(m, 42)] = checked(freeze['candidates'][f'{m}-binary']['development_scores'])
        for s in (43, 44): scores[cid(m, s)] = checked(seeds_plan['candidates'][cid(m, s)]['development_scores'])
    for k, v in scores.items():
        if v.shape != (count, 1): raise ValueError(f'Bad development scores {k}')
    return {'grouped': grouped, 'truth': {v: parent['truth'].get(v, []) for v in grouped}, 'sound': snd['scores'].double().numpy(),
            'usable': snd['usable'].numpy()[:, None], 'offsets': off, 'scores': scores}


def confirmation():
    plan = runner.read_json(CONF/'plan.json')
    grouped = {v['video_path']: frozen.metadata_rows(v) for v in plan['videos']}
    sound, usable, offsets, scores = [], [], [], {}
    for half, rows in enumerate(grouped.values()):
        for start in range(0, len(rows), plan['budget']['audio_chunk_windows']):
            p = runner.load_tensor(CONF/'cache/audio'/f'half-{half:02d}'/f'{start:06d}.pt')
            sound.append(p['scores']); usable.append(p['usable'])
        offsets.append(runner.load_tensor(CONF/'cache/offsets'/f'half-{half:02d}.pt')['offsets_ms'])
    for m in MODELS:
        for s in SEEDS:
            folder = CONF/'cache/scores'/f'{m}-binary' if s == 42 else SEEDS_WORK/'scores'/cid(m, s)
            scores[cid(m, s)] = torch.cat([load(folder/f'half-{h:02d}.pt') for h in range(len(grouped))]).double().numpy()
    truth = {v: [] for v in grouped}
    for item in runner.read_json(ROOT/plan['labels_path'])['data']:  # confirmation labels: dev v2 now (Sabir, 2 Dec 2026)
        video = item['inputs'][0]['path']
        if video in grouped:
            events, _ = normalise_events(item['events'], grouped[video][0]['duration_ms'])
            truth[video] = sorted({e['position_ms'] for e in events if e['head'] == 'action' and e['label'] == 'Goal'})
    if sum(map(len, truth.values())) != 26: raise ValueError('Expected the 26 confirmation goals')
    count = sum(map(len, grouped.values()))
    out = {'grouped': grouped, 'truth': truth, 'sound': torch.cat(sound).double().numpy(),
           'usable': torch.cat(usable).numpy()[:, None], 'offsets': torch.cat(offsets).double().numpy(), 'scores': scores}
    for k in ('sound', 'usable', 'offsets'):
        if out[k].shape != (count, 1): raise ValueError(f'Bad confirmation {k}')
    return out


def merge(a, b):
    if set(a['grouped']) & set(b['grouped']): raise ValueError('Panels overlap')
    heads = sorted(set(a['scores']) & set(b['scores']))
    return {'grouped': {**a['grouped'], **b['grouped']}, 'truth': {**a['truth'], **b['truth']},
            **{k: np.concatenate([a[k], b[k]]) for k in ('sound', 'usable', 'offsets')},
            'scores': {h: np.concatenate([a['scores'][h], b['scores'][h]]) for h in heads}}


def rescore_identity():
    work = banks.PANELS['confirmation']['work']
    if not (work/'plan.json').exists(): return None, None, None
    plan = runner.read_json(work/'plan.json')
    return work, plan, frozen.identity({k: plan[k] for k in ('panel', 'videos', 'budget', 'candidate_freeze_sha256')})


def extra_heads(old, conf_data):
    """Adds SAI-38 expanded8192 heads to dev v2 when the confirmation re-scoring is complete and reproduces
    the frozen SAI-41B/41C scores. Returns (head ids, report)."""
    extra = banks.extra_heads(); work, plan, run_id = rescore_identity()
    if plan is None: return [], {'included': False, 'reason': 'confirmation not re-scored yet'}
    if [v['video_path'] for v in plan['videos']] != list(conf_data['grouped']): raise ValueError('Re-scored confirmation order changed')
    families = {frozen.transfer.base.context32.family_for(c['model']) for c in extra.values()}
    standard = [cid(m, s) for m in MODELS for s in SEEDS if frozen.transfer.base.context32.family_for(m) in families]
    models = {**{h: h.rsplit('-seed', 1)[0] for h in standard}, **{h: c['model'] for h, c in extra.items()}}
    try: again = panel_data(work, plan, run_id, standard+sorted(extra), models)
    except ValueError as error: return [], {'included': False, 'reason': str(error)}
    if again['gaps']: raise ValueError(f'Unexpected decode gaps on the confirmation matches: {again["gaps"]}')
    diffs = {h: float(np.abs(again['scores'][h]-conf_data['scores'][h]).max()) for h in standard}
    diffs['audio'] = float(np.abs(again['sound']-conf_data['sound']).max())
    if max(diffs.values()) > RESCORE_TOLERANCE or not np.array_equal(again['usable'], conf_data['usable']):
        raise ValueError(f'Re-scored confirmation does not reproduce SAI-41B/41C: {diffs}')
    for h, c in extra.items():
        dev = checked(c['development_scores'])
        if dev.shape != old['scores'][cid('x3d', 42)].shape: raise ValueError(f'Bad development scores {h}')
        old['scores'][h] = dev; conf_data['scores'][h] = again['scores'][h]
    return sorted(extra), {'included': True, 'reproduction_max_abs_difference': diffs}


# ---------------------------------------------------------------- scoring

def logit(p):
    p = np.clip(p, 1e-6, 1-1e-6); return np.log(p/(1-p))


def segments(grouped, level):
    lengths = [len(r) for r in grouped.values()]; starts = np.cumsum([0]+lengths)
    halves = [np.arange(starts[i], starts[i+1]) for i in range(len(lengths))]
    if level == 'half': return halves
    out = {}
    for rows, idx in zip(grouped.values(), halves): out.setdefault(rows[0]['match_id'], []).append(idx)
    return [np.concatenate(v) for v in out.values()]


def stats(values, kind):
    lo, mid, _ = np.percentile(values, QUANTILES[kind]); return float(mid), float(max(mid-lo, 1e-6))


def normalise(p, grouped, kind, level, reference):
    """reference: (mid, spread) of the fit windows. Shift-only: segment's mid quantile moves to the reference one."""
    if kind == 'none': return p
    z = logit(p[:, 0]); out = z.copy()
    for seg in segments(grouped, level):
        if len(seg) < MIN_SEGMENT: continue
        mid, _ = stats(z[seg], kind); out[seg] = z[seg]-mid+reference[0]
    return (1/(1+np.exp(-out)))[:, None]


def combined(data, heads, kind, level, fit_rows):
    """Average of normalised member scores. fit_rows: boolean mask of windows that define the reference."""
    refs = {h: (None if kind == 'none' else stats(logit(data['scores'][h][fit_rows, 0]), kind)) for h in heads}
    values = np.mean([normalise(data['scores'][h], data['grouped'], kind, level, refs[h]) for h in heads], 0)
    return values, refs


def settings(heads, model_of, mode, freeze):
    models = {model_of[h] for h in heads}
    if len(models) > 1: return ENSEMBLE_VARIANT, None
    point = freeze['candidates'][f'{models.pop()}-binary']['modes'][mode]
    return point['variant'], point['offset_regressor']


def subset(data, keep_video):
    grouped = {v: r for v, r in data['grouped'].items() if keep_video(v)}
    return grouped, {v: data['truth'][v] for v in grouped}


def fit_and_count(data, values, variant, use_offset, fusion, fit_videos):
    """Fit audio weight + thresholds on fit_videos (same rule as SAI-41). Returns chosen point and all predictions."""
    shifts = data['offsets'] if use_offset else np.zeros_like(values)
    grouped_fit = {v: data['grouped'][v] for v in data['grouped'] if v in fit_videos}
    truth_fit = {v: data['truth'][v] for v in grouped_fit}
    matches = len({r[0]['match_id'] for r in grouped_fit.values()})
    choices = []
    for weight in audio.AUDIO_WEIGHTS if fusion else (0.,):
        mixed = np.where(data['usable'], (1-weight)*values+weight*data['sound'], values)
        predictions = screening.candidates(data['grouped'], mixed, variant, shifts)
        fit_preds = [p for p in predictions if p['video'] in fit_videos]
        thresholds = audio.fit(fit_preds, truth_fit, matches)
        counts = audio.evaluate(fit_preds, truth_fit, thresholds[PRIMARY])
        choices.append(((counts['tp'], -counts['fp'], -weight), weight, thresholds, counts, predictions))
    _, weight, thresholds, counts, predictions = max(choices, key=lambda x: x[0])
    return {'audio_weight': weight, 'thresholds': thresholds, 'in_sample': counts}, predictions


def f1(c): return 2*c['tp']/(2*c['tp']+c['fp']+c['fn']) if c['tp'] or c['fp'] or c['fn'] else 0.


def lomo(data, heads, model_of, mode, kind, level, freeze):
    variant, offset = settings(heads, model_of, mode, freeze)
    match_of = {v: r[0]['match_id'] for v, r in data['grouped'].items()}
    window_match = np.concatenate([[match_of[v]]*len(r) for v, r in data['grouped'].items()])
    total = {'tp': 0, 'fp': 0, 'fn': 0}; weights = []
    for held in sorted(set(match_of.values())):
        values, _ = combined(data, heads, kind, level, window_match != held)
        point, predictions = fit_and_count(data, values, variant, offset is not None, mode == 'video_plus_audio',
                                           {v for v in match_of if match_of[v] != held})
        held_videos = {v for v in match_of if match_of[v] == held}
        c = audio.evaluate([p for p in predictions if p['video'] in held_videos],
                           {v: data['truth'][v] for v in held_videos}, point['thresholds'][PRIMARY])
        for k in total: total[k] += c[k]
        weights.append(point['audio_weight'])
    return {**total, 'f1': round(f1(total), 4), 'audio_weights': weights}


def freeze_system(data, heads, model_of, mode, kind, level, freeze):
    variant, offset = settings(heads, model_of, mode, freeze)
    values, refs = combined(data, heads, kind, level, np.ones(len(data['sound']), bool))
    point, _ = fit_and_count(data, values, variant, offset is not None, mode == 'video_plus_audio', set(data['grouped']))
    return {'normalisation': {'kind': kind, 'level': level, 'reference': refs}, 'variant': variant,
            'offset_regressor': offset, **point}


def apply_point(data, heads, point):
    """Score a panel with a frozen point. Reference quantiles come from dev v2 (frozen), segment ones from the panel."""
    n = point['normalisation']
    values = np.mean([normalise(data['scores'][h], data['grouped'], n['kind'], n['level'], n['reference'][h]) for h in heads], 0)
    mixed = np.where(data['usable'], (1-point['audio_weight'])*values+point['audio_weight']*data['sound'], values)
    shifts = data['offsets'] if point['offset_regressor'] else np.zeros_like(values)
    return screening.candidates(data['grouped'], mixed, point['variant'], shifts)


# ---------------------------------------------------------------- checks

def reproduce(freeze, seeds_plan, conf_data):
    """The local confirmation loader must give exactly the SAI-41B/41C numbers (frozen thresholds, not refit)."""
    summary = runner.read_json(SEEDS_WORK/'summary.json'); out = {}
    for m in MODELS:
        for s in SEEDS:
            c = freeze['candidates'][f'{m}-binary'] if s == 42 else seeds_plan['candidates'][cid(m, s)]
            for mode, point in c['modes'].items():
                p = {'normalisation': {'kind': 'none', 'level': 'half', 'reference': {cid(m, s): None}}, **point}
                got = audio.evaluate(apply_point(conf_data, [cid(m, s)], p), conf_data['truth'], point['thresholds'][PRIMARY])
                want = summary['models'][m][mode]['per_seed'][str(s)]
                if any(got[k] != want[k] for k in ('tp', 'fp', 'fn')): raise ValueError(f'Confirmation not reproduced: {m} s{s} {mode} {got} vs {want}')
                out[f'{cid(m, s)}/{mode}'] = {k: got[k] for k in ('tp', 'fp', 'fn')}
    return out


def provenance():
    files = [Path(__file__), Path(conf.__file__), Path(banks.__file__), Path(screening.__file__), Path(audio.__file__),
             ROOT/'runs/sai-goal-confirmation-freeze/plan.json', SEEDS_WORK/'plan.json', SEEDS_WORK/'summary.json', CONF/'summary.json']
    files += [ROOT/c['weights']['path'] for c in banks.extra_heads().values()]+[ROOT/'runs/sai-goal-data/summary.json']
    work, plan, _ = rescore_identity()
    if plan is not None: files.append(work/'plan.json')
    return {Path(p).resolve().relative_to(Path(ROOT).resolve()).as_posix(): runner.digest(p) for p in files}


# ---------------------------------------------------------------- stages

def select():
    if OPENED.exists(): raise ValueError('Test labels were already opened; the selection is locked')
    started = time.time(); inputs = provenance()
    freeze = probe.verify_freeze(); seeds_plan = runner.read_json(SEEDS_WORK/'plan.json')
    conf_data = confirmation()
    reproduced = reproduce(freeze, seeds_plan, conf_data)
    print(f'Confirmation loader reproduces all {len(reproduced)} SAI-41B/41C binary results', flush=True)
    old = old_dev(freeze, seeds_plan)
    extra, extra_report = extra_heads(old, conf_data)
    print(f'Extra heads (expanded8192): {extra if extra else extra_report["reason"]}', flush=True)
    data = merge(old, conf_data)
    model_of = {cid(m, s): m for m in MODELS for s in SEEDS}; model_of.update({h: c['model'] for h, c in banks.extra_heads().items()})
    matches = sorted({r[0]['match_id'] for r in data['grouped'].values()})
    goals = sum(map(len, data['truth'].values()))
    if len(matches) != 12 or goals != 42: raise ValueError('dev v2 must be 12 matches / 42 goals')
    print(f'dev v2: {len(matches)} matches, {len(data["grouped"])} halves, {len(data["sound"])} windows, {goals} goals', flush=True)
    result = {}
    for name, heads in systems(extra).items():
        entry = {'heads': heads, 'primary_eligible': eligible(heads), 'lomo': {}, 'chosen': {}, 'frozen': {}}
        for mode in ('video_only', 'video_plus_audio'):
            entry['lomo'][mode] = {f'{k}/{lv}': lomo(data, heads, model_of, mode, k, lv, freeze) for k, lv in NORMALISATIONS}
            # Normalisation picked by LOMO F1; ties keep 'none' (listed first).
            best = max(entry['lomo'][mode].items(), key=lambda kv: kv[1]['f1'])[0]
            entry['chosen'][mode] = best
            kind, level = best.split('/')
            entry['frozen'][mode] = freeze_system(data, heads, model_of, mode, kind, level, freeze)
            r = entry['lomo'][mode][best]
            print(f'{name:28s} {mode:17s} {best:11s} LOMO F1 {r["f1"]:.3f} ({r["tp"]}/{r["fp"]}/{r["fn"]})  '
                  f'[none {entry["lomo"][mode]["none/half"]["f1"]:.3f}]', flush=True)
        result[name] = entry
    primary = {}
    for mode in ('video_only', 'video_plus_audio'):
        pool = [(n, e) for n, e in result.items() if e['primary_eligible']]
        key = lambda ne: (ne[1]['lomo'][mode][ne[1]['chosen'][mode]]['f1'], -len(ne[1]['heads']))
        primary[mode] = max(pool, key=key)[0]
    selection = {'stage': 'sai-goal-improve-selection', 'dev_v2': {'matches': matches, 'halves': len(data['grouped']),
                 'windows': int(len(data['sound'])), 'goals': goals}, 'reproduced_confirmation': reproduced,
                 'normalisations': [f'{k}/{lv}' for k, lv in NORMALISATIONS], 'quantiles': QUANTILES,
                 'primary_rule': 'Among eligible systems (no single seed of the standard recipe picked by score), highest LOMO F1 at max_1_fp_per_match; ties: fewer heads',
                 'extra_heads': extra_report,
                 'primary': primary, 'systems': result, 'test_labels_opened': False, 'provenance': inputs,
                 'minutes': round((time.time()-started)/60, 1)}
    runner.atomic_json(SELECTION, selection)
    print(f'Primary systems (predeclared): {primary}')
    print(f'Selection frozen, no test labels opened: {SELECTION}')


def panel_data(work, plan, run_id, heads, models):
    """Test-panel scores. Windows in a decode gap (run_sai_goal_panel_banks.py) get video score 0 and offset 0."""
    grouped = {v['video_path']: frozen.metadata_rows(v) for v in plan['videos']}
    family = {h: frozen.transfer.base.context32.family_for(models[h]) for h in heads}
    sound, usable, offsets, scores, gaps = [], [], [], {h: [] for h in heads}, {}
    for half, rows in enumerate(grouped.values()):
        for start in range(0, len(rows), plan['budget']['audio_chunk_windows']):
            p = conf.existing(work/'cache/audio'/f'half-{half:02d}'/f'{start:06d}.pt', frozen.identity([run_id, 'audio', half, start]))
            if p is None: raise ValueError('Test panel audio incomplete')
            sound.append(p['scores']); usable.append(p['usable'])
        p = conf.existing(work/'cache/offsets'/f'half-{half:02d}.pt', frozen.identity([run_id, 'offset', half]))
        if p is None: raise ValueError('Test panel offsets incomplete')
        windows = {}
        for f in set(family.values()) | {'resnet18'}:
            g = banks.read_gaps(work, f, half)
            if g is None or g['identity'] != run_id or g['video'] != rows[0]['video_path']: raise ValueError(f'Gap record missing: {f} half {half}')
            windows[f] = torch.tensor(g['windows'], dtype=torch.long)
            if g['windows']: gaps.setdefault(f, {})[half] = len(g['windows'])
        off = p['offsets_ms'].clone(); off[windows['resnet18']] = 0; offsets.append(off)
        for h in heads:
            p = conf.existing(work/'cache/scores'/h/f'half-{half:02d}.pt', frozen.identity([run_id, h, half]))
            if p is None: raise ValueError(f'Test panel scores incomplete: {h} half {half}')
            conf.valid_scores(p['scores'], len(rows)); x = p['scores'].clone(); x[windows[family[h]]] = 0; scores[h].append(x)
    return {'grouped': grouped, 'sound': torch.cat(sound).double().numpy(), 'usable': torch.cat(usable).numpy()[:, None],
            'offsets': torch.cat(offsets).double().numpy(), 'scores': {h: torch.cat(v).double().numpy() for h, v in scores.items()}, 'gaps': gaps}


def report(predictions, truth, point, by_video):
    out = {}
    for policy, threshold in point['thresholds'].items():
        c = audio.evaluate(predictions, truth, threshold)
        out[policy] = {'threshold': threshold, **{k: c[k] for k in ('tp', 'fp', 'fn')}, 'f1': round(f1(c), 4),
                       'fp_per_match': round(c['fp']/len(set(by_video.values())), 3)}
    per = {}
    for match in sorted(set(by_video.values())):
        vids = {v for v, m in by_video.items() if m == match}
        c = audio.evaluate([p for p in predictions if p['video'] in vids], {v: truth[v] for v in vids}, point['thresholds'][PRIMARY])
        per[match] = {k: c[k] for k in ('tp', 'fp', 'fn')}
    out['per_match_primary'] = per
    return out


def bootstrap(per_a, per_b, draws=10000, seed=0):
    """Paired match-level bootstrap of the F1 difference a-b (primary policy)."""
    rng = np.random.default_rng(seed); keys = sorted(per_a)
    A = np.array([[per_a[k][x] for x in ('tp', 'fp', 'fn')] for k in keys], float)
    B = np.array([[per_b[k][x] for x in ('tp', 'fp', 'fn')] for k in keys], float)
    def F(M): s = M.sum(1); return 2*s[..., 0]/np.maximum(2*s[..., 0]+s[..., 1]+s[..., 2], 1)
    idx = rng.integers(0, len(keys), (draws, len(keys)))
    d = F(A[idx])-F(B[idx])
    return {'mean_difference': round(float(d.mean()), 4), 'ci95': [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
            'share_better': round(float((d > 0).mean()), 4)}


def evaluate():
    selection = runner.read_json(SELECTION)
    data_inputs = lambda d: {k: v for k, v in d.items() if not k.startswith('scripts/')}  # code SHAs are recorded, data must match
    if data_inputs(selection['provenance']) != data_inputs(provenance()): raise ValueError('Inputs changed since --select; run --select again first')
    freeze = probe.verify_freeze(); seeds_plan = runner.read_json(SEEDS_WORK/'plan.json')
    work = banks.PANELS['test']['work']; plan = runner.read_json(work/'plan.json')
    run_id = frozen.identity({k: plan[k] for k in ('panel', 'videos', 'budget', 'candidate_freeze_sha256')})
    heads = sorted({h for s in selection['systems'].values() for h in s['heads']} | {cid(m, s) for m in MODELS for s in SEEDS})
    models = {cid(m, s): m for m in MODELS for s in SEEDS}
    models.update({h: c['model'] for h, c in banks.extra_heads().items()})
    data = panel_data(work, plan, run_id, heads, models)  # every frozen score present before any label is read
    if OPENED.exists():
        if runner.read_json(OPENED)['selection_sha256'] != runner.digest(SELECTION): raise ValueError('Selection changed after test labels were opened')
    else:
        runner.atomic_json(OPENED, {'selection_sha256': runner.digest(SELECTION), 'opened_at': time.strftime('%Y-%m-%d %H:%M:%S')})
    # First and only test-label read.
    grouped = data['grouped']; truth = {v: [] for v in grouped}; found = set()
    labels = ROOT/freeze['dataset_root']/'test.json'
    for item in runner.read_json(labels)['data']:
        video = item['inputs'][0]['path']
        if video in grouped:
            found.add(video); events, _ = normalise_events(item['events'], grouped[video][0]['duration_ms'])
            truth[video] = sorted({e['position_ms'] for e in events if e['head'] == 'action' and e['label'] == 'Goal'})
    if found != set(grouped): raise ValueError('Missing test halves in labels')
    data['truth'] = truth; by_video = {v: r[0]['match_id'] for v, r in grouped.items()}
    results = {'baseline_frozen_sai41': {}, 'systems': {}}
    for m in MODELS:
        for s in SEEDS:
            c = freeze['candidates'][f'{m}-binary'] if s == 42 else seeds_plan['candidates'][cid(m, s)]
            results['baseline_frozen_sai41'][cid(m, s)] = {mode: report(apply_point(data, [cid(m, s)],
                {'normalisation': {'kind': 'none', 'level': 'half', 'reference': {cid(m, s): None}}, **p}), truth, p, by_video)
                for mode, p in c['modes'].items()}
    for name, s in selection['systems'].items():
        results['systems'][name] = {mode: report(apply_point(data, s['heads'], p), truth, p, by_video) for mode, p in s['frozen'].items()}
    comparisons = {}
    for mode, name in selection['primary'].items():
        a = results['systems'][name][mode]['per_match_primary']
        for base in ('slowfast-seed42', 'x3d-seed42'):
            comparisons[f'{mode}: {name} vs frozen {base}'] = bootstrap(a, results['baseline_frozen_sai41'][base][mode]['per_match_primary'])
    out = {'stage': 'sai-goal-improve-test', 'panel': 'test', 'goals': sum(map(len, truth.values())), 'matches': len(set(by_video.values())),
           'selection_sha256': runner.digest(SELECTION), 'primary': selection['primary'], 'results': results,
           'primary_vs_baseline_bootstrap': comparisons, 'gap_windows_scored_zero': data['gaps'], 'thresholds_refitted_on_test': False}
    runner.atomic_json(WORK/'test-report.json', out)
    print(f'Test panel: {out["matches"]} matches, {out["goals"]} goals (max 1 FP per match policy)')
    rows = [('frozen SAI-41 '+h, results['baseline_frozen_sai41'][h]) for h in (cid(m, 42) for m in MODELS)]
    rows += [(n, results['systems'][n]) for n in selection['systems']]
    for name, r in rows:
        line = '  '.join(f'{mode[:10]} F1 {r[mode][PRIMARY]["f1"]:.3f} ({r[mode][PRIMARY]["tp"]}/{r[mode][PRIMARY]["fp"]}/{r[mode][PRIMARY]["fn"]})' for mode in ('video_only', 'video_plus_audio'))
        print(f'{name:36s} {line}')
    print('Primary:', selection['primary']); print(json.dumps(comparisons, indent=1))
    print(f'Report: {WORK/"test-report.json"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--select', action='store_true'); action.add_argument('--evaluate', action='store_true')
    args = parser.parse_args()
    runner.torch = torch; torch.set_num_threads(1); WORK.mkdir(parents=True, exist_ok=True)
    with resume.patched_io(), runner.locked_session(WORK, True):
        select() if args.select else evaluate()


if __name__ == '__main__': main()
