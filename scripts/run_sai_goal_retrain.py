"""Goal heads retrained on full matches + learned score fusion, tested once on 12 fresh matches (3 Dec 2026).

Labelled full matches (18): the 6 SAI-41B confirmation matches and the 12 test-panel matches (test labels were
opened once on 3 Dec 2026 for the SAI-42 report, which stays as it is). Their frozen embedding banks already exist.
The fresh panel (run_sai_goal_panel_banks.py --panel fresh, 12 never-used valid matches) is the only evaluation.

Recipe (fixed before training, no tuning on the fresh matches):
  * 3 folds over the 18 matches (2 confirmation + 4 test-panel matches per fold, assigned by SHA-256 rank).
  * For every frozen head (4 models x seeds 42/43/44) and fold: start from the frozen head and fine-tune it on
    the full matches of the other two folds. Per epoch: every goal window (centre <= 2.5 s from a goal) x3,
    the 1500 highest-scoring frozen-head negatives that are >= 8 s from any goal (fixed list), and 6000 random
    negatives. Loss: distance-weighted BCE (negatives ramp 0 -> 1 between 2.5 and 8 s, as SAI-38/H04).
    Adam, lr 1e-4, 6 epochs, batch 32, no early stopping. Decode-gap windows are never used.
  * Out-of-fold (OOF) scores: each fold model scores its own held-out matches. Fresh scores: mean of the 3 fold
    models. Seeds are averaged per model.
  * Learned fusion: logistic regression over the per-model logits (+ audio logit and audio-available flag in
    video+audio mode), fit on OOF scores of all 18 matches; then the SAI-41 operating rule (max 1 FP per match,
    smooth5 hard NMS) picks thresholds on the same OOF scores. Also fit the same way: each retrained model alone
    (audio weight + thresholds), the retrained 4-model average, and fusion of the frozen heads (no retraining).
  * Internal estimate: every system is also refit on 2 folds and counted on the third (reported only).
  * Primary (declared now): retrained-fusion. Frozen baselines keep their frozen SAI-41 / dev v2 thresholds.

  python scripts/run_sai_goal_retrain.py --check                        CPU, 1-2 min, no fresh labels
  python scripts/run_sai_goal_retrain.py --train --session-minutes 240  GPU; resumable; scores the fresh panel
                                                                       for each family whose fresh banks are done
  python scripts/run_sai_goal_retrain.py --fuse                         CPU, fits fusion/thresholds on OOF scores
  python scripts/run_sai_goal_retrain.py --evaluate                     CPU, opens the fresh labels once
"""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import resume_sai_goal_confirmation as resume
import run_sai_goal_confirmation as conf
import run_sai_goal_improve as improve
import run_sai_goal_panel_banks as banks
from video_event_highlights.data.protocol import normalise_events
from video_event_highlights.training.contextual import context_weights, weighted_bce
from video_event_highlights.training.state import seed_everything

probe, frozen, runner, ROOT = conf.probe, conf.frozen, conf.runner, conf.ROOT
audio, screening = improve.audio, improve.screening
WORK = ROOT/'runs/sai-goal-retrain'
BUDGET = ROOT/'configs/goal-retrain-budget.json'
PLAN, SYSTEMS, OPENED = WORK/'plan.json', WORK/'systems.json', WORK/'fresh-labels-opened.json'
MODELS, SEEDS, PRIMARY = improve.MODELS, improve.SEEDS, improve.PRIMARY
FAMILY_MODELS = {'resnet18': ('resnet-pooling', 'resnet-transformer'), 'x3d_s': ('x3d',), 'slowfast_r50': ('slowfast',)}
FOLDS = 3
RECIPE = {'init': 'frozen head of the same model and seed', 'optimizer': 'Adam', 'learning_rate': 1e-4, 'epochs': 6,
          'batch_size': 32, 'positive_radius_ms': 2500, 'outer_radius_ms': 8000, 'positive_repeats': 3,
          'hard_negatives': 1500, 'hard_negative_min_distance_ms': 8000, 'random_negatives': 6000,
          'loss': 'context-weighted BCE (contextual.weighted_bce)', 'early_stopping': False, 'score_batch_size': 256}
FUSION = {'model': 'logistic regression, standardised inputs, L2 1e-2, class-balanced weights x distance ramp',
          'inputs_video_only': [f'logit {m}' for m in MODELS],
          'inputs_video_plus_audio': [f'logit {m}' for m in MODELS]+['audio logit x available', 'audio available'],
          'postprocessing': improve.ENSEMBLE_VARIANT, 'audio_weight': 'inside the fusion (no extra mixing)'}
L2 = 1e-2
RESCORE_TOLERANCE = improve.RESCORE_TOLERANCE
PRIMARY_SYSTEM = 'retrained-fusion'


def cid(model, seed): return f'{model}-seed{seed}'


def data_part(plan):
    """Plan without code SHAs: code fixes keep finished work; any data/recipe change invalidates it."""
    return {**plan, 'provenance': {k: v for k, v in plan['provenance'].items() if not k.startswith('scripts/')}}


def plan_identity(plan): return frozen.identity(data_part(plan))


def family_of(model): return frozen.transfer.base.context32.family_for(model)


# ---------------------------------------------------------------- panels and labels

def panels():
    """name -> (work folder with cache/banks, plan with videos/budget, frozen-score file for (head id, half))."""
    conf_plan = runner.read_json(improve.CONF/'plan.json')
    def conf_score(h, half):
        m, s = h.rsplit('-seed', 1)
        folder = improve.CONF/'cache/scores'/f'{m}-binary' if s == '42' else improve.SEEDS_WORK/'scores'/h
        return folder/f'half-{half:02d}.pt'
    out = {'confirmation': (improve.CONF, conf_plan, conf_score)}
    for name in ('test', 'fresh'):
        work = banks.PANELS[name]['work']
        plan = runner.read_json(work/'plan.json') if (work/'plan.json').exists() else None
        out[name] = (work, plan, lambda h, half, work=work: work/'cache/scores'/h/f'half-{half:02d}.pt')
    return out


def match_folds(conf_plan, test_plan):
    """Fold of each labelled match: SHA-256 rank within each panel, dealt round-robin (2 + 4 matches per fold)."""
    folds = {}
    for plan in (conf_plan, test_plan):
        matches = sorted({v['match_id'] for v in plan['videos']},
                         key=lambda m: hashlib.sha256(json.dumps(['goal-retrain-fold', 42, m]).encode()).hexdigest())
        for i, m in enumerate(matches): folds[m] = i % FOLDS
    return folds


def goal_times(labels_path, videos, expected):
    """Goal positions for the given halves only (labels of other halves are skipped unread)."""
    grouped = {v['video_path']: v for v in videos}; truth = {v: [] for v in grouped}; found = set()
    for item in runner.read_json(labels_path)['data']:
        video = item['inputs'][0]['path']
        if video not in grouped: continue
        found.add(video); events, _ = normalise_events(item['events'], grouped[video]['duration_ms'])
        truth[video] = sorted({e['position_ms'] for e in events if e['head'] == 'action' and e['label'] == 'Goal'})
    if found != set(grouped): raise ValueError(f'Missing halves in {labels_path.name}')
    if expected is not None and sum(map(len, truth.values())) != expected: raise ValueError(f'Expected {expected} goals in {labels_path.name}')
    return truth


def labelled_truth(freeze, plans):
    if not improve.OPENED.exists(): raise ValueError('Test-panel labels are not opened yet (run_sai_goal_improve.py --evaluate first)')
    conf_plan, test_plan = plans['confirmation'][1], plans['test'][1]
    truth = goal_times(ROOT/conf_plan['labels_path'], conf_plan['videos'], 26)
    truth.update(goal_times(ROOT/freeze['dataset_root']/'test.json', test_plan['videos'], 42))
    return truth


# ---------------------------------------------------------------- embedding banks

def load_family(panel_list, plans, family, guard, truth=None):
    """One family's banks for whole halves, concatenated. Same window assembly as SAI-41B (decode-gap windows:
    zero features, unmasked, flagged in 'gap'). Returns a dict of tensors over all windows plus half metadata."""
    config, _ = probe.bank_source.configs(family); dim = probe.DIMENSIONS[family]; flank = 8 if family == 'resnet18' else 1
    layouts = []
    for panel in panel_list:
        work, plan, _ = plans[panel]
        for half, video in enumerate(plan['videos']):
            rows = frozen.metadata_rows(video); keys, idx = probe.bank_source.layout(rows, family, config)
            layouts.append((panel, work, plan, half, video, rows, keys, idx))
    bank = torch.zeros(1+sum(len(x[6]) for x in layouts), dim); usable = torch.zeros(len(bank), dtype=torch.bool)
    out = {k: [] for k in ('idx', 'zero', 'mask', 'gap', 'distance')}; halves = []; offset = 0; start_window = 0
    for panel, work, plan, half, video, rows, keys, idx in layouts:
        chunk = plan['budget']['bank_chunk_size']
        for start in range(0, len(keys), chunk):
            guard.check()
            path = work/'cache/banks'/family/f'half-{half:02d}'/f'{start:06d}.pt'
            if not path.exists() or runner.digest(path) != runner.read_json(conf.sidecar(path))['sha256']: raise ValueError(f'Bank missing or changed: {path}')
            p = runner.load_tensor(path)
            part = keys[start:start+chunk]
            if p['keys'] != [list(k) if isinstance(k, tuple) else k for k in part]: raise ValueError(f'Token order changed: {path}')
            bank[offset+1+start:offset+1+start+len(part)] = p['features']; usable[offset+1+start:offset+1+start+len(part)] = p['usable']
        g = torch.where(idx == 0, 0, idx+offset)
        mask = ~usable[g]; central = mask[:, flank:-flank].any(1)
        if central.float().mean() > banks.GAP_LIMIT: raise ValueError(f'Too many decode-gap windows: {video["video_path"]}')
        for section in (slice(0, flank), slice(-flank, None)): mask[:, section] = mask[:, section].any(1, keepdim=True)
        zero = mask.clone(); mask[central] = False
        record = banks.read_gaps(work, family, half) if panel != 'confirmation' else {'windows': []}
        if record is None or record['windows'] != central.nonzero().flatten().tolist(): raise ValueError(f'Decode gaps differ from the panel record: {video["video_path"]}')
        centres = torch.tensor([(r['start_ms']+r['end_ms'])/2 for r in rows], dtype=torch.float64)
        goals = torch.tensor((truth or {}).get(video['video_path'], []), dtype=torch.float64)
        distance = (centres[:, None]-goals[None]).abs().min(1).values if len(goals) else torch.full((len(rows),), math.inf, dtype=torch.float64)
        for k, v in (('idx', g), ('zero', zero), ('mask', mask), ('gap', central), ('distance', distance.float())): out[k].append(v)
        halves.append({'panel': panel, 'half': half, 'video': video['video_path'], 'match': video['match_id'],
                       'windows': slice(start_window, start_window+len(rows))})
        offset += len(keys); start_window += len(rows)
    data = {k: torch.cat(v) for k, v in out.items()}
    data.update(bank=bank, halves=halves)
    return data


def batch(data, windows):
    x = data['bank'][data['idx'][windows]]; x[data['zero'][windows]] = 0
    return x, data['mask'][windows]


@torch.inference_mode()
def score(model, data, windows, device, guard):
    model.eval(); out = []
    for part in windows.split(RECIPE['score_batch_size']):
        guard.check(); x, m = batch(data, part)
        out.append(model(x.to(device), m.to(device))[:, :1].sigmoid().cpu())
    return torch.cat(out) if out else torch.zeros(0, 1)


def head_candidates(freeze):
    seeds = runner.read_json(banks.SEEDS_PLAN); out = {}
    for m in MODELS:
        out[cid(m, 42)] = {'model': m, 'lane': 'binary', 'seed': 42, 'weights': freeze['candidates'][f'{m}-binary']['weights']}
        for s in (43, 44): out[cid(m, s)] = {'model': m, 'lane': 'binary', 'seed': s, 'weights': seeds['candidates'][cid(m, s)]['weights']}
    return out


def reproduce(model, h, data, plans, device, guard):
    """Frozen head through this loader must give the cached panel scores (|diff| <= 1e-4) on every half."""
    worst = 0.; values = {}
    for info in data['halves']:
        w = torch.arange(info['windows'].start, info['windows'].stop)
        got = score(model, data, w, device, guard)
        want = improve.load(plans[info['panel']][2](h, info['half']))
        if want.shape != got.shape: raise ValueError(f'Cached score shape differs: {h} {info["video"]}')
        worst = max(worst, float((got-want.float()).abs().max())); values[info['video']] = got
    if worst > RESCORE_TOLERANCE: raise ValueError(f'Loader does not reproduce frozen scores of {h}: max |diff| {worst:.2e}')
    return worst, values


# ---------------------------------------------------------------- training

def unit_path(h, fold): return WORK/'units'/f'{h}-fold{fold}.pt'
def fresh_path(h, fold): return WORK/'fresh-scores'/f'{h}-fold{fold}.pt'


def fine_tune(candidate, h, fold, data, folds, frozen_scores, device, guard, run_id):
    seed = candidate['seed']*10+fold; seed_everything(seed)
    model = frozen.load_head(candidate).to(device)
    match = np.array([folds[i['match']] for i in data['halves'] for _ in range(i['windows'].stop-i['windows'].start)])
    train = torch.from_numpy(match != fold) & ~data['gap']
    d = data['distance']
    positive = (train & (d <= RECIPE['positive_radius_ms'])).nonzero().flatten()
    negative = (train & (d > RECIPE['positive_radius_ms'])).nonzero().flatten()
    far = (train & (d >= RECIPE['hard_negative_min_distance_ms'])).nonzero().flatten()
    frozen_all = torch.cat([frozen_scores[i['video']] for i in data['halves']])[:, 0]
    hard = far[frozen_all[far].argsort(descending=True)[:RECIPE['hard_negatives']]]
    weights = context_weights(d[:, None].clamp_max(1e9), (d <= RECIPE['positive_radius_ms']).float()[:, None],
                              RECIPE['positive_radius_ms'], RECIPE['outer_radius_ms'])[:, 0]
    optimizer = torch.optim.Adam(model.parameters(), lr=RECIPE['learning_rate']); history = []
    for epoch in range(RECIPE['epochs']):
        generator = torch.Generator().manual_seed(seed*100+epoch)
        sampled = negative[torch.randperm(len(negative), generator=generator)[:RECIPE['random_negatives']]]
        items = torch.cat([positive.repeat(RECIPE['positive_repeats']), hard, sampled])
        items = items[torch.randperm(len(items), generator=generator)]
        model.train(); total = 0.
        for part in items.split(RECIPE['batch_size']):
            guard.check(); x, m = batch(data, part)
            target = (d[part] <= RECIPE['positive_radius_ms']).float()[:, None].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = weighted_bce(model(x.to(device), m.to(device))[:, :1], target, weights[part][:, None].to(device))
            if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
            loss.backward(); optimizer.step(); total += loss.item()*len(part)
        history.append(round(total/len(items), 6))
    held = [i for i in data['halves'] if folds[i['match']] == fold]
    oof = {i['video']: score(model, data, torch.arange(i['windows'].start, i['windows'].stop), device, guard) for i in held}
    return {'identity': frozen.identity([run_id, h, fold]), 'model': {k: v.cpu() for k, v in model.state_dict().items()},
            'history': history, 'positives': len(positive), 'hard_negatives': len(hard), 'oof': oof}


def train(minutes, device):
    plan = runner.read_json(PLAN); run_id = plan_identity(plan)
    if data_part(plan) != data_part(check(write=False)): raise ValueError('Inputs changed since --check; run --check again')
    freeze = probe.verify_freeze(); plans = panels(); folds = plan['folds']; candidates = head_candidates(freeze)
    truth = labelled_truth(freeze, plans)
    fresh_status = runner.read_json(plans['fresh'][0]/'status.json') if (plans['fresh'][0]/'status.json').exists() else None
    guard = runner.Budget(runner.read_json(BUDGET), minutes, work=WORK, budget_file=BUDGET)
    proof = runner.read_json(WORK/'reproduction.json') if (WORK/'reproduction.json').exists() else {}
    try:
        for family, models in FAMILY_MODELS.items():
            heads = [cid(m, s) for m in models for s in SEEDS]
            pending = [(h, k) for h in heads for k in range(FOLDS) if conf.existing(unit_path(h, k), frozen.identity([run_id, h, k])) is None]
            if pending:
                guard.check(boundary=True)
                print(f'RETRAIN {family}: loading the 18 labelled matches', flush=True)
                data = load_family(('confirmation', 'test'), plans, family, guard, truth)
                for h in heads:
                    if not any(p[0] == h for p in pending): continue
                    model = frozen.load_head(candidates[h]).to(device)
                    worst, frozen_scores = reproduce(model, h, data, plans, device, guard); del model
                    proof[f'labelled/{h}'] = worst; runner.atomic_json(WORK/'reproduction.json', proof)
                    for k in range(FOLDS):
                        if (h, k) not in pending: continue
                        guard.check(boundary=True); started = time.time()
                        unit = fine_tune(candidates[h], h, k, data, folds, frozen_scores, device, guard, run_id)
                        runner.atomic_bytes(unit_path(h, k), runner.tensor_bytes(unit))
                        runner.atomic_json(conf.sidecar(unit_path(h, k)), {'sha256': runner.digest(unit_path(h, k))})
                        print(f'RETRAIN {h} fold {k+1}/{FOLDS}: losses {unit["history"]} ({(time.time()-started)/60:.1f} min)', flush=True)
                del data; gc.collect()
            done = fresh_status is not None and fresh_status['halves_done'][family] == fresh_status['halves']
            todo = [(h, k) for h in heads for k in range(FOLDS) if conf.existing(fresh_path(h, k), frozen.identity([run_id, 'fresh', h, k])) is None]
            if not todo: continue
            if not done:
                print(f'RETRAIN {family}: fresh-panel banks not finished yet; fresh scoring waits for the next run', flush=True); continue
            guard.check(boundary=True)
            print(f'RETRAIN {family}: scoring the fresh panel', flush=True)
            data = load_family(('fresh',), plans, family, guard)
            windows = torch.arange(len(data['gap']))
            for h in sorted({h for h, _ in todo}):
                model = frozen.load_head(candidates[h]).to(device)
                proof[f'fresh/{h}'], _ = reproduce(model, h, data, plans, device, guard); runner.atomic_json(WORK/'reproduction.json', proof)
                for k in range(FOLDS):
                    if (h, k) not in todo: continue
                    guard.check(boundary=True)
                    unit = conf.existing(unit_path(h, k), frozen.identity([run_id, h, k]))
                    model.load_state_dict(unit['model'], strict=True)
                    values = score(model, data, windows, device, guard)
                    out = {i['video']: values[i['windows']] for i in data['halves']}
                    runner.atomic_bytes(fresh_path(h, k), runner.tensor_bytes({'identity': frozen.identity([run_id, 'fresh', h, k]), 'scores': out}))
                    runner.atomic_json(conf.sidecar(fresh_path(h, k)), {'sha256': runner.digest(fresh_path(h, k))})
                    print(f'RETRAIN fresh scores {h} fold {k+1}/{FOLDS} saved', flush=True)
                del model
            del data; gc.collect()
        units = sum(conf.existing(unit_path(cid(m, s), k), frozen.identity([run_id, cid(m, s), k])) is not None for m in MODELS for s in SEEDS for k in range(FOLDS))
        scored = sum(conf.existing(fresh_path(cid(m, s), k), frozen.identity([run_id, 'fresh', cid(m, s), k])) is not None for m in MODELS for s in SEEDS for k in range(FOLDS))
        runner.atomic_json(WORK/'status.json', {'identity': run_id, 'units_trained': units, 'units_fresh_scored': scored, 'units': 36,
                                                'reproduction_max_abs_difference': proof, 'fresh_labels_opened': OPENED.exists()})
        print(f'RETRAIN status: {units}/36 fine-tuned heads, {scored}/36 scored on the fresh panel', flush=True)
        if units == 36 and scored == 36: print('RETRAIN complete. Next: --fuse, then --evaluate', flush=True)
    except runner.StopRun as error:
        print(f'{error}. Run the same command again to continue.', flush=True)
    finally:
        guard.close()


# ---------------------------------------------------------------- fusion and systems

def labelled_data(freeze, plan):
    """Frozen + retrained OOF scores, audio, offsets and truth on the 18 labelled matches (SAI-42 loaders)."""
    run_id = plan_identity(plan); conf_data = improve.confirmation()
    work = banks.PANELS['test']['work']; tplan = runner.read_json(work/'plan.json')
    trun = frozen.identity({k: tplan[k] for k in ('panel', 'videos', 'budget', 'candidate_freeze_sha256')})
    heads = [cid(m, s) for m in MODELS for s in SEEDS]
    test = improve.panel_data(work, tplan, trun, heads, {h: h.rsplit('-seed', 1)[0] for h in heads})
    test['truth'] = goal_times(ROOT/freeze['dataset_root']/'test.json', tplan['videos'], 42)
    data = improve.merge(conf_data, test)
    gaps = {f: {tplan['videos'][half]['video_path'] for half in v} for f, v in test['gaps'].items()}
    retrained = {}
    for h in heads:
        parts = {}
        for k in range(FOLDS):
            unit = conf.existing(unit_path(h, k), frozen.identity([run_id, h, k]))
            if unit is None: raise ValueError(f'Fine-tuned head missing: {h} fold {k}; finish --train first')
            parts.update(unit['oof'])
        retrained[h] = zero_gaps(parts, data['grouped'], gaps.get(family_of(h.rsplit('-seed', 1)[0]), set()), plan, 'test', h)
    data['retrained'] = retrained
    return data


def zero_gaps(parts, grouped, gap_videos, plan, panel, h):
    """Concatenate per-half scores in panel order; decode-gap windows get score 0 (as for the frozen heads)."""
    out = []
    work = banks.PANELS[panel]['work'] if panel in banks.PANELS else None
    for v, rows in grouped.items():
        x = parts[v].double().numpy().copy()
        if x.shape != (len(rows), 1): raise ValueError(f'Bad score shape {h} {v}')
        if v in gap_videos:
            half = [i for i, video in enumerate(runner.read_json(work/'plan.json')['videos']) if video['video_path'] == v][0]
            x[banks.read_gaps(work, family_of(h.rsplit('-seed', 1)[0]), half)['windows']] = 0
        out.append(x)
    return np.concatenate(out)


def model_scores(data, source):
    """Per-model seed average. source: 'retrained' or 'scores' (frozen)."""
    return {m: np.mean([data[source][cid(m, s)] for s in SEEDS], 0) for m in MODELS}


def features(data, source, mode):
    z = [improve.logit(v[:, 0]) for v in model_scores(data, source).values()]
    if mode == 'video_plus_audio':
        u = data['usable'][:, 0].astype(float); z += [improve.logit(data['sound'][:, 0])*u, u]
    return np.stack(z, 1)


def window_targets(data):
    labels, distances = [], []
    for v, rows in data['grouped'].items():
        goals = np.array(data['truth'][v], float)
        c = np.array([(r['start_ms']+r['end_ms'])/2 for r in rows])
        distances.append(np.abs(c[:, None]-goals[None]).min(1) if len(goals) else np.full(len(rows), np.inf))
    d = np.concatenate(distances); y = (d <= RECIPE['positive_radius_ms']).astype(float)
    w = np.where(y == 1, 1., np.clip((d-RECIPE['positive_radius_ms'])/(RECIPE['outer_radius_ms']-RECIPE['positive_radius_ms']), 0, 1))
    return y, w


def fit_lr(X, y, w):
    mean, scale = X.mean(0), X.std(0)+1e-6
    Z = torch.tensor((X-mean)/scale); Y = torch.tensor(y); W = torch.tensor(w)
    W = torch.where(Y == 1, W*(W[Y == 0].sum()/W[Y == 1].sum().clamp_min(1)), W)  # class-balanced
    beta = torch.zeros(Z.shape[1]+1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([beta], max_iter=200, line_search_fn='strong_wolfe')
    def closure():
        optimizer.zero_grad(); logits = Z@beta[:-1]+beta[-1]
        loss = (F.binary_cross_entropy_with_logits(logits, Y, reduction='none')*W).sum()/W.sum()+L2*(beta[:-1]**2).sum()
        loss.backward(); return loss
    optimizer.step(closure)
    b = beta.detach().numpy()
    return {'mean': mean.tolist(), 'scale': scale.tolist(), 'coef': b[:-1].tolist(), 'intercept': float(b[-1])}


def apply_lr(lr, X):
    z = ((X-np.array(lr['mean']))/np.array(lr['scale']))@np.array(lr['coef'])+lr['intercept']
    return (1/(1+np.exp(-np.clip(z, -30, 30))))[:, None]


def system_names():
    out = [PRIMARY_SYSTEM, 'frozen-fusion', 'retrained-all4-avg']
    out += [f'retrained-{m}-avg3' for m in MODELS]+[f'frozen-{m}-avg3-refit' for m in MODELS]
    return out


def fit_system(name, data, mode, freeze, fit_videos, y, w):
    """Fit one system on fit_videos. Returns a frozen point (JSON) usable by predict()."""
    fit_rows = np.concatenate([[v in fit_videos]*len(r) for v, r in data['grouped'].items()]).astype(bool)
    if name.endswith('fusion'):
        source = 'retrained' if name.startswith('retrained') else 'scores'
        X = features(data, source, mode); lr = fit_lr(X[fit_rows], y[fit_rows], w[fit_rows])
        point, _ = improve.fit_and_count(data, apply_lr(lr, X), improve.ENSEMBLE_VARIANT, False, False, fit_videos)
        return {'kind': 'fusion', 'source': source, 'lr': lr, 'variant': improve.ENSEMBLE_VARIANT, 'offset_regressor': None, **point}
    source = 'scores' if name.startswith('frozen') else 'retrained'
    models = list(MODELS) if 'all4' in name else [name.split('-', 1)[1].rsplit('-avg3', 1)[0]]
    values = np.mean([model_scores(data, source)[m] for m in models], 0)
    if len(models) > 1: variant, offset = improve.ENSEMBLE_VARIANT, None
    else:
        p = freeze['candidates'][f'{models[0]}-binary']['modes'][mode]; variant, offset = p['variant'], p['offset_regressor']
    point, _ = improve.fit_and_count(data, values, variant, offset is not None, mode == 'video_plus_audio', fit_videos)
    return {'kind': 'average', 'source': source, 'models': models, 'variant': variant, 'offset_regressor': offset, **point}


def predict(data, point, mode):
    if point['kind'] == 'fusion':
        values = apply_lr(point['lr'], features(data, point['source'], mode))
    else:
        values = np.mean([model_scores(data, point['source'])[m] for m in point['models']], 0)
        if mode == 'video_plus_audio':
            values = np.where(data['usable'], (1-point['audio_weight'])*values+point['audio_weight']*data['sound'], values)
    shifts = data['offsets'] if point['offset_regressor'] else np.zeros_like(values)
    return screening.candidates(data['grouped'], values, point['variant'], shifts)


def fuse():
    if OPENED.exists(): raise ValueError('Fresh labels were already opened; the systems are locked')
    plan = runner.read_json(PLAN); freeze = probe.verify_freeze(); started = time.time()
    data = labelled_data(freeze, plan); y, w = window_targets(data)
    goals = int(sum(map(len, data['truth'].values()))); matches = sorted({r[0]['match_id'] for r in data['grouped'].values()})
    if len(matches) != 18 or goals != 68: raise ValueError('Expected 18 labelled matches / 68 goals')
    print(f'Labelled full matches: {len(matches)} matches, {len(data["grouped"])} halves, {len(y)} windows, {goals} goals', flush=True)
    fold_of = {v: plan['folds'][r[0]['match_id']] for v, r in data['grouped'].items()}
    result = {}
    for name in system_names():
        result[name] = {'internal_cv': {}, 'frozen': {}}
        for mode in ('video_only', 'video_plus_audio'):
            total = {'tp': 0, 'fp': 0, 'fn': 0}
            for k in range(FOLDS):
                point = fit_system(name, data, mode, freeze, {v for v in fold_of if fold_of[v] != k}, y, w)
                held = {v for v in fold_of if fold_of[v] == k}
                c = audio.evaluate([p for p in predict(data, point, mode) if p['video'] in held], {v: data['truth'][v] for v in held}, point['thresholds'][PRIMARY])
                for x in total: total[x] += c[x]
            result[name]['internal_cv'][mode] = {**total, 'f1': round(improve.f1(total), 4)}
            result[name]['frozen'][mode] = fit_system(name, data, mode, freeze, set(fold_of), y, w)
            r = result[name]['internal_cv'][mode]
            print(f'{name:34s} {mode:17s} internal 3-fold F1 {r["f1"]:.3f} ({r["tp"]}/{r["fp"]}/{r["fn"]})', flush=True)
    out = {'stage': 'sai-goal-retrain-systems', 'plan_sha256': runner.digest(PLAN), 'labelled': {'matches': matches, 'goals': goals,
           'windows': int(len(y))}, 'primary': PRIMARY_SYSTEM, 'fusion': FUSION, 'systems': result,
           'fresh_labels_opened': False, 'minutes': round((time.time()-started)/60, 1)}
    runner.atomic_json(SYSTEMS, out)
    print(f'Systems frozen (primary {PRIMARY_SYSTEM}), no fresh labels opened: {SYSTEMS}')


def evaluate():
    systems = runner.read_json(SYSTEMS); plan = runner.read_json(PLAN); run_id = plan_identity(plan)
    if systems['plan_sha256'] != runner.digest(PLAN): raise ValueError('Plan changed after --fuse')
    selection = runner.read_json(improve.SELECTION); freeze = probe.verify_freeze()
    work = banks.PANELS['fresh']['work']; fplan = runner.read_json(work/'plan.json')
    frun = frozen.identity({k: fplan[k] for k in ('panel', 'videos', 'budget', 'candidate_freeze_sha256')})
    heads = sorted({h for s in selection['systems'].values() for h in s['heads']} | {cid(m, s) for m in MODELS for s in SEEDS})
    models = {cid(m, s): m for m in MODELS for s in SEEDS}; models.update({h: c['model'] for h, c in banks.extra_heads().items()})
    data = improve.panel_data(work, fplan, frun, heads, models)  # every frozen score present before any label is read
    gaps = {f: {fplan['videos'][half]['video_path'] for half in v} for f, v in data['gaps'].items()}
    data['retrained'] = {}
    for m in MODELS:
        for s in SEEDS:
            h = cid(m, s); parts = []
            for k in range(FOLDS):
                p = conf.existing(fresh_path(h, k), frozen.identity([run_id, 'fresh', h, k]))
                if p is None: raise ValueError(f'Fresh scores missing: {h} fold {k}; finish --train first')
                parts.append(p['scores'])
            mean = {v: torch.stack([q[v] for q in parts]).mean(0) for v in parts[0]}
            data['retrained'][h] = zero_gaps(mean, data['grouped'], gaps.get(family_of(m), set()), plan, 'fresh', h)
    if OPENED.exists():
        if runner.read_json(OPENED)['systems_sha256'] != runner.digest(SYSTEMS): raise ValueError('Systems changed after the fresh labels were opened')
    else:
        runner.atomic_json(OPENED, {'systems_sha256': runner.digest(SYSTEMS), 'opened_at': time.strftime('%Y-%m-%d %H:%M:%S')})
    # First and only read of the fresh-panel labels.
    truth = goal_times(ROOT/freeze['dataset_root']/'valid.json', fplan['videos'], None)
    data['truth'] = truth; by_video = {v: r[0]['match_id'] for v, r in data['grouped'].items()}
    results = {'baseline_frozen_sai41': {}, 'baseline_sai42_selection': {}, 'systems': {}}
    for m in MODELS:
        c = freeze['candidates'][f'{m}-binary']
        results['baseline_frozen_sai41'][cid(m, 42)] = {mode: improve.report(improve.apply_point(data, [cid(m, 42)],
            {'normalisation': {'kind': 'none', 'level': 'half', 'reference': {cid(m, 42): None}}, **p}), truth, p, by_video) for mode, p in c['modes'].items()}
    for name, s in selection['systems'].items():
        results['baseline_sai42_selection'][name] = {mode: improve.report(improve.apply_point(data, s['heads'], p), truth, p, by_video) for mode, p in s['frozen'].items()}
    for name, s in systems['systems'].items():
        results['systems'][name] = {mode: improve.report(predict(data, p, mode), truth, p, by_video) for mode, p in s['frozen'].items()}
    comparisons = {}
    for mode in ('video_only', 'video_plus_audio'):
        a = results['systems'][PRIMARY_SYSTEM][mode]['per_match_primary']
        others = {'frozen x3d-seed42': results['baseline_frozen_sai41']['x3d-seed42'], 'frozen slowfast-seed42': results['baseline_frozen_sai41']['slowfast-seed42'],
                  'SAI-42 primary slowfast-avg3': results['baseline_sai42_selection']['slowfast-avg3'], 'frozen-fusion': results['systems']['frozen-fusion']}
        for label, r in others.items(): comparisons[f'{mode}: {PRIMARY_SYSTEM} vs {label}'] = improve.bootstrap(a, r[mode]['per_match_primary'])
    out = {'stage': 'sai-goal-retrain-fresh', 'panel': 'fresh', 'goals': sum(map(len, truth.values())), 'matches': len(set(by_video.values())),
           'systems_sha256': runner.digest(SYSTEMS), 'primary': PRIMARY_SYSTEM, 'results': results, 'primary_bootstrap': comparisons,
           'internal_cv': {n: s['internal_cv'] for n, s in systems['systems'].items()},
           'gap_windows_scored_zero': data['gaps'], 'thresholds_refitted_on_fresh': False}
    runner.atomic_json(WORK/'fresh-report.json', out)
    print(f'Fresh panel: {out["matches"]} matches, {out["goals"]} goals (max 1 FP per match policy)')
    rows = [('frozen SAI-41 '+h, r) for h, r in results['baseline_frozen_sai41'].items()]
    rows += [('SAI-42 '+n, results['baseline_sai42_selection'][n]) for n in ('slowfast-avg3', 'resnet-pooling-avg3', 'x3d-avg3', 'all4-avg')]
    rows += list(results['systems'].items())
    for name, r in rows:
        line = '  '.join(f'{mode[:10]} F1 {r[mode][PRIMARY]["f1"]:.3f} ({r[mode][PRIMARY]["tp"]}/{r[mode][PRIMARY]["fp"]}/{r[mode][PRIMARY]["fn"]})' for mode in ('video_only', 'video_plus_audio'))
        print(f'{name:40s} {line}')
    print(json.dumps(comparisons, indent=1)); print(f'Report: {WORK/"fresh-report.json"}')


# ---------------------------------------------------------------- plan

def check(write=True):
    """Label-free: confirms every input exists, assigns folds and records the recipe."""
    freeze = probe.verify_freeze(); plans = panels()
    for name in ('test', 'fresh'):
        if plans[name][1] is None: raise ValueError(f'Run run_sai_goal_panel_banks.py --panel {name} --check first')
    status = runner.read_json(plans['test'][0]/'status.json')
    if any(v != status['halves'] for v in status['halves_done'].values()): raise ValueError('Test-panel banks incomplete')
    for family in FAMILY_MODELS:
        for half in range(len(plans['confirmation'][1]['videos'])):
            if not (improve.CONF/'cache/banks'/family/f'half-{half:02d}').is_dir(): raise ValueError(f'Confirmation banks missing: {family} half {half}')
    labelled = {v['match_id'] for p in ('confirmation', 'test') for v in plans[p][1]['videos']}
    fresh = {v['match_id'] for v in plans['fresh'][1]['videos']}
    if len(labelled) != 18 or len(fresh) != 12 or labelled & fresh: raise ValueError('Expected 18 labelled and 12 separate fresh matches')
    candidates = head_candidates(freeze)
    for h, c in candidates.items():
        if runner.digest(ROOT/c['weights']['path']) != c['weights']['sha256']: raise ValueError(f'Head changed: {h}')
    files = [Path(__file__), Path(improve.__file__), Path(banks.__file__), Path(conf.__file__), BUDGET,
             ROOT/'src/video_event_highlights/training/contextual.py', improve.SELECTION]
    plan = {'stage': 'sai-goal-retrain', 'recipe': RECIPE, 'fusion': FUSION, 'primary': PRIMARY_SYSTEM, 'systems': system_names(),
            'folds': match_folds(plans['confirmation'][1], plans['test'][1]), 'fresh_matches': sorted(fresh),
            'panel_plans': {p: runner.digest(plans[p][0]/'plan.json') for p in ('confirmation', 'test', 'fresh')},
            'heads': {h: c['weights'] for h, c in candidates.items()}, 'fresh_labels_opened': False,
            'provenance': {p.resolve().relative_to(Path(ROOT).resolve()).as_posix(): runner.digest(p) for p in files}}
    if write:
        if PLAN.exists() and data_part(runner.read_json(PLAN)) == data_part(plan): runner.atomic_json(PLAN, plan)  # code-only change
        else: runner.frozen_json(PLAN, plan)
        print(f'Folds: {sorted(plan["folds"].items(), key=lambda kv: kv[1])}')
        print(f'CPU check passed, no fresh labels opened: {PLAN}')
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    for a in ('--check', '--train', '--fuse', '--evaluate'): action.add_argument(a, action='store_true')
    parser.add_argument('--session-minutes', type=float); parser.add_argument('--device', default='cuda', choices=('cuda', 'cpu'))
    args = parser.parse_args()
    if args.train and (args.session_minutes is None or not math.isfinite(args.session_minutes) or args.session_minutes <= 0):
        parser.error('Specify positive --session-minutes')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')  # before any CUDA work (deterministic fine-tuning)
    runner.torch = torch; torch.set_num_threads(4 if args.device == 'cpu' else 1)
    WORK.mkdir(parents=True, exist_ok=True); (WORK/'cache').mkdir(exist_ok=True)
    with resume.patched_io(), runner.locked_session(WORK, True):
        if args.check: check()
        elif args.train:
            if args.device == 'cuda' and not torch.cuda.is_available(): raise ValueError('CUDA GPU required (or pass --device cpu)')
            train(args.session_minutes, args.device)
        elif args.fuse: fuse()
        else: evaluate()


if __name__ == '__main__': main()
