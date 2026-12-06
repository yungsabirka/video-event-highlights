"""SAI-41C: frozen seed43/44 binary Goal heads on the SAI-41B confirmation panel.

No training, no new feature extraction and no fitting on confirmation labels.
Seed43/44 heads come from SAI-39C. Their audio weights and thresholds are fit once
on the six OLD development matches with the same rule as the seed42 freeze.
Confirmation scores are computed from the SHA-checked SAI-41B embedding cache.

  python scripts/run_sai_goal_confirmation_seeds.py --check   # CPU: fit dev points, verify seed42 refit
  python scripts/run_sai_goal_confirmation_seeds.py --run     # scores (GPU if available) + reports
"""
import argparse
import gc
from pathlib import Path
import time

import numpy as np
import torch

import resume_sai_goal_confirmation as resume
import run_sai_goal_confirmation as conf
from video_event_highlights.data.protocol import normalise_events

frozen, runner, ROOT = conf.frozen, conf.runner, conf.ROOT
WORK = ROOT/'runs/sai-goal-confirmation-seeds'
REPEATS = ROOT/'runs/sai-goal-repeats'
SEEDS = (43, 44)
MODELS = ('resnet-pooling', 'resnet-transformer', 'x3d', 'slowfast')
family_for = frozen.transfer.base.context32.family_for


class CacheOnly:
    """Guard for cache reads: any attempt to extract or save new SAI-41B artifacts fails."""
    def check(self, boundary=False): pass
    def save(self, path, payload): raise ValueError(f'SAI-41B cache entry missing, refusing to recompute: {path}')


def seed42_reference():
    """Seed42 freeze, SAI-41B plan and completed summary, all SHA/identity checked."""
    freeze = conf.probe.verify_freeze()
    plan = runner.read_json(conf.WORK/'plan.json')
    if plan['candidate_freeze_sha256'] != runner.digest(frozen.WORK/'plan.json'): raise ValueError('Freeze changed after SAI-41B')
    run_id = frozen.identity(plan)
    summary = runner.read_json(conf.WORK/'summary.json')
    if summary['identity'] != run_id or not summary['all_eight_candidates_complete']: raise ValueError('SAI-41B not complete')
    for report in summary['reports'].values():
        if runner.digest(ROOT/report['path']) != report['sha256']: raise ValueError('SAI-41B report changed')
    return freeze, plan, run_id, summary


def same_point(a, b):
    return a['audio_weight'] == b['audio_weight'] and all(
        np.isclose(a['thresholds'][k], b['thresholds'][k], rtol=0, atol=1e-9) for k in b['thresholds'])


def prepare():
    freeze, cplan, run_id, _ = seed42_reference()
    # The old-development context is the SAI-39A screening plan that the seed42 freeze used
    # (prepare_sai_goal_confirmation: parent = run_sai_goal_repeats context[3] = this JSON).
    # Instead of re-running the whole ancestor chain (it re-hashes unrelated files such as
    # src/video_event_highlights/cli.py, edited after SAI-41B), every input is SHA-checked
    # against the SAI-41B/freeze records, and the seed42 refit below must reproduce the
    # frozen operating points exactly.
    parent_path = frozen.screening.WORK/'plan.json'
    key = parent_path.relative_to(ROOT).as_posix()
    if runner.digest(parent_path) != cplan['provenance'][key]: raise ValueError(f'{key} changed since SAI-41B')
    parent = runner.read_json(parent_path)
    aplan_path = frozen.transfer.WORK/'plan.json'
    if runner.digest(aplan_path) != freeze['provenance'][aplan_path.relative_to(ROOT).as_posix()]: raise ValueError('SAI-40 plan changed')
    aplan = runner.read_json(aplan_path)
    if runner.digest(ROOT/parent['audio_scores']) != freeze['provenance'][parent['audio_scores']]: raise ValueError('Dev audio scores changed')
    if runner.digest(ROOT/parent['offsets']['resnet18']['path']) != parent['offsets']['resnet18']['sha256']: raise ValueError('Dev offsets changed')
    repeats = runner.read_json(REPEATS/'summary.json')
    grouped = {v: parent['grouped'][v] for v in parent['half_order']}
    count = sum(map(len, grouped.values()))
    sound = runner.load_tensor(ROOT/parent['audio_scores'])
    sound_values, usable = sound['scores'].double().numpy(), sound['usable'].numpy()[:, None]
    offsets = runner.load_tensor(ROOT/parent['offsets']['resnet18']['path'])['offsets_ms'].double().numpy()
    candidates, reproduced = {}, {}
    for name in MODELS:
        reference = freeze['candidates'][f'{name}-binary']
        # Control: refitting seed42 development scores must reproduce the frozen seed42 operating points.
        # Loaded exactly as prepare_sai_goal_confirmation did for the binary lane.
        if runner.digest(ROOT/reference['development_scores']['path']) != reference['development_scores']['sha256']: raise ValueError('Seed42 dev scores changed')
        if name == 'slowfast': ref_values = runner.load_tensor(ROOT/reference['development_scores']['path'])['scores'].double().numpy()
        else: ref_values = frozen.screening.previous.source_scores(parent, aplan['recipes'][name]['source'])
        if ref_values.shape != (count, 1): raise ValueError('Seed42 dev score alignment changed')
        for seed in SEEDS:
            folder = REPEATS/name/f'seed-{seed}'; report = runner.read_json(folder/'comparison.json')
            if runner.digest(folder/'comparison.json') != repeats['stages'][f'{name}-{seed}']['sha256']: raise ValueError('SAI-39C report changed')
            if report['seed'] != seed or report['model'] != name: raise ValueError('Wrong repeat report')
            if runner.digest(folder/'best.pt') != report['weights_sha256'] or runner.digest(folder/'assessment-scores.pt') != report['scores_sha256']:
                raise ValueError(f'SAI-39C artifact changed: {folder}')
            saved = runner.load_tensor(folder/'assessment-scores.pt')
            values = (saved['scores'] if isinstance(saved, dict) else saved).double().numpy()
            if values.shape != (count, 1) or not np.isfinite(values).all(): raise ValueError('Invalid dev score alignment')
            entry = {'model': name, 'lane': 'binary', 'seed': seed, 'output_index': 0, 'trained_outputs': 1,
                     'weights': {'path': (folder/'best.pt').relative_to(ROOT).as_posix(), 'sha256': report['weights_sha256']},
                     'development_scores': {'path': (folder/'assessment-scores.pt').relative_to(ROOT).as_posix(), 'sha256': report['scores_sha256']},
                     'modes': {}}
            for mode, point in reference['modes'].items():
                shifts = offsets if point['offset_regressor'] else np.zeros_like(values)
                fitted = frozen.fit_points(grouped, parent['truth'], values, sound_values, usable, point['variant'], shifts, mode == 'video_plus_audio')
                entry['modes'][mode] = {'variant_name': point['variant_name'], 'variant': point['variant'],
                                        'offset_regressor': point['offset_regressor'], **fitted}
            candidates[f'{name}-seed{seed}'] = entry
        for mode, point in reference['modes'].items():
            shifts = offsets if point['offset_regressor'] else np.zeros_like(ref_values)
            refit = frozen.fit_points(grouped, parent['truth'], ref_values, sound_values, usable, point['variant'], shifts, mode == 'video_plus_audio')
            if not same_point(refit, point): raise ValueError(f'Seed42 refit does not reproduce the freeze: {name} {mode}')
            reproduced[f'{name}-{mode}'] = True
    return {'stage': 'SAI-41C-seed43-44-on-confirmation', 'sai41b_identity': run_id,
            'sai41b_plan_sha256': runner.digest(conf.WORK/'plan.json'),
            'candidate_freeze_sha256': runner.digest(frozen.WORK/'plan.json'),
            'candidates': candidates, 'seed42_refit_reproduced': reproduced,
            'policy': 'Binary lane only. Seed43/44 SAI-39C heads, recipes and postprocessing inherited from the seed42 freeze; audio weight and thresholds fit once on all six OLD development matches (primary max1FP/match). No training, no extraction, no confirmation-label fitting, no best-seed selection.',
            'new_training': False, 'new_feature_extraction': False, 'thresholds_refitted_on_confirmation': False, 'test_used': False,
            'provenance': {p.relative_to(ROOT).as_posix(): runner.digest(p) for p in (Path(__file__), Path(conf.__file__), Path(frozen.__file__), parent_path, REPEATS/'summary.json')}}


def load_head(candidate, device):
    path = ROOT/candidate['weights']['path']
    if runner.digest(path) != candidate['weights']['sha256']: raise ValueError('Head changed')
    model = frozen.transfer.base.make_head(candidate['model'])
    model.load_state_dict(runner.load_tensor(path)['model'], strict=True)
    return model.to(device).eval()


def score(model, features, mask, batch, device):
    out = []
    with torch.inference_mode():
        for s in range(0, len(features), batch):
            out.append(model(features[s:s+batch].to(device), mask[s:s+batch].to(device))[:, :1].sigmoid().cpu())
    values = torch.cat(out); conf.valid_scores(values, len(features))
    return values


def run(plan, device):
    freeze, cplan, run_id, summary = seed42_reference()
    if plan['sai41b_identity'] != run_id: raise ValueError('SAI-41B identity changed since --check')
    guard, batch = CacheOnly(), cplan['budget']['head_batch_size']
    videos = cplan['videos']; started = time.time(); checks = {}
    for family in ('resnet18', 'x3d_s', 'slowfast_r50'):
        names = [n for n in MODELS if family_for(n) == family]
        for half, video in enumerate(videos):
            todo = [cid for cid, c in plan['candidates'].items() if c['model'] in names and not (WORK/'scores'/cid/f'half-{half:02d}.pt').exists()]
            if not todo: continue
            rows = frozen.metadata_rows(video)
            features, mask = conf.half_features(freeze, cplan, rows, family, half, guard, run_id)
            for name in names:  # control: seed42 heads on the cached features must reproduce SAI-41B scores
                cid = f'{name}-binary'
                saved = conf.existing(conf.WORK/'cache/scores'/cid/f'half-{half:02d}.pt', frozen.identity([run_id, cid, half]))
                if saved is None: raise ValueError(f'SAI-41B score cache missing: {cid} half {half}')
                model = load_head(freeze['candidates'][cid], device)
                diff = float((score(model, features, mask, batch, device)-saved['scores']).abs().max()); del model
                if diff > 1e-3: raise ValueError(f'Seed42 control mismatch {cid} half {half}: {diff}')
                checks[f'{cid}-half-{half:02d}'] = diff
            for cid in todo:
                model = load_head(plan['candidates'][cid], device)
                (WORK/'scores'/cid).mkdir(parents=True, exist_ok=True)
                runner.atomic_bytes(WORK/'scores'/cid/f'half-{half:02d}.pt', runner.tensor_bytes({'scores': score(model, features, mask, batch, device)}))
                del model
            del features, mask; gc.collect()
            if device == 'cuda': torch.cuda.empty_cache()
            print(f'SAI-41C {family} half {half+1}/12 done ({(time.time()-started)/60:.1f} min)', flush=True)
    runner.atomic_json(WORK/'seed42-control.json', {'max_abs_diff': checks, 'tolerance': 1e-3})
    # Same evaluation inputs as SAI-41B final_reports.
    grouped = {v['video_path']: frozen.metadata_rows(v) for v in videos}
    sound, usable, shifts = [], [], []
    for half, rows in enumerate(grouped.values()):
        a, b = conf.half_audio(freeze, cplan, rows, half, guard, run_id); sound.append(a); usable.append(b)
        off = conf.existing(conf.WORK/'cache/offsets'/f'half-{half:02d}.pt', frozen.identity([run_id, 'offset', half]))
        if off is None: raise ValueError(f'SAI-41B offset cache missing: half {half}')
        shifts.append(off['offsets_ms'])
    sound = torch.cat(sound).double().numpy(); usable = torch.cat(usable).numpy()[:, None]; shift = torch.cat(shifts).double().numpy()
    truth = {v: [] for v in grouped}
    for item in runner.read_json(ROOT/cplan['labels_path'])['data']:
        video = item['inputs'][0]['path']
        if video in grouped:
            events, _ = normalise_events(item['events'], grouped[video][0]['duration_ms'])
            truth[video] = sorted({e['position_ms'] for e in events if e['head'] == 'action' and e['label'] == 'Goal'})
    if sum(map(len, truth.values())) != 26: raise ValueError('Expected 26 Goal references')
    table = {}
    for cid, candidate in plan['candidates'].items():
        values = torch.cat([runner.load_tensor(WORK/'scores'/cid/f'half-{h:02d}.pt')['scores'] for h in range(len(videos))]).double().numpy()
        results = conf.evaluate_fixed(grouped, truth, values, sound, usable, shift, candidate, cplan['metrics']['local_tight_delta_seconds'])
        runner.atomic_json(WORK/'reports'/f'{cid}.json', {'candidate': cid, 'seed': candidate['seed'], 'results': results,
                                                          'thresholds_refitted': False, 'test_used': False})
        table[cid] = results
    aggregate = {}
    for name in MODELS:
        seed42 = runner.read_json(ROOT/summary['reports'][f'{name}-binary']['path'])['results']
        aggregate[name] = {}
        for mode in seed42:
            per = {'42': seed42[mode]['policies']['max_1_fp_per_match'], **{str(s): table[f'{name}-seed{s}'][mode]['policies']['max_1_fp_per_match'] for s in SEEDS}}
            ap = [seed42[mode]['local_tight_ap'], *[table[f'{name}-seed{s}'][mode]['local_tight_ap'] for s in SEEDS]]
            f1 = np.array([per[k]['f1'] for k in ('42', '43', '44')])
            aggregate[name][mode] = {'per_seed': {k: {x: v[x] for x in ('tp', 'fp', 'fn', 'f1')} for k, v in per.items()},
                                     'f1_mean': float(f1.mean()), 'f1_sample_std': float(f1.std(ddof=1)),
                                     'f1_seed43_44_mean': float(f1[1:].mean()), 'ap_mean': float(np.mean(ap))}
    runner.atomic_json(WORK/'summary.json', {'stage': plan['stage'], 'models': aggregate, 'support': 26,
                                             'device': device, 'minutes': (time.time()-started)/60,
                                             'thresholds_refitted': False, 'best_seed_selected': False, 'test_used': False})
    for name, modes in aggregate.items():
        for mode, row in modes.items():
            seeds = ', '.join(f"s{k} {v['f1']:.3f} ({v['tp']}/{v['fp']}/{v['fn']})" for k, v in row['per_seed'].items())
            print(f"{name:20s} {mode:17s} F1 {row['f1_mean']:.3f} ± {row['f1_sample_std']:.3f} | {seeds}")
    print(f'SAI-41C complete: {WORK/"summary.json"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__); action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--check', action='store_true'); action.add_argument('--run', action='store_true')
    parser.add_argument('--device', choices=('auto', 'cuda', 'cpu'), default='auto'); args = parser.parse_args()
    runner.torch = torch; torch.set_num_threads(4)
    for sub in ('', 'scores', 'reports'): (WORK/sub).mkdir(parents=True, exist_ok=True)
    with resume.patched_io():
        if args.check:
            plan = prepare(); runner.atomic_json(WORK/'plan.json', plan)
            for cid, c in plan['candidates'].items():
                print(cid, {m: (p['audio_weight'], round(p['thresholds']['max_1_fp_per_match'], 4), p['development_in_sample_counts']) for m, p in c['modes'].items()})
            print(f'SAI-41C CPU check passed (seed42 refit reproduced): {WORK/"plan.json"}'); return
        if not (WORK/'plan.json').exists(): raise ValueError('Run --check first')
        device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
        run(runner.read_json(WORK/'plan.json'), device)


if __name__ == '__main__': main()
