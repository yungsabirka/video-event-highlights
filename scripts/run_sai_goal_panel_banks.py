"""Frozen embedding banks + frozen Goal head scores for a whole new panel of matches.

Reuses the SAI-41B bank/audio/head code (run_sai_goal_confirmation.py, unchanged) with its
own run folder, plan and budget. No training, no threshold fitting, and no labels are
opened here: evaluation is a separate CPU step that runs only after every system is frozen.

Panels:
  test          reserved 12-match test panel (runs/sai-goal-test/plan.json, frozen 12 Nov 2026)
  confirmation  the 6 SAI-41B matches again (dev v2 since 2 Dec 2026): scores the extra heads there and
                re-scores the frozen heads as a reproduction check of the SAI-41B scores
  fresh         12 never-used SoccerNet valid matches (chosen 3 Dec 2026, after the test panel was opened) for the
                one-time evaluation of retrained heads + learned score fusion. Rule: two matches per league, minimum
                SHA-256 of JSON ["goal-fresh-panel", 42, match_id], excluding the 14 valid matches already used
                (6 development, 2 calibration, 6 confirmation). Labels and predictions do not select matches.
                --check writes experiments/manifests/quality-cycle/fresh-valid.json once (file mtimes recorded).

  python scripts/run_sai_goal_panel_banks.py --panel test --check
  python scripts/run_sai_goal_panel_banks.py --panel test --families resnet18,x3d_s --session-minutes 600
  python scripts/run_sai_goal_panel_banks.py --panel test --families slowfast_r50 --session-minutes 720
  python scripts/run_sai_goal_panel_banks.py --panel confirmation --families resnet18,x3d_s --session-minutes 240
  python scripts/run_sai_goal_panel_banks.py --panel fresh --check
  python scripts/run_sai_goal_panel_banks.py --panel fresh --families resnet18,x3d_s --session-minutes 600
  python scripts/run_sai_goal_panel_banks.py --panel fresh --families slowfast_r50 --session-minutes 720

Heads: the 12 frozen binary Goal heads (4 models x seeds 42/43/44) plus the extra heads below, trained in
SAI-38 on expanded8192 (twice the training windows of the same 300 train matches, 835 goal windows).

Ctrl+C once requests a pause at the next saved chunk; the same command resumes.

Decode gaps (decided 2 Dec 2026, before any test label was read): a few SoccerNet files have stretches
with no decodable frame. SAI-41B stopped on a missing central token. Here such windows are kept, never
removed: their indices are written to cache/gaps/<family>/half-XX.json, the heads still run on them
(missing tokens as zeros) so every score file stays complete, and the evaluation sets the video score
(and offset) of those windows to 0. Audio is untouched. A goal inside a gap therefore counts as a miss.
A half with more than 5% gap windows still stops the run.
"""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
from unittest.mock import patch

import torch

import resume_sai_goal_confirmation as resume
import run_sai_goal_confirmation as conf

probe, frozen, runner, ROOT = conf.probe, conf.frozen, conf.runner, conf.ROOT
FAMILIES = tuple(probe.DIMENSIONS)  # resnet18, x3d_s, slowfast_r50
MODELS = ('resnet-pooling', 'resnet-transformer', 'x3d', 'slowfast')
SEEDS_PLAN = ROOT/'runs/sai-goal-confirmation-seeds/plan.json'
BUDGET = ROOT/'configs/goal-panel-banks-budget.json'
PANELS = {
    'test': {'work': ROOT/'runs/sai-goal-test-panel', 'source': ROOT/'runs/sai-goal-test/plan.json', 'split': 'test'},
    'confirmation': {'work': ROOT/'runs/sai-goal-confirmation-rescore', 'source': ROOT/'runs/sai-goal-confirmation/plan.json', 'split': 'valid'},
    'fresh': {'work': ROOT/'runs/sai-goal-fresh-panel', 'source': ROOT/'experiments/manifests/quality-cycle/fresh-valid.json', 'split': 'valid'},
}
ALL_VIDEOS = ROOT/'experiments/manifests/soccernet-v1/videos.json'
FRESH_TAG, FRESH_SEED, FRESH_PER_LEAGUE = 'goal-fresh-panel', 42, 2
# Extra heads (SAI-38 expanded8192, seed 42). SHAs read 2 Dec 2026; the SAI-38 report SHA is checked against its summary.
EXTRA = {
    'resnet-pooling-x8192': ('resnet-pooling', 'd6838797cac028ce26f3c7458b91a440698cee539c824b7531db03f37aecb491', 'd590ed1fc92eb881c625566c4b27b0c31b304bcac4685e8d567ab85abdbc10bd'),
    'resnet-transformer-x8192': ('resnet-transformer', '159eb68bfac256e3c2f4c5cb053d293e4f0e78a404d94625757f9009262f4f2e', '03e841b2be10d3a5915d2dadac2774b98d13f30aef621269ed4e9a02c4393f0c'),
    'x3d-x8192': ('x3d', '67d37b94f5d7ed001c31571e6bb2d3af608cdb091a9049d5f86147ba1cfa59e7', '2768f86b26c300e6744e610ade3dbec6dccfafa395e3777dd842cc6d094874e1'),
}


def extra_heads():
    summary = runner.read_json(ROOT/'runs/sai-goal-data/summary.json')['completed']; out = {}
    for cid, (model, weights, scores) in EXTRA.items():
        folder = f'runs/sai-goal-data/{model}/expanded8192'
        if runner.digest(ROOT/folder/'comparison.json') != summary[f'{model}-expanded8192']['sha256']: raise ValueError(f'SAI-38 report changed: {cid}')
        out[cid] = {'model': model, 'lane': 'binary', 'seed': 42, 'recipe': 'expanded8192',
                    'weights': {'path': f'{folder}/best.pt', 'sha256': weights},
                    'development_scores': {'path': f'{folder}/assessment-scores.pt', 'sha256': scores}}
    return out
# Bank time per second of source video measured in SAI-41A (forecast only).
DEVICE = 'cuda'
RATE = {'resnet18': 951/32837.03, 'x3d_s': 4515/32837.03, 'slowfast_r50': 18516/32837.03}
GAP_LIMIT = 0.05


def gap_path(work, family, half): return work/'cache/gaps'/family/f'half-{half:02d}.json'


def gap_assemble(record):
    """conf.assemble without the central-token stop: records gap windows instead (see module docstring)."""
    def assemble(bank, usable, indices, family):
        mask = ~usable[indices]; flank = 8 if family == 'resnet18' else 1
        central = mask[:, flank:-flank].any(1)
        record['windows'] = central.nonzero().flatten().tolist()
        record['missing_tokens'] = int((~usable[1:]).sum())
        if central.float().mean() > GAP_LIMIT: raise ValueError(f'{len(record["windows"])} of {len(central)} windows in decode gaps: too many')
        for section in (slice(0, flank), slice(-flank, None)): mask[:, section] = mask[:, section].any(1, keepdim=True)
        features = bank[indices]; features[mask] = 0
        mask[central] = False  # gap windows: zero features, nothing masked, so every head stays finite; scored 0 later
        return features, mask
    return assemble


def read_gaps(work, family, half):
    path = gap_path(work, family, half)
    return runner.read_json(path) if path.exists() else None


def fresh_matches(used):
    """Fresh-panel rule (module docstring). Reads only the video list: no labels, no predictions."""
    halves = {}
    for v in runner.read_json(ALL_VIDEOS):
        if v['split'] == 'valid' and v['match_id'] not in used: halves.setdefault(v['match_id'], []).append(v)
    leagues = {}
    for match, items in halves.items():
        if sorted(v['half'] for v in items) != [1, 2]: continue
        key = hashlib.sha256(json.dumps([FRESH_TAG, FRESH_SEED, match]).encode()).hexdigest()
        leagues.setdefault(match.split('/')[0], []).append((key, match))
    if len(leagues) != 6: raise ValueError(f'Expected 6 leagues, found {sorted(leagues)}')
    picked = sorted(m for items in leagues.values() for _, m in sorted(items)[:FRESH_PER_LEAGUE])
    return picked, halves


def write_fresh(freeze):
    """Freeze the fresh manifest once; later runs verify it against the same rule."""
    used = used_matches(freeze); picked, halves = fresh_matches(used)
    path = PANELS['fresh']['source']; dataset = ROOT/freeze['dataset_root']
    if path.exists():
        saved = runner.read_json(path)
        if saved['matches'] != picked: raise ValueError('Fresh manifest no longer matches its selection rule')
        return
    videos = []
    for match in picked:
        for v in sorted(halves[match], key=lambda v: v['half']):
            videos.append({**v, 'source_mtime_ns': (dataset/v['video_path']).stat().st_mtime_ns})
    runner.frozen_json(path, {'schema_version': 1, 'split': 'valid', 'frozen_on': time.strftime('%Y-%m-%d'),
        'selection': f'{FRESH_PER_LEAGUE} matches per league, minimum SHA-256 of JSON [{FRESH_TAG}, {FRESH_SEED}, match_id]; '
                     f'exclude the {len(used)} previously used valid matches. Predictions and annotations do not select matches.',
        'seed': FRESH_SEED, 'excluded_matches': sorted(used), 'matches': picked, 'videos': videos,
        'source_seconds': sum(v['duration_ms'] for v in videos)/1000, 'labels_opened': False,
        'source_sha256': {ALL_VIDEOS.relative_to(ROOT).as_posix(): runner.digest(ALL_VIDEOS)}})
    print(f'Fresh panel manifest written (no labels read): {path}')


def panel_videos(name):
    source = runner.read_json(PANELS[name]['source'])
    videos = source['videos']
    if any(v['split'] != PANELS[name]['split'] for v in videos): raise ValueError('Panel split changed')
    return videos


def used_matches(freeze):
    """Every match already used for development, confirmation, calibration or the test panel."""
    used = set(freeze['development_matches'])
    used |= {v['match_id'] for v in freeze['confirmation_metadata']}
    manifest = runner.read_json(ROOT/freeze['confirmation_manifest']['path'])
    used |= set(manifest['excluded_matches'])
    return used


def heads(freeze):
    """All frozen binary Goal heads: seed42 (SAI-41 freeze) and seeds 43/44 (SAI-39C via SAI-41C plan)."""
    seeds = runner.read_json(SEEDS_PLAN)
    out = {}
    for name in MODELS:
        c = freeze['candidates'][f'{name}-binary']
        out[f'{name}-seed42'] = {'model': name, 'lane': 'binary', 'seed': 42, 'weights': c['weights']}
        for seed in (43, 44):
            c = seeds['candidates'][f'{name}-seed{seed}']
            out[f'{name}-seed{seed}'] = {'model': name, 'lane': 'binary', 'seed': seed, 'weights': c['weights']}
    for cid, c in extra_heads().items():
        out[cid] = {k: c[k] for k in ('model', 'lane', 'seed', 'weights')}
    for cid, c in out.items():
        if runner.digest(ROOT/c['weights']['path']) != c['weights']['sha256']: raise ValueError(f'Head weights changed: {cid}')
    return out


def prepare(name):
    freeze = probe.verify_freeze()
    if name == 'fresh': write_fresh(freeze)
    videos = panel_videos(name)
    matches = sorted({v['match_id'] for v in videos})
    if name in ('test', 'fresh') and (len(videos) != 24 or len(matches) != 12): raise ValueError(f'Expected a 12-match/24-half {name} panel')
    if name == 'fresh':
        tested = {v['match_id'] for v in panel_videos('test')}
        if tested & set(matches): raise ValueError('Fresh panel overlaps the test panel')
    if name in ('test', 'fresh'):
        overlap = used_matches(freeze) & set(matches)
        if overlap: raise ValueError(f'Panel overlaps earlier panels: {sorted(overlap)}')
    if name == 'confirmation':
        if len(videos) != 12 or set(matches) != {v['match_id'] for v in freeze['confirmation_metadata']}: raise ValueError('Expected the 6 SAI-41B matches')
    dataset = ROOT/freeze['dataset_root']
    windows, seconds, layouts = 0, 0., {f: 0 for f in FAMILIES}
    for video in videos:
        source = probe.bank_source.check_source(dataset, video)  # mtime check
        if source.stat().st_size != video['bytes']: raise ValueError(f'Video size changed: {source}')
        rows = frozen.metadata_rows(video); windows += len(rows); seconds += video['duration_ms']/1000
        for family in FAMILIES:
            config, _ = probe.bank_source.configs(family)
            layouts[family] += len(probe.bank_source.layout(rows, family, config)[0])
    budget = runner.read_json(BUDGET)
    candidates = heads(freeze)
    plan = {'stage': f'goal-panel-banks-{name}', 'panel': name, 'panel_source': PANELS[name]['source'].relative_to(ROOT).as_posix(),
            'panel_source_sha256': runner.digest(PANELS[name]['source']), 'videos': videos, 'matches': matches,
            'windows': windows, 'source_seconds': seconds, 'layouts': layouts, 'dataset_root': freeze['dataset_root'],
            'budget': budget, 'candidate_freeze_sha256': runner.digest(frozen.WORK/'plan.json'),
            'forecast_bank_hours': {f: round(seconds*RATE[f]/3600, 2) for f in FAMILIES},
            'labels_opened': False, 'training': False, 'thresholds_fitted': False,
            'provenance': {p.relative_to(ROOT).as_posix(): runner.digest(p) for p in
                           (Path(__file__), Path(conf.__file__), Path(resume.__file__), Path(probe.__file__), BUDGET, SEEDS_PLAN)}}
    return freeze, plan, candidates


def scored(work, cid, half, run_id):
    return conf.existing(work/'cache/scores'/cid/f'half-{half:02d}.pt', frozen.identity([run_id, cid, half])) is not None


def run(name, families, minutes):
    work = PANELS[name]['work']
    freeze, plan, candidates = prepare(name)
    saved = runner.read_json(work/'plan.json')
    if saved['videos'] != plan['videos'] or saved['budget'] != plan['budget']: raise ValueError('Panel plan changed since --check')
    run_id = frozen.identity({k: saved[k] for k in ('panel', 'videos', 'budget', 'candidate_freeze_sha256')})
    if str(torch.__version__) != freeze['environment']['torch']: raise ValueError(f"Use the frozen environment: torch {freeze['environment']['torch']}")
    if DEVICE == 'cuda' and not torch.cuda.is_available(): raise ValueError('CUDA GPU required')
    print(f'Device {torch.cuda.get_device_name() if DEVICE == "cuda" else DEVICE}; panel {name}: {len(plan["matches"])} matches, {len(plan["videos"])} halves, '
          f'{plan["windows"]} windows; {len(candidates)} heads', flush=True)
    spec = {'candidates': candidates, 'offset': freeze['offset'], 'audio': freeze['audio']}
    guard = conf.ArtifactBudget(plan['budget'], minutes, work=work, budget_file=BUDGET)
    total = len(plan['videos']); started = time.time()
    try:
        with patch.object(conf, 'WORK', work):
            for half, video in enumerate(plan['videos']):
                conf.half_audio(spec, plan, frozen.metadata_rows(video), half, guard, run_id, DEVICE)
            for family in families:
                for half, video in enumerate(plan['videos']):
                    guard.check(boundary=True)
                    if conf.half_done(spec, family, half, run_id) and read_gaps(work, family, half) is not None: continue
                    rows = frozen.metadata_rows(video); record = {}
                    with patch.object(conf, 'assemble', gap_assemble(record)):
                        x, mask = conf.half_features(spec, plan, rows, family, half, guard, run_id)
                    if len(x) != len(rows): raise ValueError('Window count changed')
                    runner.atomic_json(gap_path(work, family, half), {'identity': run_id, 'family': family, 'half': half,
                        'video': video['video_path'], 'windows': record['windows'], 'missing_tokens': record['missing_tokens']})
                    if record['windows']:
                        w = record['windows']
                        print(f'PANEL {name} {family}: half {half+1} has {len(w)} windows in a decode gap '
                              f'(window starts {rows[w[0]]["start_ms"]/1000:.0f}-{rows[w[-1]]["start_ms"]/1000:.0f} s); kept, scored 0 at evaluation', flush=True)
                    conf.half_heads(spec, plan, x, mask, family, half, guard, run_id, DEVICE)
                    del x, mask; gc.collect()
                    print(f'PANEL {name} {family}: half {half+1}/{total} complete ({(time.time()-started)/60:.1f} min this session)', flush=True)
            status = {f: sum(conf.half_done(spec, f, h, run_id) and read_gaps(work, f, h) is not None for h in range(total)) for f in FAMILIES}
        gaps = {f: {h: len(g['windows']) for h in range(total) if (g := read_gaps(work, f, h)) and g['windows']} for f in FAMILIES}
        runner.atomic_json(work/'status.json', {'identity': run_id, 'halves_done': status, 'halves': total,
                                                'heads': sorted(candidates), 'gap_windows': gaps, 'labels_opened': False})
        print(f'PANEL {name} status (halves done per family): {status}', flush=True)
        if all(v == total for v in status.values()): print(f'PANEL {name} complete: {work/"status.json"}', flush=True)
    except runner.StopRun as error:
        print(f'{error}. Run the same command again to continue.', flush=True)
    finally:
        guard.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', choices=tuple(PANELS), required=True)
    parser.add_argument('--check', action='store_true', help='CPU only: verify videos, heads and write the panel plan')
    parser.add_argument('--families', default=','.join(FAMILIES))
    parser.add_argument('--session-minutes', type=float)
    args = parser.parse_args()
    families = [f for f in args.families.split(',') if f]
    if any(f not in FAMILIES for f in families): parser.error(f'families must be among {FAMILIES}')
    if not args.check and (args.session_minutes is None or not math.isfinite(args.session_minutes) or args.session_minutes <= 0):
        parser.error('Specify positive --session-minutes')
    runner.torch = torch; torch.set_num_threads(1)
    work = PANELS[args.panel]['work']; work.mkdir(parents=True, exist_ok=True)
    with resume.patched_io(), runner.locked_session(work, True):
        if args.check:
            _, plan, candidates = prepare(args.panel)
            runner.frozen_json(work/'plan.json', plan)
            free = shutil.disk_usage(work).free/2**30
            print(f'Panel {args.panel}: {len(plan["matches"])} matches, {len(plan["videos"])} halves, {plan["windows"]} windows, '
                  f'{plan["source_seconds"]/3600:.2f} h of video; {len(candidates)} frozen heads; free disk {free:.0f} GiB')
            print('Forecast bank hours (SAI-41A rates, excludes audio/heads/I-O):', plan['forecast_bank_hours'])
            print(f'CPU check passed, no labels opened: {work/"plan.json"}')
            return
        run(args.panel, families, args.session_minutes)


if __name__ == '__main__': main()
