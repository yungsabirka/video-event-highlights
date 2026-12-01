"""SAI-40C: CPU-only four-event evaluation of completed H10 T-DEED scores.

No model construction, inference, video decoding, downloads or training.
This external specialist is an author-validation-overlapping reference.
"""
import argparse
from contextlib import ExitStack
import math
from pathlib import Path

import numpy as np
import torch

import run_sai19 as runner
import run_sai_tdeed_development as source
from evaluate_quality_threshold_transfer import fit, evaluate
from evaluate_sai19_validation_postprocessing import summarize
from video_event_highlights.inference.temporal_suppression import suppress

ROOT = source.ROOT
WORK = ROOT/'runs/sai-tdeed-multilabel'
BUDGET = ROOT/'configs/tdeed-multilabel-budget.json'
CLASSES = ('Goal', 'Substitution', 'Corner', 'Shots on target')
PRIMARY = 'max_1_fp_per_match'


class ArtifactBudget(runner.Budget):
    def check(self, boundary=False):
        super().check(boundary=boundary)
        if boundary and sum(p.stat().st_size for p in self.work.rglob('*') if p.is_file()) > self.cache_cap:
            raise runner.StopRun('SAI-40C report/artifact disk limit reached')


def class_mapping(names):
    if len(names) != 18 or len(set(names)) != 18 or names[0] != 'Background' or names[3] != 'Goal':
        raise ValueError('Unexpected official T-DEED output vocabulary')
    try:
        return {label: names.index(label) for label in CLASSES}
    except ValueError as error:
        raise ValueError('Required event missing from source vocabulary') from error


def validate_payload(payload, row, identity):
    scores, times = payload['scores'], payload['actual_ms']
    if (payload['identity'] != identity or payload['video'] != row['video_path']
            or scores.shape != (row['samples'], 18) or times.shape != (row['samples'],)
            or not torch.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all()
            or not torch.isfinite(times).all() or not (torch.diff(times) > 0).all()
            or times[0] < 0 or times[-1] > row['duration_ms'] or not (payload['support'] > 0).all()):
        raise ValueError('Invalid verified T-DEED final-score matrix')


def predictions(payload, label, index, radius, check=None):
    times = payload['actual_ms'].numpy()
    scores = payload['scores'][:, index].numpy()
    return [{'class': label, 'video': payload['video'], 'timestamp_ms': float(times[i]), 'score': score}
            for i, score in suppress(times, scores, radius, check=check)]


def compare(label, calibration, development, cal_truth, truth, by_video, deltas):
    matches = sorted(set(by_video.values()))
    if len(matches) != 6:
        raise ValueError('Use exactly the existing six development matches')
    folds = {}
    for match in matches:
        fitting = [p for p in development if by_video[p['video']] != match]
        held = [p for p in development if by_video[p['video']] == match]
        fit_truth = {v: t for v, t in truth.items() if by_video[v] != match}
        held_truth = {v: t for v, t in truth.items() if by_video[v] == match}
        thresholds = fit(fitting, fit_truth, len(matches)-1)
        folds[match] = {key: {'threshold': value, **evaluate(held, held_truth, value)} for key, value in thresholds.items()}
    totals = {policy: {k: sum(fold[policy][k] for fold in folds.values()) for k in ('tp', 'fp', 'fn')}
              for policy in next(iter(folds.values()))}
    ap = summarize({label: development}, {label: truth}, {label: 2.}, deltas, by_video)['local_tight_average_map']
    thresholds = {**fit(calibration, cal_truth, 2), 'fixed_0_5': .5}
    transfer = {key: {'threshold': value, 'counts': evaluate(development, truth, value),
                     'summary': summarize({label: development}, {label: truth}, {label: value}, deltas, by_video)}
                for key, value in thresholds.items()}
    return {'video_only': {'totals': totals, 'folds': folds, 'local_tight_ap': ap}, 'calibration_transfer': transfer}


def prepare():
    bwork = ROOT/'runs/sai-multilabel-factorial'
    proof = runner.read_json(bwork/'verification.json')
    if not proof['all_four_cells_and_factor_contrasts_verified'] or not proof['all_27_new_event_reports_reproduced_exactly']:
        raise ValueError('Verify SAI-40B first')
    for file, sha in proof['artifact_sha256'].items():
        if runner.digest(bwork/file) != sha:
            raise ValueError('Verified B artifact changed')
    bplan = runner.read_json(bwork/'plan.json')
    aplan_path = ROOT/'runs/sai-multilabel/plan.json'
    if runner.digest(aplan_path) != bplan['provenance'][aplan_path.relative_to(ROOT).as_posix()]:
        raise ValueError('Four-class annotation protocol changed')
    annotations = runner.read_json(aplan_path)
    hproof = runner.read_json(source.WORK/'verification.json')
    if not hproof['all_16_half_scores_reconstructed_exactly'] or not hproof['all_event_reports_reproduced_exactly']:
        raise ValueError('Verify completed H10 full-score caches first')
    for file, sha in hproof['artifact_sha256'].items():
        if runner.digest(source.WORK/file) != sha:
            raise ValueError('Verified H10 artifact changed')
    hplan = runner.read_json(source.WORK/'plan.json')
    report = runner.read_json(source.WORK/'comparison.json')
    verified = source.runtime.verified_preparation()  # Metadata/hash checks only; never build_cpu_model.
    if verified[-1] != hplan['preparation'] or report['identity'] != source.probe.identity(hplan):
        raise ValueError('External source/class preparation changed')
    mapping = class_mapping(verified[1]['class_names'])
    budget = runner.read_json(BUDGET)
    if budget['nms_ms'] != hplan['budget']['nms_ms'] or budget['smooth_radius'] != 0:
        raise ValueError('Keep native H10 no-smoothing/NMS contract')
    for split in ('calibration', 'assessment'):
        if {r['video_path'] for r in hplan['rows'][split]} != set(annotations['half_order'][split]):
            raise ValueError('Reference and core validation panels differ')
        if hplan['truth'][split] != annotations['truth'][split]['Goal']:
            raise ValueError('Goal reference annotations differ')
    files = report['score_files']
    if len(files) != 16 or len({f['path'] for f in files}) != 16:
        raise ValueError('Exactly sixteen final-score caches required')
    for f in files:
        if runner.digest(ROOT/f['path']) != f['sha256']:
            raise ValueError('Verified final-score cache changed')
    paths = [Path(__file__), BUDGET, ROOT/'tests/test_tdeed_multilabel.py',
             bwork/'verification.json', bwork/'plan.json', bwork/'summary.json', aplan_path,
             source.WORK/'plan.json', source.WORK/'comparison.json', source.WORK/'verification.json',
             source.runtime.preparation.WORK/'big-cpu-check.json',
             ROOT/'scripts/run_sai_tdeed_development.py', ROOT/'scripts/tdeed_reference_runtime.py',
             ROOT/'scripts/evaluate_quality_threshold_transfer.py', ROOT/'scripts/evaluate_sai19_validation_postprocessing.py',
             ROOT/'src/video_event_highlights/inference/temporal_suppression.py', ROOT/'src/video_event_highlights/evaluation/spotting.py']
    plan = {'stage': 'SAI-40C', 'classes': list(CLASSES), 'class_indices': mapping, 'budget': budget,
        'h10_identity': report['identity'], 'rows': hplan['rows'], 'truth': annotations['truth'], 'deltas': hplan['deltas'],
        'score_files': files, 'source_preparation': verified[-1],
        'evaluation': 'Native actual-PTS480ms grid; no smoothing; hard NMS4s; class-wise LOMO thresholds on other5. Additional thresholds fit only on2calibration matches and transferred unchanged. Same canonical four-event truth and +/-2.5s primary.',
        'limitations': 'External football-specialized pretrained T-DEED has different architecture/data/training budget/native grid. These matches overlap author-validation checkpoint selection. Not an independent test, not an architecture-matched comparison or a replacement of four core models.',
        'new_training': False, 'new_inference': False, 'video_decoding': False, 'gpu_used': False,
        'test_used': False, 'confirmation_panel_used': False,
        'provenance': {p.relative_to(ROOT).as_posix(): runner.digest(p) for p in paths}}
    return plan


def read_split(plan, split):
    values = []
    for i, row in enumerate(plan['rows'][split]):
        path = source.WORK/'cache'/split/f'{i:02}'/'scores.pt'
        payload = runner.load_tensor(path)
        validate_payload(payload, row, plan['h10_identity'])
        values.append(payload)
    return values


def check(plan):
    counts = {split: sum(len(p['scores']) for p in read_split(plan, split)) for split in ('calibration', 'assessment')}
    first = read_split(plan, 'assessment')[0]
    actual = predictions(first, 'Goal', plan['class_indices']['Goal'], plan['budget']['nms_ms'])
    old_plan = runner.read_json(source.WORK/'plan.json')
    old_plan['rows']['assessment'] = old_plan['rows']['assessment'][:1]
    expected = source.candidates(old_plan, 'assessment')
    if actual != expected:
        raise ValueError('Goal candidate adapter differs from verified H10')
    if torch.cuda.is_initialized():
        raise ValueError('CPU preparation initialized CUDA')
    runner.atomic_json(WORK/'preparation-verification.json', {'protocol_sha256': runner.digest(WORK/'plan.json'),
        'all_16_final_caches_validated': True, 'class_indices': plan['class_indices'], 'sample_counts': counts,
        'real_first_half_goal_candidate_parity': True, 'gpu_used': False, 'model_built': False,
        'training_executed': False, 'inference_executed': False})


def run(plan, guard, identity):
    by_video = {r['video_path']: r['match_id'] for r in plan['rows']['assessment']}
    for label in CLASSES:
        guard.check(boundary=True)
        path = WORK/f'class-{plan["class_indices"][label]:02}.json'
        sid = source.probe.identity([identity, label])
        if path.exists():
            if runner.read_json(path)['identity'] != sid:
                raise ValueError('Wrong completed class report identity')
            continue
        predictions_by_split = {}
        for split in ('calibration', 'assessment'):
            predictions_by_split[split] = []
            for payload in read_split(plan, split):
                guard.check()
                predictions_by_split[split].extend(predictions(payload, label, plan['class_indices'][label],
                                                               plan['budget']['nms_ms'], guard.check))
        result = compare(label, predictions_by_split['calibration'], predictions_by_split['assessment'],
                         plan['truth']['calibration'][label], plan['truth']['assessment'][label], by_video, plan['deltas'])
        if label == 'Goal' and result != runner.read_json(source.WORK/'comparison.json')['results']:
            raise ValueError('Goal metrics must reproduce H10 exactly before evaluating other classes')
        runner.atomic_json(path, {'identity': sid, 'class': label, 'results': result})
        print(f'SAI-40C class complete: {label}', flush=True)
    classes, files = {}, {}
    for label in CLASSES:
        path = WORK/f'class-{plan["class_indices"][label]:02}.json'
        report = runner.read_json(path)
        counts = report['results']['video_only']['totals'][PRIMARY]
        tp, fp, fn = (counts[k] for k in ('tp', 'fp', 'fn'))
        classes[label] = {'results': report['results'], 'primary': {**counts, 'f1': 2*tp/(2*tp+fp+fn) if tp else 0.},
                          'local_tight_ap': report['results']['video_only']['local_tight_ap']}
        files[label] = {'path': path.relative_to(ROOT).as_posix(), 'sha256': runner.digest(path)}
    if torch.cuda.is_initialized():
        raise ValueError('CPU evaluation initialized CUDA')
    runner.atomic_json(WORK/'summary.json', {'identity': identity, 'classes': classes, 'files': files,
        'macro_f1': float(np.mean([r['primary']['f1'] for r in classes.values()])),
        'macro_local_tight_ap': float(np.mean([r['local_tight_ap'] for r in classes.values()])),
        'all_four_classes_complete': True, 'external_reference_only': True,
        'limitations': plan['limitations'], 'gpu_used': False, 'new_training': False, 'new_inference': False,
        'test_used': False, 'confirmation_panel_used': False})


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
    plan = prepare(); WORK.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for work, resume in ((source.WORK, False), (ROOT/'runs/sai-multilabel-factorial', False), (WORK, args.resume)):
            stack.enter_context(runner.locked_session(work, resume))
        runner.frozen_json(WORK/'plan.json', plan)
        if args.check:
            check(plan); print(f'SAI-40C CPU preparation complete: {WORK/"preparation-verification.json"}'); return
        if args.prepare:
            print(f'SAI-40C prepared: {WORK/"plan.json"}'); return
        guard = ArtifactBudget(plan['budget'], args.session_minutes, work=WORK, budget_file=BUDGET)
        try:
            run(plan, guard, source.probe.identity(plan))
            print(f'SAI-40C complete: {WORK/"summary.json"}', flush=True)
        except runner.StopRun as error:
            print(str(error), flush=True)
        finally:
            guard.close()


if __name__ == '__main__':
    main()
