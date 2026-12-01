"""CPU audit of the four-event external T-DEED reference and missed events."""
from pathlib import Path
import time

import numpy as np
import torch

import run_sai_tdeed_multilabel as experiment
from video_event_highlights.evaluation.spotting import match_ranked


def metrics(counts):
    tp, fp, fn = (counts[k] for k in ('tp', 'fp', 'fn'))
    return {**counts, 'f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
            'precision': tp/(tp+fp) if tp+fp else 0., 'recall': tp/(tp+fn) if tp+fn else 0.}


def diagnostics(predictions, result, truth, by_video):
    selected = [p for p in predictions if p['score'] >= result['video_only']['folds'][by_video[p['video']]][experiment.PRIMARY]['threshold']]
    ranked, matches = match_ranked(selected, truth, 2500)
    used = {m for m in matches if m is not None}
    errors = [abs(p['timestamp_ms']-truth[m[0]][m[1]]) for p, m in zip(ranked, matches) if m is not None]
    missed = []
    reasons = {'no_nms_candidate_within_2p5s': 0, 'candidate_below_threshold': 0, 'candidate_above_threshold_but_unmatched': 0}
    for video, points in truth.items():
        threshold = result['video_only']['folds'][by_video[video]][experiment.PRIMARY]['threshold']
        for index, point in enumerate(points):
            if (video, index) in used:
                continue
            nearby = [p for p in predictions if p['video'] == video and abs(p['timestamp_ms']-point) <= 2500]
            peak = max((p['score'] for p in nearby), default=None)
            reason = ('no_nms_candidate_within_2p5s' if peak is None else
                      'candidate_below_threshold' if peak < threshold else 'candidate_above_threshold_but_unmatched')
            reasons[reason] += 1
            missed.append({'video': video, 'timestamp_ms': point, 'nearest_candidate_score_within_2p5s': peak,
                           'threshold': threshold, 'reason': reason})
    timing = {}
    for radius in (2500, 5000, 10000):
        _, matched = match_ranked(selected, truth, radius)
        tp = sum(m is not None for m in matched)
        timing[str(radius)] = metrics({'tp': tp, 'fp': len(selected)-tp, 'fn': sum(map(len, truth.values()))-tp})
    if any(timing['2500'][k] != result['video_only']['totals'][experiment.PRIMARY][k] for k in ('tp', 'fp', 'fn')):
        raise ValueError('Selected predictions do not reproduce primary totals')
    zeros = [{'video': v, 'timestamp_ms': p, 'matched': (v, i) in used}
             for v, points in truth.items() for i, p in enumerate(points) if p == 0]
    return {'selected_events': len(selected), 'tp_mean_error_ms': float(np.mean(errors)) if errors else None,
            'tp_median_error_ms': float(np.median(errors)) if errors else None,
            'missed_events': missed, 'miss_reasons': reasons, 'zero_timestamp_references': zeros,
            'relaxed_timing_same_primary_predictions': timing}


def main():
    runner, work = experiment.runner, experiment.WORK
    runner.torch = torch; torch.set_num_threads(1)
    started = time.monotonic()
    if torch.cuda.is_initialized():
        raise ValueError('CPU audit must not initialize CUDA')
    plan = experiment.prepare()
    if plan != runner.read_json(work/'plan.json'):
        raise ValueError('Frozen C protocol changed')
    identity = experiment.source.probe.identity(plan)
    summary = runner.read_json(work/'summary.json')
    ledger = runner.read_json(work/'budget-ledger.json')
    if (summary['identity'] != identity or not summary['all_four_classes_complete'] or not summary['external_reference_only']
            or any(summary[k] for k in ('gpu_used', 'new_training', 'new_inference', 'test_used', 'confirmation_panel_used'))):
        raise ValueError('Incomplete report or changed reference scope')
    if (ledger['budget_sha256'] != runner.digest(experiment.BUDGET)
            or not 0 < ledger['charged_seconds'] <= plan['budget']['runtime_cap_seconds']):
        raise ValueError('Invalid C runtime ledger')
    prep = runner.read_json(work/'preparation-verification.json')
    if prep['protocol_sha256'] != runner.digest(work/'plan.json') or not prep['all_16_final_caches_validated']:
        raise ValueError('Preparation proof changed')
    payloads = {split: experiment.read_split(plan, split) for split in ('calibration', 'assessment')}
    by_video = {r['video_path']: r['match_id'] for r in plan['rows']['assessment']}
    classes = {}
    for label in experiment.CLASSES:
        entry = summary['files'][label]
        path = work/f'class-{plan["class_indices"][label]:02}.json'
        if entry['path'] != path.relative_to(experiment.ROOT).as_posix() or entry['sha256'] != runner.digest(path):
            raise ValueError('Per-class report manifest changed')
        report = runner.read_json(path)
        if report['class'] != label or report['identity'] != experiment.source.probe.identity([identity, label]):
            raise ValueError('Wrong class identity')
        candidates = {split: [p for payload in saved for p in experiment.predictions(payload, label,
                                 plan['class_indices'][label], plan['budget']['nms_ms'])] for split, saved in payloads.items()}
        truth = plan['truth']['assessment'][label]
        actual = experiment.compare(label, candidates['calibration'], candidates['assessment'],
                                    plan['truth']['calibration'][label], truth, by_video, plan['deltas'])
        if actual != report['results'] or actual != summary['classes'][label]['results']:
            raise ValueError('LOMO/AP/calibration-transfer reports do not reproduce exactly')
        if label == 'Goal' and actual != runner.read_json(experiment.source.WORK/'comparison.json')['results']:
            raise ValueError('Goal does not reproduce historical H10 report')
        primary = actual['video_only']['totals'][experiment.PRIMARY]
        computed = metrics(primary)
        if summary['classes'][label]['primary'] != {**primary, 'f1': computed['f1']}:
            raise ValueError('Per-class summary F1 is incorrect')
        if summary['classes'][label]['local_tight_ap'] != actual['video_only']['local_tight_ap']:
            raise ValueError('Per-class AP is incorrect')
        if primary['tp']+primary['fn'] != sum(map(len, truth.values())):
            raise ValueError('Class support changed')
        classes[label] = {'primary': computed, 'local_tight_ap': actual['video_only']['local_tight_ap'],
            'policies': {p: metrics(v) for p, v in actual['video_only']['totals'].items()},
            'calibration_transfer': {p: {'threshold': v['threshold'], **metrics(v['counts'])}
                                     for p, v in actual['calibration_transfer'].items()},
            'diagnostics': diagnostics(candidates['assessment'], actual, truth, by_video)}
        print(f'SAI-40C verified: {label}, F1 {computed["f1"]:.6f}', flush=True)
    macro = float(np.mean([c['primary']['f1'] for c in classes.values()]))
    ap = float(np.mean([c['local_tight_ap'] for c in classes.values()]))
    if summary['macro_f1'] != macro or summary['macro_local_tight_ap'] != ap:
        raise ValueError('Macro statistics are incorrect')
    used = sum(p.stat().st_size for p in work.rglob('*') if p.is_file())
    if used > plan['budget']['cache_cap_bytes']:
        raise ValueError('C artifact cap exceeded')
    runner.atomic_json(work/'analysis.json', {'phase': 'SAI40C_verified', 'identity': identity,
        'classes': classes, 'macro_f1': macro, 'macro_local_tight_ap': ap, 'charged_seconds': ledger['charged_seconds'],
        'artifact_bytes_before_analysis': used,
        'interpretation': 'Specialized T-DEED is strong for Goal/Substitution/Corner on this author-validation-overlapping panel. Four-event prediction is not inherently impossible at224p. Core frozen-feature gaps remain multi-factor; Shots is strongly operating-point dependent. No automatic model/scope replacement or independent-test claim.',
        'limitations': plan['limitations'], 'new_training': False, 'new_inference': False, 'gpu_used': False,
        'test_used': False, 'confirmation_panel_used': False})
    if torch.cuda.is_initialized():
        raise ValueError('Verifier initialized CUDA')
    runner.atomic_json(work/'verification.json', {'identity': identity, 'all_four_class_reports_reproduced_exactly': True,
        'all_calibration_transfer_reports_reproduced_exactly': True, 'historical_H10_Goal_reproduced_exactly': True,
        'macro_and_selected_event_diagnostics_verified': True, 'gpu_used': False, 'new_inference': False,
        'seconds': time.monotonic()-started, 'verifier_sha256': runner.digest(Path(__file__)),
        'artifact_sha256': {p: runner.digest(work/p) for p in ('plan.json', 'summary.json', 'analysis.json', 'budget-ledger.json', 'preparation-verification.json')},
        'class_report_sha256': {label: entry['sha256'] for label, entry in summary['files'].items()}})
    print(f'SAI-40C verified: {work/"analysis.json"}', flush=True)


if __name__ == '__main__':
    main()
