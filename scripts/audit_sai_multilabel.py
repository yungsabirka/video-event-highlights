"""Independent CPU metadata checks for SAI-40A labels and cached row order."""
from pathlib import Path

import torch

import run_sai_multilabel as experiment


def key(row):
    return tuple(row[k] for k in ('video_path', 'start_ms', 'end_ms', 'duration_ms', 'source_mtime_ns'))


def main():
    runner = experiment.runner
    runner.torch = torch
    torch.set_num_threads(1)
    context, plan = experiment.prepare()
    if plan != runner.read_json(experiment.WORK/'plan.json'):
        raise ValueError('SAI-40A protocol changed')
    preparation = runner.read_json(experiment.WORK/'preparation-verification.json')
    if preparation['protocol_sha256'] != runner.digest(experiment.WORK/'plan.json') or preparation['gpu_used']:
        raise ValueError('Real CPU inputs must be verified first')
    source = context['previous'][0]
    prepared, _, _, _, h06, h07, mining, _ = source
    families = ('resnet18', 'x3d_s', 'slowfast_r50')
    order_checks = {}
    for family in families:
        parts = experiment.base.context32.parts_for(prepared, family)
        for index, split in enumerate(experiment.SPLITS):
            actual = [row for block in parts[index][2] for row in block]
            expected = h06['samples']['base4096'] if index == 0 else [
                row for half in h07['validation_rows'][split].values() for row in half]
            if [key(r) for r in actual] != [key(r) for r in expected]:
                raise ValueError(f'Cached row order differs for {family}/{split}')
            order_checks[f'{family}/{split}'] = len(actual)
    # Direct loop oracle, independently of vectorized search/distance code.
    independent_counts = {}
    for name, rows in context['rows'].items():
        oracle = []
        for row in rows:
            center = (row['start_ms']+row['end_ms'])/2
            events = context['events'][row['video_path']]
            oracle.append([float(any(e['head'] == 'action' and e['label'] == c
                           and abs(e['position_ms']-center) <= 2500 for e in events)) for c in experiment.CLASSES])
        values = torch.tensor(oracle)
        if not torch.equal(values, context['labels'][name]):
            raise ValueError('Four-label training targets disagree with independent annotation loop')
        independent_counts[name] = values.sum(0).tolist()
    boundary = {}
    for split in experiment.SPLITS[1:]:
        boundary[split] = {}
        grouped = h07['validation_rows'][split]
        for label in experiment.CLASSES:
            missing = []
            for video, points in plan['truth'][split][label].items():
                centers = [(r['start_ms']+r['end_ms'])/2 for r in grouped[video]]
                for timestamp in points:
                    distance = min(abs(timestamp-center) for center in centers)
                    if distance > 2500:
                        missing.append({'video': video, 'timestamp_ms': timestamp, 'nearest_center_error_ms': distance})
            support = sum(map(len, plan['truth'][split][label].values()))
            boundary[split][label] = {'support': support, 'unreachable_center_targets': missing,
                'center_grid_recall_upper_bound_before_nms': (support-len(missing))/support,
                'policy': 'Keep all references in primary metrics; this is a grid diagnostic, not an exclusion rule.'}
    if torch.cuda.is_initialized():
        raise ValueError('Metadata audit initialized CUDA')
    runner.atomic_json(experiment.WORK/'data-audit.json', {
        'protocol_sha256': runner.digest(experiment.WORK/'plan.json'),
        'preparation_verification_sha256': runner.digest(experiment.WORK/'preparation-verification.json'),
        'auditor_sha256': runner.digest(Path(__file__)), 'cached_row_orders_verified': order_checks,
        'all_training_targets_independently_verified': True, 'train_positives': independent_counts,
        'boundary_diagnostics': boundary, 'gpu_used': False, 'test_used': False, 'confirmation_panel_used': False})
    print(f'SAI-40A data audit complete: {experiment.WORK/"data-audit.json"}')


if __name__ == '__main__':
    main()
