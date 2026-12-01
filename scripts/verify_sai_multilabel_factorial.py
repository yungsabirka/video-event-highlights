"""CPU replay of SAI-40B checkpoints, four cells and factor contrasts."""
import gc
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

import run_sai_multilabel_factorial as experiment


def cell_metrics(results):
    modes = experiment.previous.screening.MODES
    primary = experiment.previous.screening.PRIMARY
    return {'classes': results,
            'macro_f1': {m: float(np.mean([results[c][m]['summary'][primary]['f1'] for c in experiment.CLASSES])) for m in modes},
            'macro_local_tight_ap': {m: float(np.mean([results[c][m]['local_tight_ap'] for c in experiment.CLASSES])) for m in modes}}


def check_reports(results, truth):
    for label, modes in results.items():
        support = sum(map(len, truth[label].values()))
        for report in modes.values():
            for counts in report['summary'].values():
                tp, fp, fn = (counts[k] for k in ('tp', 'fp', 'fn'))
                expected = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
                if tp+fn != support or expected != counts['f1']:
                    raise ValueError('Class support or F1 arithmetic changed')


def main():
    runner, work = experiment.runner, experiment.WORK
    runner.torch = torch
    torch.set_num_threads(1)
    started = time.monotonic()
    if torch.cuda.is_initialized():
        raise ValueError('CPU audit must not initialize CUDA')
    context, plan = experiment.prepare()
    if plan != runner.read_json(work/'plan.json'):
        raise ValueError('Frozen factorial protocol changed')
    identity = experiment.previous.audio.baseline.extractors.identity(plan)
    summary = runner.read_json(work/'summary.json')
    ledger = runner.read_json(work/'budget-ledger.json')
    prep = runner.read_json(work/'preparation-verification.json')
    if (summary['identity'] != identity or not summary['all_nine_new_trainings_complete']
            or len(summary['stages']) != 9 or any(summary[k] for k in ('best_cell_selected', 'test_used', 'confirmation_panel_used'))):
        raise ValueError('Incomplete experiment or changed selection/scope')
    if (prep['identity'] != identity or prep['protocol_sha256'] != runner.digest(work/'plan.json')
            or not prep['all_8192_labels_independently_verified'] or prep['gpu_used']):
        raise ValueError('Input preparation proof changed')
    if (ledger['budget_sha256'] != runner.digest(experiment.BUDGET)
            or not 0 < ledger['charged_seconds'] <= plan['budget']['runtime_cap_seconds']):
        raise ValueError('Invalid runtime ledger')
    ref = plan['reference_joint4096']
    if summary['control_joint4096_reused'] != ref or runner.digest(experiment.ROOT/ref['path']) != ref['sha256']:
        raise ValueError('Reused control changed')
    source = context['A']['previous'][0]
    prepared, _, _, _, h06, _, _, _ = source
    # All nine selected heads share the same frozen calibration features.
    with experiment.combined.frozen_features_only(), patch.object(torch.cuda, 'empty_cache'):
        cal = experiment.combined.data.base_data(prepared, h06, 'x3d', 1, experiment.combined.ReadOnly())
    calibration = (cal[0], cal[1], context['A']['validation_labels']['calibration'])
    sound = runner.load_tensor(experiment.ROOT/plan['audio_scores']['path'])
    truth = context['A_plan']['truth']['assessment']
    cells = {'joint4096': runner.read_json(experiment.ROOT/ref['path'])['results'],
             'joint8192': {}, 'binary4096': {}, 'binary8192': {}}
    checks, binary_states, binary_calibration = {}, {4096: {}, 8192: {}}, {4096: {}, 8192: {}}
    goal_state = None
    for spec in plan['stages']:
        folder = work/spec['id']
        path = folder/'comparison.json'
        sid = experiment.stage_identity(identity, spec)
        report = experiment.validate_report(folder, sid)
        entry = summary['stages'][spec['id']]
        if (entry['path'] != path.relative_to(experiment.ROOT).as_posix() or entry['sha256'] != runner.digest(path)
                or report['stage'] != spec):
            raise ValueError('Stage specification/manifest changed')
        best, last, payload = (runner.load_tensor(folder/p) for p in ('best.pt', 'last.pt', 'assessment-scores.pt'))
        if any(p['identity'] != sid for p in (best, last, payload)):
            raise ValueError('Wrong checkpoint identity')
        curve = [last['initial_validation_bce']]+[r['calibration_bce'] for r in last['history']]
        epoch = min(range(len(curve)), key=curve.__getitem__)
        index = spec['indices'][0] if spec['separate'] else None
        initial_key = experiment.SLUGS[index] if index is not None else 'joint'
        if (not np.isfinite(curve).all() or epoch != best['epoch'] or epoch != last['best_epoch']
                or epoch != report['best_epoch'] or curve[epoch] != last['best_loss']
                or last['epoch'] != len(last['history'])
                or last['initial_state_sha256'] != plan['initial_state_sha256'][initial_key]):
            raise ValueError('Initial state or epoch selection changed')
        if last['epoch'] < plan['budget']['max_epochs'] and last['epoch']-epoch < plan['budget']['patience']:
            raise ValueError('Training ended before its stopping rule')
        if set(best['model']) != set(last['best']) or any(not torch.equal(v, last['best'][k]) for k, v in best['model'].items()):
            raise ValueError('Best model differs from last selected state')
        model = experiment.make_head(index).eval()
        model.load_state_dict(best['model'], strict=True)
        subset = (calibration[0], calibration[1], calibration[2][:, spec['indices']])
        loss, cal_scores = experiment.base.predict(model, subset, plan['budget']['head_batch_size'], experiment.combined.ReadOnly())
        if abs(loss-last['best_loss']) > 1e-6:
            raise ValueError('CPU calibration BCE does not reproduce checkpoint')
        values = payload['scores']
        if (values.shape != (33107, len(spec['indices'])) or not torch.isfinite(values).all()
                or not ((values >= 0) & (values <= 1)).all()):
            raise ValueError('Invalid score matrix')
        actual = {experiment.CLASSES[j]: experiment.previous.evaluate_class(context['A'], context['A_plan'], 'x3d', j,
                  values[:, column:column+1].double().numpy(), sound['scores'][:, j:j+1].double().numpy(), sound['usable'].numpy(),
                  experiment.combined.ReadOnly()) for column, j in enumerate(spec['indices'])}
        if actual != report['results']:
            raise ValueError('Stage event reports do not reproduce exactly')
        check_reports(actual, truth)
        cell = f'{"binary" if spec["separate"] else "joint"}{spec["size"]}'
        cells[cell].update(actual)
        if spec['separate']:
            binary_states[spec['size']][index] = best['model']
            binary_calibration[spec['size']][index] = cal_scores
            if spec['size'] == 4096 and index == 0:
                goal_state = best['model']
        checks[spec['id']] = {'best_epoch': epoch, 'epochs_trained': last['epoch'],
            'optimizer_updates': last['epoch']*int(np.ceil(spec['size']/plan['budget']['head_batch_size'])),
            'calibration_bce': last['best_loss'], 'cpu_calibration_bce': loss,
            'absolute_bce_error': abs(loss-last['best_loss']),
            'weights_sha256': report['weights_sha256'], 'scores_sha256': report['scores_sha256'],
            'report_sha256': runner.digest(path)}
        del model
        gc.collect()
        print(f'SAI-40B verified: {spec["id"]}, {last["epoch"]} epochs, best{epoch}', flush=True)
    if set(summary['cells']) != set(cells):
        raise ValueError('All four cells are required')
    metrics = {name: cell_metrics(results) for name, results in cells.items()}
    if summary['cells'] != metrics:
        raise ValueError('Cell/macro statistics disagree with stage reports')
    deltas = {}
    for key, after, before in [('volume_joint', 'joint8192', 'joint4096'), ('volume_binary', 'binary8192', 'binary4096'),
                                ('separation4096', 'binary4096', 'joint4096'), ('separation8192', 'binary8192', 'joint8192')]:
        deltas[key] = {label: {mode: {
            'f1': cells[after][label][mode]['summary'][experiment.previous.screening.PRIMARY]['f1']-cells[before][label][mode]['summary'][experiment.previous.screening.PRIMARY]['f1'],
            'local_tight_ap': cells[after][label][mode]['local_tight_ap']-cells[before][label][mode]['local_tight_ap']}
            for mode in cells[after][label]} for label in experiment.CLASSES}
    if deltas != summary['deltas']:
        raise ValueError('Factor contrasts do not reproduce independently')
    # The independent Goal4096 arm should reproduce the old single-event recipe.
    old_path = experiment.ROOT/context['A_plan']['recipes']['x3d']['classification_seed42_weights']
    old = runner.load_tensor(old_path)['model']
    same = set(old) == set(goal_state) and all(torch.equal(old[k], goal_state[k]) for k in old)
    difference = max(float((old[k]-goal_state[k]).abs().max()) for k in old)
    frozen = context['A_plan']['recipes']['x3d']['modes']
    for mode, compare_to in [('video_only', 'video_only'), ('video_plus_frozen_goal_audio', 'video_plus_audio')]:
        actual = cells['binary4096']['Goal'][mode]
        if actual['summary'][experiment.previous.screening.PRIMARY] != frozen[compare_to]['metrics'] or actual['local_tight_ap'] != frozen[compare_to]['local_tight_ap']:
            raise ValueError('Binary Goal4096 does not reproduce the verified historical control')
    merge_checks = {}
    for size in (4096, 8192):
        merged = experiment.make_head().eval()
        state = merged.state_dict()
        for key in state:
            for j in range(4):
                state[key][j:j+1].copy_(binary_states[size][j][key])
        merged.load_state_dict(state, strict=True)
        merged_scores = experiment.base.predict(merged, calibration, 16, experiment.combined.ReadOnly())[1]
        expected = torch.cat([binary_calibration[size][j] for j in range(4)], 1)
        error = float((merged_scores-expected).abs().max())
        if error > 1e-6:
            raise ValueError('Independent linear heads cannot be merged as expected')
        merge_checks[str(size)] = {'calibration_windows': len(expected), 'max_abs_probability_difference': error,
                                   'merged_model_state_sha256': experiment.base.state_digest(merged)}
    used = sum(p.stat().st_size for p in work.rglob('*') if p.is_file())
    if used > plan['budget']['cache_cap_bytes']:
        raise ValueError('Artifact cap exceeded')
    runner.atomic_json(work/'analysis.json', {'phase': 'SAI40B_verified', 'identity': identity, 'cells': metrics,
        'factor_contrasts': deltas, 'stages': checks, 'charged_seconds': ledger['charged_seconds'],
        'epochs_trained_total': sum(v['epochs_trained'] for v in checks.values()), 'artifact_bytes_before_analysis': used,
        'historical_goal4096_control': {'exact_state_equal': same, 'max_abs_parameter_difference': difference,
                                        'video_and_frozen_audio_metrics_reproduced_exactly': True},
        'binary_merge_parity': merge_checks, 'best_cell_selected': False,
        'interpretation': 'More data clearly helps Corner on this development seed, but not all classes. Independent heads do not universally improve quality; Substitution/Shots remain weak. No automatic Goal-only fallback or independent test claim.',
        'next_step': 'Keep all results; decide bounded per-class postprocessing versus final Goal-only scope. No new extraction or broad training based only on these cells.',
        'test_used': False, 'confirmation_panel_used': False})
    if torch.cuda.is_initialized():
        raise ValueError('CPU verifier initialized CUDA')
    runner.atomic_json(work/'verification.json', {'identity': identity, 'all_nine_checkpoint_epoch_selections_verified': True,
        'all_nine_cpu_calibration_bce_verified': True, 'all_27_new_event_reports_reproduced_exactly': True,
        'all_four_cells_and_factor_contrasts_verified': True, 'historical_goal_control_verified': True,
        'binary_head_merge_parity_verified': True, 'gpu_used': False, 'seconds': time.monotonic()-started,
        'verifier_sha256': runner.digest(Path(__file__)),
        'artifact_sha256': {file: runner.digest(work/file) for file in ('plan.json', 'summary.json', 'analysis.json', 'budget-ledger.json', 'preparation-verification.json')},
        'stages': checks})
    print(f'SAI-40B verified: {work/"analysis.json"}', flush=True)


if __name__ == '__main__':
    main()
