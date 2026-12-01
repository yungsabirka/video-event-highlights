"""CPU audit of SAI-40A checkpoints, metrics, training fit and timing errors.

Reads completed feature/spectrum caches only. No optimization, decoding or GPU.
Relaxed timing is diagnostic on the same selected predictions, never primary.
"""
import gc
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from sklearn.metrics import average_precision_score
import torch
from torch.nn import functional as F

import run_sai_multilabel as experiment
from video_event_highlights.evaluation.spotting import match_ranked


@torch.inference_mode()
def logits_for(model, data, batch=16):
    model.eval()
    return torch.cat([model(data[0][i:i+batch], data[1][i:i+batch]).cpu()
                      for i in range(0, len(data[2]), batch)])


def window_diagnostics(logits, labels):
    losses = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
    scores = logits.sigmoid()
    result = {}
    for j, label in enumerate(experiment.CLASSES):
        positive = labels[:, j].bool()
        result[label] = {'positive_windows': int(positive.sum()), 'windows': len(labels),
            'positive_fraction': float(positive.float().mean()), 'bce': float(losses[:, j].mean()),
            'positive_bce': float(losses[positive, j].mean()), 'negative_bce': float(losses[~positive, j].mean()),
            'balanced_bce': float((losses[positive, j].mean()+losses[~positive, j].mean())/2),
            'window_ap': float(average_precision_score(labels[:, j].numpy(), scores[:, j].numpy())),
            'mean_positive_score': float(scores[positive, j].mean()),
            'mean_negative_score': float(scores[~positive, j].mean())}
    return result


def timing_diagnostics(report, truth):
    selected = [row for fold in report['folds'].values() for row in fold['diagnostics']['selected']]
    result = {}
    for radius in (2500, 5000, 10000):
        _, matches = match_ranked(selected, truth, radius)
        tp = sum(m is not None for m in matches)
        fp, fn = len(selected)-tp, sum(map(len, truth.values()))-tp
        result[str(radius)] = {'tp': tp, 'fp': fp, 'fn': fn,
                              'f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.}
    primary = report['summary'][experiment.screening.PRIMARY]
    if any(result['2500'][k] != primary[k] for k in ('tp', 'fp', 'fn', 'f1')):
        raise ValueError('Selected diagnostics do not reproduce primary matching')
    return result


def main():
    runner, work = experiment.runner, experiment.WORK
    runner.torch = torch
    torch.set_num_threads(1)
    started = time.monotonic()
    if torch.cuda.is_initialized():
        raise ValueError('CPU audit must not initialize CUDA')
    context, plan = experiment.prepare()
    if plan != runner.read_json(work/'plan.json'):
        raise ValueError('SAI-40A protocol changed')
    identity = experiment.audio.baseline.extractors.identity(plan)
    summary = runner.read_json(work/'summary.json')
    ledger = runner.read_json(work/'budget-ledger.json')
    if (summary['identity'] != identity or not summary['all_five_trainings_complete']
            or summary['test_used'] or summary['confirmation_panel_used']
            or set(summary['stages']) != {'audio', *experiment.MODELS}):
        raise ValueError('Incomplete summary or changed experiment scope')
    if (ledger['budget_sha256'] != runner.digest(experiment.BUDGET)
            or not 0 < ledger['charged_seconds'] <= plan['budget']['runtime_cap_seconds']):
        raise ValueError('Invalid runtime ledger')
    audit = runner.read_json(work/'data-audit.json')
    preparation = runner.read_json(work/'preparation-verification.json')
    if (audit['protocol_sha256'] != runner.digest(work/'plan.json')
            or audit['preparation_verification_sha256'] != runner.digest(work/'preparation-verification.json')
            or preparation['protocol_sha256'] != runner.digest(work/'plan.json')
            or not audit['all_training_targets_independently_verified']):
        raise ValueError('Input audit/protocol changed')
    checks, reports, probabilities = {}, {}, {}
    source, bplan, _, _ = context['previous']
    for name in ('audio', *experiment.MODELS):
        folder = work/name
        report = runner.read_json(folder/'comparison.json')
        stage_id = experiment.audio.baseline.extractors.identity([identity, name])
        if (report['identity'] != stage_id or report['model'] != name or report['seed'] != 42
                or report['classes'] != list(experiment.CLASSES)
                or summary['stages'][name]['report_sha256'] != runner.digest(folder/'comparison.json')):
            raise ValueError('Wrong stage identity or manifest')
        for path, field in (('best.pt', 'weights_sha256'), ('assessment-scores.pt', 'scores_sha256')):
            if runner.digest(folder/path) != report[field]:
                raise ValueError('Checkpoint/probability artifact changed')
        best, last, scores = (runner.load_tensor(folder/p) for p in ('best.pt', 'last.pt', 'assessment-scores.pt'))
        if any(p['identity'] != stage_id for p in (best, last, scores)):
            raise ValueError('Wrong checkpoint identity')
        curve = [last['initial_validation_bce']]+[p['calibration_bce'] for p in last['history']]
        epoch = min(range(len(curve)), key=curve.__getitem__)
        if (not np.isfinite(curve).all() or epoch != best['epoch'] or epoch != last['best_epoch']
                or epoch != report['best_epoch'] or curve[epoch] != last['best_loss']
                or len(last['history']) != last['epoch']
                or last['initial_state_sha256'] != plan['initial_state_sha256'][name]):
            raise ValueError('Initial state or calibration epoch rule changed')
        if last['epoch'] < plan['budget']['max_epochs'] and last['epoch']-epoch < plan['budget']['patience']:
            raise ValueError('Training ended before its stopping criterion')
        if set(best['model']) != set(last['best']) or any(not torch.equal(v, last['best'][k]) for k, v in best['model'].items()):
            raise ValueError('Best checkpoint differs from recorded selected state')
        with experiment.combined.frozen_features_only(), patch.object(torch.cuda, 'empty_cache'):
            if name == 'audio':
                data = []
                for index in (0, 1):
                    x, usable, y = experiment.load_audio(context, index, experiment.combined.ReadOnly())
                    data.append((x[usable], torch.zeros(int(usable.sum()), 1, dtype=torch.bool), y[usable]))
                train, calibration = data
            else:
                train, calibration = experiment.previous.load_training(context['previous'], {'recipes': plan['recipes']}, name,
                                                                       experiment.combined.ReadOnly())
                train = (train[0], train[1], context['labels'][name])
                calibration = (calibration[0], calibration[1], context['validation_labels']['calibration'])
        model = experiment.make_head(name).eval()
        model.load_state_dict(best['model'], strict=True)
        cal_logits = logits_for(model, calibration)
        loss = float(F.binary_cross_entropy_with_logits(cal_logits, calibration[2]))
        if abs(loss-last['best_loss']) > 1e-6:
            raise ValueError('CPU calibration BCE does not reproduce selected model')
        diagnostics = {'calibration': window_diagnostics(cal_logits, calibration[2]),
                       'train': window_diagnostics(logits_for(model, train), train[2]),
                       'note': 'Window AP is not event AP. Train and calibration have different prevalence; do not interpret AP gaps alone as an architecture effect.'}
        del train, calibration, model, cal_logits
        if name == 'audio':
            del data, x, y
        gc.collect()
        values = scores['scores']
        experiment.valid_scores(values, plan['audit']['assessment']['windows'])
        if name == 'audio':
            if scores['usable'].shape != (len(values),) or scores['usable'].dtype != torch.bool:
                raise ValueError('Invalid audio availability')
            actual = experiment.audio_report(context, plan, values.double().numpy(), scores['usable'].numpy(), experiment.combined.ReadOnly())
            if summary['audio_only'] != report['results']:
                raise ValueError('Standalone audio summary changed')
        else:
            sound = probabilities['audio']
            actual = {label: experiment.evaluate_class(context, plan, name, j, values[:, j:j+1].double().numpy(),
                       sound['scores'][:, j:j+1].double().numpy(), sound['usable'].numpy(), experiment.combined.ReadOnly())
                       for j, label in enumerate(experiment.CLASSES)}
            if summary['models'][name]['classes'] != report['results']:
                raise ValueError('Per-class summary changed')
            if name == 'slowfast':
                halves = []
                for i, rows in enumerate(source[5]['validation_rows']['assessment'].values()):
                    half = runner.load_tensor(folder/f'assessment-half-{i:02}.pt')
                    if half['identity'] != stage_id:
                        raise ValueError('Wrong half-score identity')
                    experiment.valid_scores(half['scores'], len(rows)); halves.append(half['scores'])
                if not torch.equal(torch.cat(halves), values):
                    raise ValueError('SlowFast half-score composition differs')
        if actual != report['results']:
            raise ValueError('Per-class event reports do not reproduce exactly')
        checks[name] = {'best_epoch': epoch, 'epochs_trained': last['epoch'], 'calibration_bce': last['best_loss'],
            'cpu_calibration_bce': loss, 'absolute_bce_error': abs(loss-last['best_loss']),
            'weights_sha256': report['weights_sha256'], 'scores_sha256': report['scores_sha256'],
            'fit_diagnostics': diagnostics}
        reports[name], probabilities[name] = report, scores
        print(f'SAI-40A verified: {name}, {last["epoch"]} epochs, best{epoch}', flush=True)
    models, audio_only = {}, {}
    reference = runner.read_json(experiment.previous.WORK/'summary.json')['models']
    for name in experiment.MODELS:
        results = reports[name]['results']
        if summary['models'][name]['goal_binary_reference'] != reference[name]:
            raise ValueError('Goal binary controls changed')
        for field, metric in (('macro_f1', 'f1'), ('macro_local_tight_ap', 'ap')):
            for mode in experiment.screening.MODES:
                values = [results[c][mode]['summary'][experiment.screening.PRIMARY]['f1'] if metric == 'f1'
                          else results[c][mode]['local_tight_ap'] for c in experiment.CLASSES]
                if summary['models'][name][field][mode] != float(np.mean(values)):
                    raise ValueError('Macro statistics are incorrect')
        models[name] = {'classes': {}, 'macro_f1': summary['models'][name]['macro_f1'],
                        'macro_local_tight_ap': summary['models'][name]['macro_local_tight_ap'], 'goal_regression': {}}
        for label in experiment.CLASSES:
            support = sum(map(len, plan['truth']['assessment'][label].values()))
            modes = {}
            for mode, report in results[label].items():
                counts = report['summary'][experiment.screening.PRIMARY]
                if counts['tp']+counts['fn'] != support:
                    raise ValueError('Per-class event support changed')
                modes[mode] = {'metrics': counts, 'local_tight_ap': report['local_tight_ap'],
                    'max_f1_policy': report['summary']['max_f1'],
                    'relaxed_timing_same_primary_predictions': timing_diagnostics(report, plan['truth']['assessment'][label]),
                    'near_reference_duplicate_fp': report['duplicate_fp'], 'other_fp': report['other_fp']}
            models[name]['classes'][label] = modes
        for mode in experiment.screening.MODES:
            now = results['Goal'][mode]['summary'][experiment.screening.PRIMARY]['f1']
            old = reference[name][mode]
            models[name]['goal_regression'][mode] = {'joint_f1': now,
                'binary_selected42_f1': old['seed42_development_selected_reference']['f1'],
                'binary43_44_mean_f1': old['seed43_44_f1']['mean']}
        models[name]['goal_regression']['joint_video_frozen_goal_audio_f1'] = results['Goal']['video_plus_frozen_goal_audio']['summary'][experiment.screening.PRIMARY]['f1']
    for label, report in reports['audio']['results'].items():
        audio_only[label] = {'metrics': report['summary'][experiment.screening.PRIMARY], 'local_tight_ap': report['local_tight_ap']}
    used = sum(p.stat().st_size for p in work.rglob('*') if p.is_file())
    if used > plan['budget']['cache_cap_bytes']:
        raise ValueError('Artifact budget exceeded')
    runner.atomic_json(work/'analysis.json', {'phase': 'SAI40A_verified', 'identity': identity,
        'models': models, 'audio_only': audio_only, 'stages': checks,
        'charged_seconds': ledger['charged_seconds'], 'epochs_trained_total': sum(v['epochs_trained'] for v in checks.values()),
        'artifact_bytes_before_analysis': used, 'boundary_diagnostics': audit['boundary_diagnostics'],
        'interpretation': 'Four-class transfer is weak for Substitution/Shots. Joint Goal can remain strong with the old frozen Goal audio; multi-output count alone is not a demonstrated cause. Inspect fit and timing before bounded changes.',
        'next_step': 'SAI-40B: bounded error-driven comparison; do not drop classes or open test/confirmation yet',
        'test_used': False, 'confirmation_panel_used': False})
    if torch.cuda.is_initialized():
        raise ValueError('Verifier unexpectedly initialized CUDA')
    runner.atomic_json(work/'verification.json', {'identity': identity,
        'all_five_checkpoint_epoch_selections_verified': True, 'all_five_cpu_calibration_bce_verified': True,
        'all_40_event_reports_reproduced_exactly': True, 'macro_and_goal_reference_statistics_verified': True,
        'relaxed_timing_is_diagnostic_only': True, 'gpu_used': False, 'seconds': time.monotonic()-started,
        'verifier_sha256': runner.digest(Path(__file__)),
        'artifact_sha256': {p: runner.digest(work/p) for p in ('plan.json', 'summary.json', 'analysis.json', 'budget-ledger.json', 'data-audit.json', 'preparation-verification.json')},
        'stages': {name: {k: v for k, v in item.items() if k != 'fit_diagnostics'} for name, item in checks.items()}})
    print(f'SAI-40A verified: {work/"analysis.json"}', flush=True)


if __name__ == '__main__':
    main()
