"""Independent CPU audit of completed SAI-40E checkpoints and calibration scores."""
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from sklearn.metrics import average_precision_score

import run_sai_x3d_adaptation_pilot as e


def main():
    runner, work = e.runner, e.WORK
    runner.torch = torch; torch.set_num_threads(1); started = time.monotonic()
    plan = runner.read_json(work/'plan.json'); e.validate_plan(plan)
    run_id = e.identity(plan)
    prep = runner.read_json(work/'preparation-verification.json')
    if prep['protocol_sha256'] != runner.digest(work/'plan.json'): raise ValueError('Preparation protocol changed')
    manifest = runner.read_json(work/'cache-manifest.json')
    expected = {e.cache_path(split, i).relative_to(work).as_posix()
                for split, items in plan['panels'].items() for i in range(len(items))}
    if manifest['identity'] != run_id or set(manifest['files']) != expected: raise ValueError('Incomplete prefix manifest')
    for file, sha in manifest['files'].items():
        if runner.digest(work/file) != sha: raise ValueError('Prefix map changed')
    summary = runner.read_json(work/'summary.json')
    if summary['identity'] != run_id or any(summary[k] for k in ('full_event_quality_measured', 'test_used', 'confirmation_panel_used')):
        raise ValueError('Wrong summary scope')
    ledger = runner.read_json(work/'budget-ledger.json')
    if ledger['budget_sha256'] != runner.digest(e.BUDGET) or not 0 < ledger['charged_seconds'] <= plan['budget']['runtime_cap_seconds']:
        raise ValueError('Invalid budget ledger')
    labels = torch.tensor([x['labels'] for x in plan['panels']['calibration']])
    reports, evidence, states, scores = {}, {}, {}, {}
    with patch.object(torch.cuda, 'is_available', return_value=False):
        e.seed_everything(plan['budget']['seed'])
        model = e.make_model(plan, True)
    initial = e.cpu_state(model)
    if e.parent.base.state_digest(model) != plan['initial_model_sha256']: raise ValueError('Warm-start changed')
    files = ['plan.json','preparation-verification.json','cache-manifest.json','summary.json','budget-ledger.json']
    for name, adapt in [('frozen',False),('adapt_suffix',True)]:
        folder = work/name; report = runner.read_json(folder/'report.json')
        sid = e.identity([run_id, name, runner.digest(work/'cache-manifest.json')])
        if report != summary['cases'][name] or report['identity'] != sid or report['adapt_suffix'] != adapt:
            raise ValueError('Wrong paired report identity')
        for file, field in [('best.pt','weights_sha256'),('calibration-scores.pt','scores_sha256')]:
            if runner.digest(folder/file) != report[field]: raise ValueError('Saved arm artifact changed')
        last = runner.load_tensor(folder/'checkpoint.pt'); best = runner.load_tensor(folder/'best.pt')
        saved = runner.load_tensor(folder/'calibration-scores.pt')
        if any(x['identity'] != sid for x in (last,best,saved)): raise ValueError('Checkpoint identity changed')
        history = report['history']; losses = [x['bce'] for x in history]
        selected = min(range(len(losses)), key=lambda i: losses[i])
        if (selected != report['best_epoch'] or selected != last['best_epoch'] or selected != best['epoch'] or
                len(history) != report['epochs_completed']+1 or last['epoch'] != report['epochs_completed'] or
                last['history'] != history or last['best_bce'] != losses[selected] or
                (last['epoch'] < plan['budget']['max_epochs'] and last['stale'] < plan['budget']['patience'])):
            raise ValueError('Epoch selection/stopping not reproduced')
        if any(not torch.equal(best['model'][n],v) for n,v in last['best_model'].items()): raise ValueError('Exported best state changed')
        if selected == 0 and any(not torch.equal(best['model'][n],v) for n,v in initial.items()): raise ValueError('Epoch0 is not original warm-start')
        suffix_changed = any(not torch.equal(last['model'][n], v) for n,v in initial.items() if n.startswith('suffix.0.') and n in dict(model.named_parameters()))
        if suffix_changed != adapt or report['suffix_updated_during_training'] != adapt: raise ValueError('Suffix update mismatch')
        frozen_names = [n for n,_ in model.named_parameters() if n.startswith('suffix.') and (not adapt or not n.startswith('suffix.0.'))]
        buffer_names = [n for n,_ in model.named_buffers() if n.startswith('suffix.')]
        if any(not torch.equal(last['model'][n], initial[n]) for n in frozen_names+buffer_names): raise ValueError('Frozen weights/BN buffers changed')
        if not report['frozen_parameters_unchanged'] or not report['bn_buffers_unchanged']: raise ValueError('Missing frozen assertions')
        if any(e.probe.ALLOWED_WARNING not in m for m in report['backward_warnings']): raise ValueError('Unexpected backward warning')
        expected_steps = last['epoch']*((len(plan['panels']['train'])+plan['budget']['effective_batch_size']-1)//plan['budget']['effective_batch_size'])
        if any(int(v['step']) != expected_steps for v in last['optimizer']['state'].values()): raise ValueError('Adam step count mismatch')
        values = saved['logits']
        if values.shape != labels.shape or not torch.isfinite(values).all(): raise ValueError('Invalid calibration scores')
        measured = {'bce':float(nn.functional.binary_cross_entropy_with_logits(values,labels)),
            'window_AP':[float(average_precision_score(labels[:,c],values.sigmoid()[:,c])) for c in range(4)],
            'positive_windows':labels.sum(0).tolist()}
        if measured != report['selected_calibration'] or measured != history[selected]: raise ValueError('Saved logits do not reproduce selected metrics')
        reports[name] = report; states[name] = best['model']; scores[name] = values
        evidence[name] = {'best_epoch':selected,'epochs_completed':last['epoch'],'optimizer_steps':expected_steps,
            'last_suffix_changed':suffix_changed,'frozen_parameters_and_BN_verified':True,
            'selected_metrics_reproduced_exactly':True,'selected_window_AP':measured['window_AP'],
            'completion_session_seconds':report['completion_session_seconds'],
            'completion_session_peak_allocated_MiB':report['completion_session_peak_cuda_allocated_bytes']/2**20}
        files.extend(f'{name}/{f}' for f in ('report.json','checkpoint.pt','best.pt','calibration-scores.pt'))
    same_weights = all(torch.equal(states['frozen'][n],v) for n,v in states['adapt_suffix'].items())
    same_scores = torch.equal(scores['frozen'],scores['adapt_suffix'])
    # Re-evaluate ALL128 real calibration prefix maps on CPU; one pass suffices for identical models.
    cpu_errors = {}
    for name in ('frozen', 'adapt_suffix'):
        if name == 'adapt_suffix' and same_weights:
            cpu_errors[name] = cpu_errors['frozen']; continue
        model.load_state_dict(states[name],strict=True)
        _, values = e.evaluation(model,plan,run_id,e.ReadOnly(),'cpu')
        cpu_errors[name] = float((values-scores[name]).abs().max())
        if cpu_errors[name] > 1e-4: raise ValueError('Full CPU checkpoint forward differs from saved GPU scores')
    gate = e.screen(reports,plan['budget'])
    if gate != summary['screen']: raise ValueError('Predeclared gate not reproduced')
    if torch.cuda.is_initialized(): raise ValueError('Audit initialized CUDA')
    analysis = {'active_seconds':ledger['charged_seconds'],'cases':evidence,'screen':gate,
        'selected_weights_identical_between_arms':same_weights,'selected_scores_identical_between_arms':same_scores,
        'cpu_full_calibration_forward_max_abs_error':cpu_errors,
        'interpretation':'Both selected epoch0 by fixed BCE; trained epochs did not improve selection loss. No accepted adaptation gain. Small selected-window result is not full-match F1, and cannot prove broader fine-tuning ineffective.',
        'next_step':'Do not launch gated full-event adaptation evaluation. Under agreed bounded-cycle fallback, focus main product on Goal; retain four-class negative results and external reference. Final Goal candidate/independent confirmation remain pending.'}
    runner.atomic_json(work/'analysis.json',analysis); files.append('analysis.json')
    runner.atomic_json(work/'verification.json', {'protocol_and_prefix_manifest_verified':True,
        'both_checkpoint_selections_and_stopping_verified':True,'both_saved_metric_reports_reproduced_exactly':True,
        'all_calibration_rows_cpu_forward_verified':True,'cpu_full_calibration_forward_max_abs_error':cpu_errors,
        'last_suffix_frozen_weights_BN_and_Adam_verified':True,'gate_reproduced_exactly':True,
        'gpu_used':False,'elapsed_seconds':time.monotonic()-started,'verifier_sha256':runner.digest(Path(__file__)),
        'artifact_sha256':{f:runner.digest(work/f) for f in files}})
    print(f'SAI-40E CPU audit complete: {work/"verification.json"}',flush=True)


if __name__ == '__main__': main()
