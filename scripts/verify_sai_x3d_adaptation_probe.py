"""Read-only CPU audit of the completed SAI-40D resource reports."""
import hashlib
import math
from pathlib import Path
import time

import torch
import run_sai_x3d_adaptation_probe as experiment


def main():
    runner, work = experiment.runner, experiment.WORK
    runner.torch = torch; torch.set_num_threads(1)
    started = time.monotonic()
    plan = experiment.prepare()
    if plan != runner.read_json(work/'plan.json'):
        raise ValueError('Frozen resource protocol changed')
    prep = runner.read_json(work/'preparation-verification.json')
    clips = experiment.inputs(plan)
    if (prep['protocol_sha256'] != runner.digest(work/'plan.json') or
            prep['input_sha256'] != [hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in clips]):
        raise ValueError('Real resource inputs changed')
    summary = runner.read_json(work/'summary.json')
    if summary['scope'] != plan['scope'] or any(summary[k] for k in
            ('production_weights_saved', 'quality_measured', 'test_used', 'confirmation_panel_used')):
        raise ValueError('Resource report scope changed')
    if set(summary['cases']) != {'frozen', 'adapt_suffix'}:
        raise ValueError('Missing paired resource cases')
    analysis = {}
    for name, adapt in [('frozen', False), ('adapt_suffix', True)]:
        result = runner.read_json(work/f'{name}.json')
        if summary['cases'][name] != result or result['identity'] != experiment.parent.previous.audio.baseline.extractors.identity([plan, name]):
            raise ValueError('Case identity/report mismatch')
        if (result['outcome'] != 'complete' or result['adapt_suffix'] != adapt or
                result['suffix_updated'] != adapt or not result['frozen_parameters_unchanged'] or not result['bn_buffers_unchanged'] or
                result['trainable_suffix_parameters'] != (plan['trainable_suffix_parameters'] if adapt else 0) or
                result['production_weights_saved'] or result['quality_measured']):
            raise ValueError('Failed mechanical runtime assertions')
        times, losses = result['step_seconds'], result['losses_mechanical_only']
        if (len(times) != plan['budget']['measured_steps'] or len(losses) != len(times) or
                any(not math.isfinite(x) or x <= 0 for x in times+losses) or
                not math.isclose(sum(times)/len(times), result['mean_step_seconds'], abs_tol=1e-12)):
            raise ValueError('Invalid timing/loss arithmetic')
        if not 0 < result['peak_cuda_allocated_bytes'] <= result['peak_cuda_reserved_bytes']:
            raise ValueError('Invalid memory accounting')
        if any(experiment.ALLOWED_WARNING not in m for m in result['backward_warnings']) or (not adapt and result['backward_warnings']):
            raise ValueError('Unexpected backward warnings')
        analysis[name] = {'mean_step_seconds': result['mean_step_seconds'],
            'allocated_MiB': result['peak_cuda_allocated_bytes']/2**20,
            'reserved_MiB': result['peak_cuda_reserved_bytes']/2**20}
    ledger = runner.read_json(work/'budget-ledger.json')
    if ledger['budget_sha256'] != runner.digest(experiment.BUDGET) or not 0 < ledger['charged_seconds'] <= plan['budget']['runtime_cap_seconds']:
        raise ValueError('Invalid resource budget ledger')
    analysis.update({'resource_gate_passed': True, 'active_seconds': ledger['charged_seconds'],
        'measured_step_slowdown_fraction': analysis['adapt_suffix']['mean_step_seconds']/analysis['frozen']['mean_step_seconds']-1,
        'scope': 'Three measured steps after one warmup, one six-native window. Excludes decode and cache I/O. Not long-run throughput, temperature, or quality.',
        'parameter_evidence': 'Pinned launcher runtime assertions; temporary weights were discarded, so parameter updates cannot be independently replayed from saved weights.',
        'next_step': 'One paired frozen-vs-suffix quality pilot; no quality improvement has been demonstrated.'})
    runner.atomic_json(work/'analysis.json', analysis)
    files = ['plan.json', 'preparation-verification.json', 'summary.json', 'frozen.json', 'adapt_suffix.json', 'budget-ledger.json', 'analysis.json']
    if torch.cuda.is_initialized():
        raise ValueError('CPU audit initialized CUDA')
    runner.atomic_json(work/'verification.json', {'resource_gate_passed': True,
        'protocol_reproduced': True, 'real_inputs_reproduced': True, 'runtime_assertions_audited': True,
        'temporary_parameter_states_independently_replayed': False, 'quality_measured': False, 'gpu_used': False,
        'verifier_sha256': runner.digest(Path(__file__)), 'elapsed_seconds': time.monotonic()-started,
        'artifact_sha256': {f: runner.digest(work/f) for f in files}})
    print(f'SAI-40D CPU audit complete: {work/"verification.json"}')


if __name__ == '__main__': main()
