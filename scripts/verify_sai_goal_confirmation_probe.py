"""CPU report audit of SAI-41A; never rerun its GPU probe."""
from pathlib import Path
import math
import torch
import run_sai_goal_confirmation_probe as p


def main():
    r,w=p.runner,p.WORK;r.torch=torch;torch.set_num_threads(1)
    plan=p.prepare()
    if plan!=r.read_json(w/'plan.json'):raise ValueError('Probe protocol changed')
    summary=r.read_json(w/'summary.json');ledger=r.read_json(w/'budget-ledger.json')
    if ledger['budget_sha256']!=r.digest(p.BUDGET) or not 0<ledger['charged_seconds']<=plan['budget']['runtime_cap_seconds']:raise ValueError('Budget changed')
    if summary['confirmation_predictions_created'] or summary['test_used']:raise ValueError('Probe scope changed')
    if set(summary['cases'])!=set(p.DIMENSIONS):raise ValueError('Incomplete families')
    freeze=p.verify_freeze();total=0.;files=['plan.json','preparation-verification.json','budget-ledger.json','summary.json']
    for family,row in summary['cases'].items():
        if row!=r.read_json(w/f'{family}.json') or row['identity']!=p.frozen.identity([plan,family]):raise ValueError('Case identity changed')
        if row['quality_measured'] or row['predictions_saved']:raise ValueError('Unexpected quality result')
        expected={cid:[60,1] for cid,c in freeze['candidates'].items() if
                  p.frozen.transfer.base.context32.family_for(c['model'])==family}
        if row['head_shapes']!=expected or row['windows']!=60:raise ValueError('Head contract changed')
        layout=plan['layouts'][family]
        if (row['unique_keys']!=layout['probe_unique_keys'] or not math.isfinite(row['bank_seconds']) or row['bank_seconds']<=0
            or not math.isfinite(row['head_seconds_including_strict_load']) or row['head_seconds_including_strict_load']<0
            or not 0<row['peak_cuda_allocated_bytes']<=row['peak_cuda_reserved_bytes']):raise ValueError('Invalid timing/memory')
        projected=row['bank_seconds']*layout['confirmation_unique_keys']/row['unique_keys']
        if projected!=row['projected_confirmation_bank_seconds']:raise ValueError('Projection arithmetic changed')
        total+=projected;files.append(f'{family}.json')
    if not math.isclose(total,summary['projected_confirmation_bank_seconds'],abs_tol=1e-9):raise ValueError('Total projection changed')
    if summary['nominal_confirmation_bank_bytes']!=plan['nominal_confirmation_embedding_bank_bytes']:raise ValueError('Bank size changed')
    if torch.cuda.is_initialized():raise ValueError('CPU audit initialized CUDA')
    r.atomic_json(w/'verification.json',{'all_three_cases_verified':True,'projection_arithmetic_verified':True,
        'active_seconds':ledger['charged_seconds'],'projected_bank_seconds':total,'gpu_used':False,
        'head_timer_limitation':'X3D head reported0s at timer resolution; do not infer zero cost or infinite throughput.',
        'verifier_sha256':r.digest(Path(__file__)),'artifact_sha256':{f:r.digest(w/f) for f in files}})
    print(f'SAI-41A CPU audit complete: {w/"verification.json"}')


if __name__=='__main__':main()
