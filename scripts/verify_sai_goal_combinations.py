"""CPU audit of all fixed SAI-39A cases and the provisional source selection."""
import time
from pathlib import Path

import numpy as np
import torch

import run_sai_goal_combinations as experiment


class Guard:
    def check(self, **kwargs): pass


def main():
    torch.set_num_threads(1);experiment.runner.torch=torch
    if torch.cuda.is_initialized():raise ValueError("CPU audit must not start CUDA")
    started=time.monotonic();plan=experiment.prepare();work=experiment.WORK;runner=experiment.runner
    if plan!=runner.read_json(work/"plan.json"):raise ValueError("Combination protocol changed")
    run_id=experiment.previous.full.pilot.identity(plan)
    summary,selection=runner.read_json(work/"summary.json"),runner.read_json(work/"selection.json")
    if summary['identity']!=run_id or selection['identity']!=run_id or not selection['provisional']:
        raise ValueError("Wrong or non-provisional combination selection")
    if any(summary[k] for k in ('gpu_used','new_training','test_used','confirmation_panel_used')):
        raise ValueError("CPU-only screening scope changed")
    ledger=runner.read_json(work/'budget-ledger.json')
    if ledger['budget_sha256']!=runner.digest(experiment.BUDGET) or not 0<ledger['charged_seconds']<=plan['budget']['runtime_cap_seconds']:
        raise ValueError("Invalid CPU budget ledger")
    source_plan={key:plan[key] for key in ('sources','half_order','grouped')}
    scores={name:experiment.previous.source_scores(source_plan,name) for name in plan['budget']['source_options']}
    sound=runner.load_tensor(experiment.ROOT/plan['audio_scores'])
    usable=sound['usable'].numpy()[:,None]
    offsets={family:runner.load_tensor(experiment.ROOT/meta['path'])['offsets_ms'].double().numpy() for family,meta in plan['offsets'].items()}
    variants=runner.read_json(experiment.previous.BUDGET)['variants'];cases={};controls=0
    for spec in plan['cases']:
        path=work/'cache'/(spec['id']+'.pt')
        if runner.digest(path)!=summary['case_files'][spec['id']]:raise ValueError("Case checksum changed")
        saved=runner.load_tensor(path)
        if saved!=summary['cases'][spec['id']] or saved['identity']!=run_id or any(saved[k]!=v for k,v in spec.items()):
            raise ValueError("Case/summary/protocol mismatch")
        family='resnet18' if spec['model']=='resnet-pooling' else 'slowfast_r50'
        shift=offsets[family] if spec['offset'] else np.zeros((33107,1))
        recomputed=experiment.compare(plan,scores[spec['source']],sound['scores'].numpy(),usable,variants[spec['variant']],shift,Guard())
        if recomputed!=saved['results']:raise ValueError("Scores do not reproduce the recorded event reports")
        if spec['variant']=='control' and not spec['offset']:
            for mode in experiment.MODES:
                experiment.previous.validate_control(recomputed[mode],plan['sources'][spec['source']]['reference'][mode])
            controls+=1
        cases[spec['id']]=saved
    if len(cases)!=21 or controls!=6 or len(list((work/'cache').glob('*.pt')))!=21:
        raise ValueError("Incomplete or extra CPU cases")
    expected=experiment.choose_provisional(plan,cases)
    if expected!=selection['models'] or expected!=summary['selection']:
        raise ValueError("Provisional choice does not match precommitted rule")
    for model,value in expected.items():
        if not value['provisional'] or value['final_repeat_recipe_frozen']:
            raise ValueError("Final seed recipes must not be frozen before phase B")
    cache_bytes=sum(p.stat().st_size for p in (work/'cache').rglob('*') if p.is_file())
    if cache_bytes>plan['budget']['cache_cap_bytes']:raise ValueError("CPU case-cache limit exceeded")
    analysis={'phase':'SAI39A_verified','identity':run_id,'cases':21,'controls_verified':6,
        'charged_seconds':ledger['charged_seconds'],'cache_bytes':cache_bytes,'models':expected,
        'provisional':True,'new_training':False,'gpu_used':False,'test_used':False,'confirmation_panel_used':False,
        'next_phase':plan['next_phase'],'pending_training_combinations':plan['pending_training_combinations']}
    runner.atomic_json(work/'analysis.json',analysis)
    if torch.cuda.is_initialized():raise ValueError("Verifier unexpectedly started CUDA")
    runner.atomic_json(work/'verification.json',{'identity':run_id,'all_21_cases_recomputed_exactly':True,
        'all_6_controls_reproduced_exactly':True,'provisional_selection_reproduced_exactly':True,
        'all_source_and_code_hashes_verified':True,'gpu_used':False,'new_training':False,
        'seconds':time.monotonic()-started,'verifier_sha256':runner.digest(Path(__file__)),
        'artifact_sha256':{name:runner.digest(work/name) for name in ('plan.json','summary.json','selection.json','analysis.json','budget-ledger.json')}})
    print(f"SAI-39A verified: {work/'analysis.json'}",flush=True)


if __name__=='__main__':main()
