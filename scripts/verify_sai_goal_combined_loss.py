"""CPU verification of SAI-39B and pre-repeat recipe freeze across A/B."""
import gc
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

import run_sai_goal_combined_loss as experiment


def main():
    runner,work=experiment.runner,experiment.WORK
    runner.torch=torch;torch.set_num_threads(1)
    if torch.cuda.is_initialized():raise ValueError('CPU verifier must not initialize CUDA')
    started=time.monotonic();context,plan=experiment.prepare()
    if plan!=runner.read_json(work/'plan.json'):raise ValueError('Frozen B protocol changed')
    run_id=experiment.audio.baseline.extractors.identity(plan)
    summary=runner.read_json(work/'summary.json');ledger=runner.read_json(work/'budget-ledger.json')
    if summary['identity']!=run_id or summary['recipes_frozen'] or summary['repeat_training_started']:
        raise ValueError('Wrong or prematurely frozen B summary')
    if ledger['budget_sha256']!=runner.digest(experiment.BUDGET) or not 0<ledger['charged_seconds']<=plan['budget']['runtime_cap_seconds']:
        raise ValueError('Invalid B runtime ledger')
    parent=runner.read_json(experiment.screening.WORK/'plan.json')
    a=runner.read_json(experiment.screening.WORK/'summary.json')
    all_cases=dict(a['cases']);choice_plan={**parent,'budget':{**parent['budget'],'source_options':dict(parent['budget']['source_options'])}}
    variants=runner.read_json(experiment.screening.previous.BUDGET)['variants']
    checks={};stages={};context_sound=context[1];usable=context_sound['usable'].numpy()[:,None]
    for name in experiment.MODELS:
        folder=work/name;report=runner.read_json(folder/'comparison.json')
        stage_id=experiment.audio.baseline.extractors.identity([run_id,name])
        if report!=summary['stages'][name] or report['identity']!=stage_id:
            raise ValueError('Stage/summary identity mismatch')
        for file,field in [('best.pt','weights_sha256'),('assessment-scores.pt','scores_sha256')]:
            if runner.digest(folder/file)!=report[field]:raise ValueError('Saved model or scores changed')
        best,last,scores=(runner.load_tensor(folder/file) for file in ('best.pt','last.pt','assessment-scores.pt'))
        if any(x['identity']!=stage_id for x in (best,last,scores)):raise ValueError('Checkpoint identity changed')
        curve=[last['initial_validation_bce']]+[row['calibration_bce'] for row in last['history']]
        selected=min(range(len(curve)),key=curve.__getitem__)
        if selected!=best['epoch'] or selected!=last['best_epoch'] or selected!=report['best_epoch'] or curve[selected]!=last['best_loss']:
            raise ValueError('Best epoch does not follow unweighted calibration BCE')
        if last['initial_state_sha256']!=plan['initial_state_sha256'][name]:raise ValueError('Paired initialization changed')
        if set(best['model'])!=set(last['best']) or any(not torch.equal(value,last['best'][key]) for key,value in best['model'].items()):
            raise ValueError('Selected weights differ from recorded best state')
        model=experiment.base.make_head(name).eval();model.load_state_dict(best['model'],strict=True)
        prepared,_,_,_,h06,h07,_,_=context
        with experiment.frozen_features_only(),patch.object(torch.cuda,'empty_cache'):
            if name=='x3d':calibration=experiment.data.base_data(prepared,h06,name,1,experiment.ReadOnly())
            else:calibration=experiment.full.cache.calibration_data(prepared,h07,'slowfast_r50',experiment.ReadOnly(),plan['h07_identity'])
        loss=experiment.base.predict(model,calibration,16,experiment.ReadOnly())[0]
        if abs(loss-last['best_loss'])>1e-6:raise ValueError('CPU selected calibration BCE differs')
        del calibration,model;gc.collect()
        values=scores['scores']
        if values.shape!=(33107,1) or not torch.isfinite(values).all() or not ((values>=0)&(values<=1)).all():
            raise ValueError('Invalid assessment score matrix')
        if name=='slowfast':
            halves=[]
            for index,rows in enumerate(h07['validation_rows']['assessment'].values()):
                half=runner.load_tensor(folder/f'assessment-half-{index:02}.pt')
                if half['identity']!=stage_id or half['scores'].shape!=(len(rows),1):raise ValueError('Wrong assessment-half order')
                halves.append(half['scores'])
            if not torch.equal(torch.cat(halves),values):raise ValueError('Half scores do not compose the final matrix')
        source=f'{name}-combined-context'
        allowed=['control','smooth5','hard6s'] if name=='x3d' else ['control','smooth5']
        if set(report['results'])!=set(allowed):raise ValueError('Postprocessing grid changed')
        choice_plan['budget']['source_options'][source]={'model':name,'variants':allowed,'offsets':[False]}
        for variant in allowed:
            actual=experiment.screening.compare(parent,values.double().numpy(),context_sound['scores'].numpy(),usable,variants[variant],np.zeros((33107,1)),experiment.ReadOnly())
            if actual!=report['results'][variant]:raise ValueError('B event metrics do not reproduce exactly')
            id_=experiment.screening.case_id(source,variant,False)
            all_cases[id_]={'id':id_,'source':source,'model':name,'variant':variant,'offset':False,'results':actual}
        checks[name]={'best_epoch':selected,'epochs_trained':last['epoch'],'selected_calibration_bce':last['best_loss'],
                      'cpu_selected_calibration_bce':loss,'calibration_bce_abs_error':abs(loss-last['best_loss']),
                      'weights_sha256':report['weights_sha256'],'scores_sha256':report['scores_sha256']}
        stages[name]=report['results']
        print(f'SAI-39B verified: {name}, epoch {selected}',flush=True)
    chosen=experiment.screening.choose_provisional(choice_plan,all_cases)
    for name,recipe in chosen.items():
        recipe.update(provisional=False,final_repeat_recipe_frozen=True)
        source=recipe['source']
        if source=='pooling-h04':kind='base_bce_crop'
        elif source=='transformer-hard':kind='hard_bce_crop'
        elif source=='x3d-context':kind='base_context_crop'
        elif source=='x3d-combined-context':kind='hard_context_crop'
        elif source=='slowfast-full-frame':kind='base_bce_full'
        elif source=='slowfast-combined-context':kind='base_context_full'
        else:raise ValueError(f'Unimplemented selected repeat recipe: {source}')
        recipe['training_kind']=kind
        recipe['classification_seed42_weights']=plan['controls'][name]['folder']+'/best.pt' if source=='slowfast-full-frame' else (
            (work/name/'best.pt').relative_to(experiment.ROOT).as_posix() if 'combined-context' in source else parent['sources'][source]['weights'])
    recipes={'stage':'SAI-39C_frozen_recipes','source_seed':42,'repeat_seeds':[43,44],'provisional':False,
        'models':chosen,'selection_rule':'Precommitted A fusion-first source selection across the fixed A21+B5 cases; source must not lose F1 in either mode versus anchor',
        'source_A_summary_sha256':runner.digest(experiment.screening.WORK/'summary.json'),'source_B_summary_sha256':runner.digest(work/'summary.json'),
        'test_used':False,'confirmation_panel_used':False}
    if (work/'recipes.json').exists() and runner.read_json(work/'recipes.json')!=recipes:raise ValueError('Frozen repeat recipes changed')
    runner.atomic_json(work/'recipes.json',recipes)
    artifact_bytes=sum(p.stat().st_size for p in work.rglob('*') if p.is_file())
    if artifact_bytes>plan['budget']['cache_cap_bytes']:raise ValueError('B artifact limit exceeded')
    runner.atomic_json(work/'analysis.json',{'phase':'SAI39B_verified_recipes_frozen','identity':run_id,'stages':checks,
        'cases_recomputed':5,'charged_seconds':ledger['charged_seconds'],'artifact_bytes_before_analysis':artifact_bytes,
        'recipes':chosen,'new_gpu_inference':False,'repeat_training_started':False,'test_used':False,'confirmation_panel_used':False})
    if torch.cuda.is_initialized():raise ValueError('CPU verification unexpectedly started CUDA')
    runner.atomic_json(work/'verification.json',{'identity':run_id,'best_epoch_selection_verified':True,'best_weights_match_last_best':True,
        'cpu_selected_calibration_bce_verified':True,'all_5_event_reports_reproduced_exactly':True,'repeat_recipes_frozen':True,
        'gpu_used':False,'seconds':time.monotonic()-started,'verifier_sha256':runner.digest(Path(__file__)),
        'artifact_sha256':{name:runner.digest(work/name) for name in ('plan.json','summary.json','recipes.json','analysis.json','budget-ledger.json')},'stages':checks})
    print(f'SAI-39B verified and recipes frozen: {work/"recipes.json"}',flush=True)


if __name__=='__main__':main()
