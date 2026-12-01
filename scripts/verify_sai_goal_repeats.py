"""CPU audit of eight frozen-recipe head repeats and seed/match statistics."""
import gc
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

import run_sai_goal_repeats as experiment


def stats(values):
    x=np.asarray(values,dtype=float)
    return {'mean':float(x.mean()),'sample_std':float(x.std(ddof=1)),
            'min':float(x.min()),'max':float(x.max())}


def f1(counts):
    tp,fp,fn=(counts[k] for k in ('tp','fp','fn'))
    return 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.


def main():
    runner,work=experiment.runner,experiment.WORK
    runner.torch=torch;torch.set_num_threads(1)
    if torch.cuda.is_initialized():raise ValueError('CPU verifier must not start CUDA')
    started=time.monotonic();context,plan=experiment.prepare()
    if plan!=runner.read_json(work/'plan.json'):raise ValueError('Repeat protocol changed')
    run_id=experiment.combined.audio.baseline.extractors.identity(plan)
    summary=runner.read_json(work/'summary.json');ledger=runner.read_json(work/'budget-ledger.json')
    if summary['identity']!=run_id or not summary['all_8_stages_complete'] or len(summary['stages'])!=8:
        raise ValueError('Incomplete or wrong repeat summary')
    if any(summary[k] for k in ('best_seed_selected','recipes_changed_after_repeats','test_used','confirmation_panel_used')):
        raise ValueError('Frozen selection/scope rules changed')
    if ledger['budget_sha256']!=runner.digest(experiment.BUDGET) or not 0<ledger['charged_seconds']<=plan['budget']['runtime_cap_seconds']:
        raise ValueError('Invalid repeat runtime ledger')
    source_context,bplan,_,parent=context
    prepared,_,_,_,h06,h07,_,_=source_context
    reports={};checks={};score_vectors={};epochs=0
    # Pooling and Transformer share exactly the same frozen calibration features.
    for representative,names in [('resnet-pooling',('resnet-pooling','resnet-transformer')),('x3d',('x3d',)),('slowfast',('slowfast',))]:
        with experiment.combined.frozen_features_only(),patch.object(torch.cuda,'empty_cache'):
            if representative=='slowfast':
                calibration=experiment.combined.full.cache.calibration_data(prepared,h07,'slowfast_r50',experiment.combined.ReadOnly(),bplan['h07_identity'])
            else:
                calibration=experiment.combined.data.base_data(prepared,h06,representative,1,experiment.combined.ReadOnly())
        for name in names:
            reports[name]={};score_vectors[name]={}
            for seed in plan['budget']['seeds']:
                folder=work/name/f'seed-{seed}';path=folder/'comparison.json'
                item=summary['stages'][f'{name}-{seed}']
                if item['path']!=path.relative_to(experiment.ROOT).as_posix() or runner.digest(path)!=item['sha256']:
                    raise ValueError('Stage manifest changed')
                report=runner.read_json(path)
                stage_id=experiment.combined.audio.baseline.extractors.identity([run_id,name,seed])
                if report['identity']!=stage_id or report['model']!=name or report['seed']!=seed or report['recipe_source']!=plan['recipes'][name]['source']:
                    raise ValueError('Wrong head/seed/recipe identity')
                for file,key in [('best.pt','weights_sha256'),('assessment-scores.pt','scores_sha256')]:
                    if runner.digest(folder/file)!=report[key]:raise ValueError('Weights or probabilities changed')
                best,last,scores=(runner.load_tensor(folder/file) for file in ('best.pt','last.pt','assessment-scores.pt'))
                if any(x['identity']!=stage_id for x in (best,last,scores)):raise ValueError('Checkpoint identity changed')
                if last['initial_state_sha256']!=plan['initial_state_sha256'][name][str(seed)]:raise ValueError('Initial state changed')
                curve=[last['initial_validation_bce']]+[v['calibration_bce'] for v in last['history']]
                epoch=min(range(len(curve)),key=curve.__getitem__)
                if epoch!=best['epoch'] or epoch!=last['best_epoch'] or epoch!=report['best_epoch'] or curve[epoch]!=last['best_loss'] or last['epoch']!=len(last['history']):
                    raise ValueError('Best epoch does not follow the fixed calibration rule')
                if set(best['model'])!=set(last['best']) or any(not torch.equal(v,last['best'][k]) for k,v in best['model'].items()):
                    raise ValueError('Selected model differs from last best state')
                model=experiment.base.make_head(name).eval();model.load_state_dict(best['model'],strict=True)
                loss=experiment.base.predict(model,calibration,16,experiment.combined.ReadOnly())[0]
                if abs(loss-last['best_loss'])>1e-6:raise ValueError('CPU calibration BCE does not match')
                del model;gc.collect()
                values=scores['scores']
                if values.shape!=(33107,1) or not torch.isfinite(values).all() or not ((values>=0)&(values<=1)).all():
                    raise ValueError('Invalid assessment probability tensor')
                if name=='slowfast':
                    chunks=[]
                    for index,rows in enumerate(h07['validation_rows']['assessment'].values()):
                        half=runner.load_tensor(folder/f'assessment-half-{index:02}.pt')
                        if half['identity']!=stage_id or half['scores'].shape!=(len(rows),1):raise ValueError('Wrong half-score sequence')
                        chunks.append(half['scores'])
                    if not torch.equal(torch.cat(chunks),values):raise ValueError('Half scores do not reproduce the final matrix')
                actual=experiment.evaluate_modes(parent,plan['recipes'][name],values.double().numpy(),source_context[1],experiment.combined.ReadOnly())
                if actual!=report['results']:raise ValueError('Repeat event reports do not reproduce exactly')
                for mode in experiment.screening.MODES:
                    counts=actual[mode]['summary'][experiment.screening.PRIMARY]
                    if counts['tp']+counts['fn']!=16:raise ValueError('Goal support changed')
                reports[name][str(seed)]=report;score_vectors[name][str(seed)]=values
                checks[f'{name}-{seed}']={'best_epoch':epoch,'epochs_trained':last['epoch'],
                    'calibration_bce':last['best_loss'],'cpu_calibration_bce':loss,'absolute_bce_error':abs(loss-last['best_loss']),
                    'weights_sha256':report['weights_sha256'],'scores_sha256':report['scores_sha256']}
                epochs+=last['epoch']
                print(f'SAI-39C verified: {name}, seed{seed}, selected epoch{epoch}',flush=True)
        del calibration;gc.collect()
    models={}
    for name in experiment.MODELS:
        modes={}
        if checks[f'{name}-43']['weights_sha256']==checks[f'{name}-44']['weights_sha256']:
            raise ValueError('Different head seeds unexpectedly have identical selected weights')
        for mode in experiment.screening.MODES:
            recorded=summary['models'][name][mode];reference=plan['recipes'][name]['modes'][mode]
            fs=[reports[name][str(seed)]['results'][mode]['summary'][experiment.screening.PRIMARY]['f1'] for seed in (43,44)]
            aps=[reports[name][str(seed)]['results'][mode]['local_tight_ap'] for seed in (43,44)]
            if recorded['seed42_development_selected_reference']!=reference['metrics'] or recorded['seed43_44_f1']!=stats(fs) or recorded['seed43_44_ap']!=stats(aps) or recorded['all_three_f1_descriptive']!=stats([reference['metrics']['f1'],*fs]):
                raise ValueError('Mean/std/reference statistics are incorrect')
            per_match={}
            for match in reports[name]['43']['results'][mode]['folds']:
                counts={str(seed):reports[name][str(seed)]['results'][mode]['folds'][match][experiment.screening.PRIMARY] for seed in (43,44)}
                per_match[match]={'f1_43_44':stats([f1(c) for c in counts.values()]),'counts_by_seed':counts}
            for seed in (43,44):
                result=reports[name][str(seed)]['results'][mode]
                expected={'metrics':result['summary'][experiment.screening.PRIMARY],'local_tight_ap':result['local_tight_ap'],'folds':result['folds']}
                if recorded['per_seed'][str(seed)]!=expected:raise ValueError('Per-seed summary does not match stage report')
            modes[mode]={**recorded,'per_match':per_match,
                'delta_repeat_mean_f1_from_selected42':stats(fs)['mean']-reference['metrics']['f1']}
        maxdiff=float((score_vectors[name]['43']-score_vectors[name]['44']).abs().max())
        models[name]={'modes':modes,'seed43_44_probability_max_abs_difference':maxdiff,
                      'distinct_seed_weights_verified':True,'recipe':plan['recipes'][name]['source']}
    artifact_bytes=sum(p.stat().st_size for p in work.rglob('*') if p.is_file())
    if artifact_bytes>plan['budget']['cache_cap_bytes']:raise ValueError('Repeat artifact limit exceeded')
    runner.atomic_json(work/'analysis.json',{'phase':'SAI39C_verified','identity':run_id,'models':models,
        'stages':checks,'epochs_trained_total':epochs,'charged_seconds':ledger['charged_seconds'],
        'artifact_bytes_before_analysis':artifact_bytes,'all_recipes_kept_frozen':True,'best_seed_selected':False,
        'interpretation':'Seed42 pooling/SF fusion peaks are not stable across43/44. X3D has identical discrete F1 but distinct weights/scores. Transformer fusion is strongest repeat mean here, video-only weak. Two seeds/six development matches are not independent test evidence.',
        'next_step':'SAI-40: four-event task and per-class evaluation; retain all fixed recipes/seeds, keep test/confirmation closed',
        'test_used':False,'confirmation_panel_used':False})
    if torch.cuda.is_initialized():raise ValueError('Verifier unexpectedly initialized CUDA')
    runner.atomic_json(work/'verification.json',{'identity':run_id,'all_8_checkpoint_and_epoch_selections_verified':True,
        'all_8_cpu_calibration_bce_verified':True,'all_8_event_reports_reproduced_exactly':True,
        'seed_and_match_statistics_verified':True,'frozen_recipes_verified':True,'no_best_seed_selection':True,
        'gpu_used':False,'seconds':time.monotonic()-started,'verifier_sha256':runner.digest(Path(__file__)),
        'artifact_sha256':{name:runner.digest(work/name) for name in ('plan.json','summary.json','analysis.json','budget-ledger.json')},'stages':checks})
    print(f'SAI-39C verified: {work/"analysis.json"}',flush=True)


if __name__=='__main__':main()
