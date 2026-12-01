"""SAI-39C: manual head-seed43/44 repeats of frozen four-model recipes."""
import argparse
from contextlib import ExitStack
import gc
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import run_sai_goal_combined_loss as combined
from video_event_highlights.training.state import seed_everything

ROOT,runner,base,screening=combined.ROOT,combined.runner,combined.base,combined.screening
WORK=ROOT/'runs/sai-goal-repeats'
BUDGET=ROOT/'configs/goal-repeat-budget.json'
MODELS=('resnet-pooling','resnet-transformer','x3d','slowfast')


def training_rows(kind, context):
    _,_,_,_,h06,h07,mining,_=context
    if kind.endswith('_full'):return h07['train_rows']
    if kind.startswith('hard_'):return combined.effective_rows(h06,mining)
    return h06['samples']['base4096']


def training_weights(kind, context, budget):
    labels=context[0][2][0]
    if '_context_' not in kind:return torch.ones_like(labels)
    return combined.weights_for(training_rows(kind,context),context[2],labels,budget)


def prepare():
    context,bplan=combined.prepare()
    proof=runner.read_json(combined.WORK/'verification.json')
    if not proof['all_5_event_reports_reproduced_exactly'] or not proof['repeat_recipes_frozen']:
        raise ValueError('Verify SAI-39B and freeze recipes before repeats')
    for path,sha in proof['artifact_sha256'].items():
        if runner.digest(combined.WORK/path)!=sha:raise ValueError('Verified B artifact changed')
    recipes=runner.read_json(combined.WORK/'recipes.json')
    if recipes['provisional'] or recipes['repeat_seeds']!=[43,44] or set(recipes['models'])!=set(MODELS):
        raise ValueError('Invalid frozen repeat recipes')
    if str(torch.__version__)!=bplan['environment']['torch']:raise ValueError('PyTorch environment changed')
    budget=runner.read_json(BUDGET)
    if budget['seeds']!=[43,44]:raise ValueError('Both precommitted repeat seeds are required')
    for field in ('head_batch_size','max_epochs','patience','learning_rate','positive_radius_ms','outer_radius_ms'):
        if budget[field]!=bplan['budget'][field]:raise ValueError('Keep the seed42 training recipe fixed')
    weights={};initial={};paths=[Path(__file__),BUDGET,ROOT/'tests/test_goal_repeats.py',
        ROOT/'scripts/run_sai_goal_combined_loss.py',ROOT/'scripts/run_sai_goal_combinations.py',
        ROOT/'scripts/run_sai19.py',ROOT/'src/video_event_highlights/training/state.py',
        combined.WORK/'plan.json',combined.WORK/'verification.json',combined.WORK/'recipes.json']
    parent=runner.read_json(screening.WORK/'plan.json')
    for name in MODELS:
        recipe=recipes['models'][name];kind=recipe['training_kind']
        if not recipe['final_repeat_recipe_frozen'] or recipe['provisional']:raise ValueError('Unfrozen model recipe')
        if any(m['offset'] for m in recipe['modes'].values()) and not (name=='resnet-pooling' and kind=='base_bce_crop'):
            raise ValueError('Incompatible offset feature provenance')
        path=ROOT/recipe['classification_seed42_weights'];source=recipe['source']
        expected=proof['stages'][name]['weights_sha256'] if 'combined-context' in source else parent['sources'][source]['weights_sha256']
        if runner.digest(path)!=expected:raise ValueError('Frozen seed42 reference checkpoint changed')
        paths.append(path);weights[name]=training_weights(kind,context,budget)
        initial[name]={}
        for seed in budget['seeds']:
            with patch.object(torch.cuda,'is_available',return_value=False):
                seed_everything(seed);model=base.make_head(name)
            initial[name][str(seed)]=base.state_digest(model)
        if initial[name]['43']==initial[name]['44']:raise ValueError('Independent initial states unexpectedly coincide')
    plan={'stage':'SAI-39C','models':list(MODELS),'budget':budget,'recipes':recipes['models'],
        'initial_state_sha256':initial,'weights_identity':{n:combined.audio.baseline.extractors.identity(w.tolist()) for n,w in weights.items()},
        'environment':bplan['environment'],'source_recipes_sha256':runner.digest(combined.WORK/'recipes.json'),
        'selection':'Postprocessing/training recipes fixed by seed42 before43/44; calibration BCE selects epoch only, no new recipe search. Report all seeds, never choose best seed',
        'uncertainty':'Conditional head-seed variability; feature extractors, mining pairs, audio and offset regressors remain fixed. Seed42 is development-selected, report43/44 independently as well',
        'new_feature_extraction':False,'test_used':False,'confirmation_panel_used':False,
        'provenance':{p.relative_to(ROOT).as_posix():runner.digest(p) for p in paths}}
    return (context,bplan,weights,parent),plan


def load_training(context,plan,name,guard):
    source_context,bplan,_,_=context
    prepared,_,_,labels,h06,h07,mining,_=source_context
    kind=plan['recipes'][name]['training_kind'];readonly=combined.ReadOnly(guard)
    with combined.frozen_features_only(),patch.object(torch.cuda,'empty_cache'):
        if kind.endswith('_full'):
            train=combined.full.cache.train_data(prepared,h07,'slowfast_r50',readonly,bplan['h07_identity'])
            calibration=combined.full.cache.calibration_data(prepared,h07,'slowfast_r50',readonly,bplan['h07_identity'])
        else:
            train=combined.data.base_data(prepared,h06,name,0,readonly)
            if kind.startswith('hard_'):
                family=base.context32.family_for(name)
                extra=combined.data.cache.read_extra(prepared,h06,family,labels,readonly,bplan['h06_identity'])
                train=combined.data.assemble(train,extra,'hard4096',mining)
            calibration=combined.data.base_data(prepared,h06,name,1,readonly)
    if not torch.equal(train[2],prepared[2][0]):raise ValueError('Fixed repeat training labels changed')
    return train,calibration


def evaluate_modes(parent,recipe,values,sound,guard):
    variants=runner.read_json(screening.previous.BUDGET)['variants'];reports={};results={}
    for mode in screening.MODES:
        post=recipe['modes'][mode];key=(post['variant'],post['offset'])
        if key not in reports:
            shift=runner.load_tensor(ROOT/parent['offsets']['resnet18']['path'])['offsets_ms'].double().numpy() if post['offset'] else np.zeros_like(values)
            reports[key]=screening.compare(parent,values,sound['scores'].numpy(),sound['usable'].numpy()[:,None],variants[post['variant']],shift,guard)
        results[mode]=reports[key][mode]
    return results


def run_stage(context,plan,name,seed,guard,run_id):
    folder=WORK/name/f'seed-{seed}';folder.mkdir(parents=True,exist_ok=True)
    stage_id=combined.audio.baseline.extractors.identity([run_id,name,seed]);path=folder/'comparison.json'
    if path.exists():
        saved=runner.read_json(path)
        if saved['identity']!=stage_id or saved['weights_sha256']!=runner.digest(folder/'best.pt') or saved['scores_sha256']!=runner.digest(folder/'assessment-scores.pt'):
            raise ValueError('Completed repeat artifact changed')
        return
    if not (folder/'best.pt').exists():
        print(f'SAI-39C {name}, seed{seed}: read-only train/calibration',flush=True)
        train,calibration=load_training(context,plan,name,guard)
        seed_everything(seed);model=base.make_head(name)
        if base.state_digest(model)!=plan['initial_state_sha256'][name][str(seed)]:raise ValueError('Repeat initialization changed')
        model=model.cuda();optimizer=torch.optim.Adam(model.parameters(),lr=plan['budget']['learning_rate'])
        stage_budget={**plan['budget'],'seed':seed}
        print(f'SAI-39C {name}, seed{seed}: train head',flush=True)
        epoch=base.fit(model,optimizer,train,calibration,context[2][name],guard,folder,stage_id,stage_budget)
        runner.atomic_bytes(folder/'best.pt',runner.tensor_bytes({'identity':stage_id,'epoch':epoch,'model':model.state_dict()}))
        del train,calibration,optimizer,model;gc.collect()
    checkpoint=runner.load_tensor(folder/'best.pt')
    if checkpoint['identity']!=stage_id:raise ValueError('Repeat checkpoint identity changed')
    model=base.make_head(name).cuda().eval();model.load_state_dict(checkpoint['model'],strict=True)
    source_context,bplan,_,parent=context
    if name in ('x3d','slowfast'):
        values=combined.assessment_scores(source_context,bplan,name,model,guard,stage_id,folder)
    else:
        score_path=folder/'assessment-scores.pt'
        if not score_path.exists():
            with combined.frozen_features_only():
                features=combined.data.base_data(source_context[0],source_context[4],name,2,combined.ReadOnly(guard))
            values=base.predict(model,features,plan['budget']['head_batch_size'],guard)[1];del features
            runner.atomic_bytes(score_path,runner.tensor_bytes({'identity':stage_id,'scores':values}))
        saved=runner.load_tensor(score_path)
        if saved['identity']!=stage_id:raise ValueError('Repeat score identity changed')
        values=saved['scores']
    del model
    if values.shape!=(33107,1) or not torch.isfinite(values).all() or not ((values>=0)&(values<=1)).all():raise ValueError('Invalid repeat probabilities')
    guard.check(boundary=True)
    results=evaluate_modes(parent,plan['recipes'][name],values.double().numpy(),source_context[1],guard)
    runner.atomic_json(path,{'identity':stage_id,'model':name,'seed':seed,'best_epoch':checkpoint['epoch'],
        'recipe_source':plan['recipes'][name]['source'],'results':results,
        'weights_sha256':runner.digest(folder/'best.pt'),'scores_sha256':runner.digest(folder/'assessment-scores.pt')})
    print(f'SAI-39C stage complete: {name}, seed{seed}',flush=True)


def statistics(values):
    array=np.asarray(values,dtype=float)
    if array.ndim!=1 or len(array)<2 or not np.isfinite(array).all():raise ValueError('At least two finite observations required')
    return {'mean':float(array.mean()),'sample_std':float(array.std(ddof=1)),'min':float(array.min()),'max':float(array.max())}


def summary(plan,run_id):
    stages={};aggregate={}
    for name in MODELS:
        reports={}
        for seed in plan['budget']['seeds']:
            path=WORK/name/f'seed-{seed}'/'comparison.json';saved=runner.read_json(path)
            if saved['identity']!=combined.audio.baseline.extractors.identity([run_id,name,seed]):raise ValueError('Wrong repeat identity')
            reports[str(seed)]=saved;stages[f'{name}-{seed}']={'path':path.relative_to(ROOT).as_posix(),'sha256':runner.digest(path)}
        aggregate[name]={}
        for mode in screening.MODES:
            repeat_f1=[reports[str(seed)]['results'][mode]['summary'][screening.PRIMARY]['f1'] for seed in plan['budget']['seeds']]
            repeat_ap=[reports[str(seed)]['results'][mode]['local_tight_ap'] for seed in plan['budget']['seeds']]
            reference=plan['recipes'][name]['modes'][mode]
            aggregate[name][mode]={'seed42_development_selected_reference':reference['metrics'],
                'seed43_44_f1':statistics(repeat_f1),'seed43_44_ap':statistics(repeat_ap),
                'all_three_f1_descriptive':statistics([reference['metrics']['f1'],*repeat_f1]),
                'per_seed':{str(seed):{'metrics':reports[str(seed)]['results'][mode]['summary'][screening.PRIMARY],
                                     'local_tight_ap':reports[str(seed)]['results'][mode]['local_tight_ap'],
                                     'folds':reports[str(seed)]['results'][mode]['folds']} for seed in plan['budget']['seeds']}}
    runner.atomic_json(WORK/'summary.json',{'identity':run_id,'stages':stages,'models':aggregate,'all_8_stages_complete':True,
        'best_seed_selected':False,'recipes_changed_after_repeats':False,'test_used':False,'confirmation_panel_used':False})


def main():
    parser=argparse.ArgumentParser(description=__doc__);action=parser.add_mutually_exclusive_group()
    action.add_argument('--prepare',action='store_true');action.add_argument('--resume',action='store_true')
    parser.add_argument('--session-minutes',type=float);args=parser.parse_args()
    if not args.prepare and (args.session_minutes is None or not math.isfinite(args.session_minutes) or args.session_minutes<=0):parser.error('Specify positive --session-minutes')
    runner.torch=torch;torch.set_num_threads(1);context,plan=prepare();WORK.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        for work,resume in ((combined.WORK,False),(screening.WORK,False),(combined.data.WORK,False),(combined.full.WORK,False),(WORK,args.resume)):
            stack.enter_context(runner.locked_session(work,resume))
        runner.frozen_json(WORK/'plan.json',plan)
        if args.prepare:print(f'SAI-39C prepared without GPU training: {WORK/"plan.json"}');return
        if not torch.cuda.is_available() or torch.cuda.get_device_name()!=plan['environment']['gpu']:raise ValueError('Approved GPU required')
        guard=combined.ArtifactBudget(plan['budget'],args.session_minutes,work=WORK,budget_file=BUDGET)
        try:
            run_id=combined.audio.baseline.extractors.identity(plan)
            for name in MODELS:
                for seed in plan['budget']['seeds']:
                    guard.check(boundary=True);run_stage(context,plan,name,seed,guard,run_id)
            summary(plan,run_id);print(f'SAI-39C complete: {WORK/"summary.json"}',flush=True)
        except runner.StopRun as error:print(str(error),flush=True)
        finally:gc.collect();torch.cuda.empty_cache();guard.close()


if __name__=='__main__':main()
