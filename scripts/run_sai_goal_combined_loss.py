"""SAI-39B: manual fresh contextual heads on frozen hard/full-frame features."""
import argparse
from contextlib import ExitStack, contextmanager
import gc
import math
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

import run_sai_goal_combinations as screening
import run_sai_goal_data as data
import run_sai_goal_frame_full as full
from video_event_highlights.training.state import seed_everything

ROOT, runner, audio, base = screening.ROOT, screening.runner, screening.audio, data.base
WORK = ROOT / "runs/sai-goal-combined-loss"
BUDGET = ROOT / "configs/goal-combined-loss-budget.json"
MODELS = ("x3d", "slowfast")


class ArtifactBudget(runner.Budget):
    def check(self, boundary=False):
        super().check(boundary=boundary)
        if boundary:
            used=sum(p.stat().st_size for p in self.work.rglob('*') if p.is_file())
            if used>self.cache_cap:
                raise runner.StopRun("SAI-39B checkpoint/artifact disk limit reached")


class ReadOnly:
    def __init__(self, guard=None): self.guard=guard
    def check(self, **kwargs):
        if self.guard is not None:self.guard.check(**kwargs)
    def cache_write(self, path, value):
        raise FileNotFoundError(f"Restore completed source cache; this stage cannot write/extract it: {path}")


@contextmanager
def frozen_features_only():
    def forbidden(*args, **kwargs):
        raise FileNotFoundError("A completed source feature is missing; no backbone extraction or decoding is authorized")
    with ExitStack() as stack:
        for module,name in ((data.cache,'make_extractor'),(full.cache,'make_extractor'),
                            (base.previous.matched,'FrozenResNet18'),(base.previous.matched,'FrozenVideoExtractor')):
            stack.enter_context(patch.object(module,name,forbidden))
        yield


def effective_rows(parent, mining):
    rows=list(parent['samples']['base4096']);extra=parent['samples']['extra4096']
    destinations=set()
    for pair in mining['pairs']:
        i,j=pair['base_index'],pair['extra_index']
        if i in destinations:raise ValueError("Repeated mined destination")
        destinations.add(i);rows[i]=extra[j]
    return rows


def weights_for(rows, events, labels, budget):
    truth={video:data.preparation.goal_points(values) for video,values in events.items()}
    distances=base.distances_for_rows(rows,truth)
    return base.context_weights(distances,labels,budget['positive_radius_ms'],budget['outer_radius_ms'])


def prepare():
    parent=runner.read_json(screening.WORK/'plan.json');verification=runner.read_json(screening.WORK/'verification.json')
    if not verification['all_21_cases_recomputed_exactly'] or not verification['provisional_selection_reproduced_exactly']:
        raise ValueError("Verify SAI-39A before new combined-loss heads")
    for name,sha in verification['artifact_sha256'].items():
        if runner.digest(screening.WORK/name)!=sha:raise ValueError("Verified SAI-39A artifact changed")
    if screening.prepare()!=parent:raise ValueError("Screening source protocol changed")
    # Legacy metadata preparers construct CPU heads. Suppress device discovery
    # only here; manual training explicitly configures CUDA later.
    with patch.object(torch.cuda,'is_available',return_value=False),frozen_features_only():
        prepared,sound,events,labels,h06=data.preparation.prepare()
    if h06!=runner.read_json(data.WORK/'plan.json'):raise ValueError("H06 metadata changed")
    h07=runner.read_json(full.WORK/'plan.json');h07_id=full.execution_identity(h07)
    h07_check=runner.read_json(full.WORK/'verification.json')
    if not h07_check['all_four_event_reports_reproduced_exactly']:
        raise ValueError("Verify H07 full-frame controls first")
    mining=runner.read_json(data.WORK/'mining-plan.json')
    h06_id=audio.baseline.extractors.identity(h06)
    if mining['identity']!=h06_id:raise ValueError("Frozen train-only mining identity changed")
    rows={'x3d':effective_rows(h06,mining),'slowfast':h07['train_rows']}
    budget=runner.read_json(BUDGET)
    for field in ('seed','head_batch_size','max_epochs','patience','learning_rate'):
        if budget[field]!=h06['budget'][field]:raise ValueError("Keep paired control training settings unchanged")
    old_loss_budget=runner.read_json(base.BUDGET)
    for field in ('positive_radius_ms','outer_radius_ms'):
        if budget[field]!=old_loss_budget[field]:raise ValueError("Keep the verified contextual weighting definition")
    weights={name:weights_for(rows[name],events,prepared[2][0],budget) for name in MODELS}
    initial={};controls={}
    for name,folder in [('x3d',data.WORK/'x3d/hard4096'),('slowfast',full.WORK/'slowfast/full_frame')]:
        with patch.object(torch.cuda,'is_available',return_value=False):
            seed_everything(42);model=base.make_head(name)
        initial[name]=base.state_digest(model)
        expected=h06['initial_state_sha256'][name] if name=='x3d' else h07['initial_state_sha256'][name]
        if initial[name]!=expected:raise ValueError("Fresh paired head initialization changed")
        report=runner.read_json(folder/'comparison.json')
        if runner.digest(folder/'best.pt')!=report['weights_sha256'] or runner.digest(folder/'assessment-scores.pt')!=report['scores_sha256']:
            raise ValueError("Paired BCE control changed")
        controls[name]={'folder':folder.relative_to(ROOT).as_posix(),'report_sha256':runner.digest(folder/'comparison.json'),
                        'weights_sha256':report['weights_sha256'],'scores_sha256':report['scores_sha256'],'identity':report['identity']}
    paths=[Path(__file__),BUDGET,ROOT/'tests/test_goal_combined_loss.py',screening.WORK/'plan.json',screening.WORK/'verification.json',
        screening.WORK/'selection.json',ROOT/'scripts/run_sai_goal_combinations.py',ROOT/'scripts/run_sai_goal_context_loss.py',
        ROOT/'scripts/run_sai_goal_data.py',ROOT/'scripts/cache_sai_goal_data.py',ROOT/'scripts/cache_sai_goal_frame_full.py',
        ROOT/'scripts/run_sai_goal_frame_full.py',ROOT/'scripts/run_sai_goal_vlad.py',ROOT/'scripts/run_sai_goal_context32.py',
        ROOT/'src/video_event_highlights/training/contextual.py',ROOT/'src/video_event_highlights/training/state.py',
        data.WORK/'plan.json',data.WORK/'mining-plan.json',data.WORK/'verification.json',full.WORK/'plan.json',full.WORK/'verification.json']
    for name,item in controls.items():paths.extend(ROOT/item['folder']/f for f in ('comparison.json','best.pt','assessment-scores.pt'))
    plan={'stage':'SAI-39B','models':list(MODELS),'budget':budget,'controls':controls,'initial_state_sha256':initial,
        'weights':{name:{'windows':len(w),'positives':int(prepared[2][0].sum()),'downweighted_negatives':int(((w<1)&(prepared[2][0]==0)).sum()),
                         'identity':audio.baseline.extractors.identity(w.tolist())} for name,w in weights.items()},
        'input_rows_sha256':{name:audio.baseline.extractors.identity([[r['video_path'],r['start_ms'],r['end_ms']] for r in rr]) for name,rr in rows.items()},
        'h06_identity':h06_id,'h07_identity':h07_id,'environment':h06['environment'],
        'training':'Two fresh seed42 classification heads only; paired cached BCE controls. Same Adam/batch16/100epochs/patience15; select unweighted calibration BCE including epoch0',
        'features':'Read-only H06 hard4096 X3D crop32s and H07 base4096 SlowFast full-frame32s; no extraction, source cache writes or backbone updates',
        'evaluation':'Each new head uses the precommitted A variants (X3D control/smooth5/hard6s, SlowFast control/smooth5); LOMO weights/thresholds fitted only on other5; no offsets for these sources',
        'scope':'Seed42 combination screening, not seed43/44 repeats; no final recipe adoption before verification',
        'test_used':False,'confirmation_panel_used':False,'provenance':{p.relative_to(ROOT).as_posix():runner.digest(p) for p in paths}}
    return (prepared,sound,events,labels,h06,h07,mining,weights),plan


def load_training(context, plan, name, guard):
    prepared,_,_,labels,h06,h07,mining,_=context
    readonly=ReadOnly(guard)
    with frozen_features_only(),patch.object(torch.cuda,'empty_cache'):
        if name=='x3d':
            original=data.base_data(prepared,h06,name,0,readonly)
            extra=data.cache.read_extra(prepared,h06,'x3d_s',labels,readonly,plan['h06_identity'])
            train=data.assemble(original,extra,'hard4096',mining)
            calibration=data.base_data(prepared,h06,name,1,readonly)
        else:
            train=full.cache.train_data(prepared,h07,'slowfast_r50',readonly,plan['h07_identity'])
            calibration=full.cache.calibration_data(prepared,h07,'slowfast_r50',readonly,plan['h07_identity'])
    if not torch.equal(train[2],prepared[2][0]):raise ValueError("Combined-loss training labels changed")
    return train,calibration


def assessment_scores(context,plan,name,model,guard,stage_id,folder):
    path=folder/'assessment-scores.pt'
    if path.exists():
        saved=runner.load_tensor(path)
        if saved['identity']!=stage_id:raise ValueError("Wrong assessment cache")
        return saved['scores']
    prepared,_,_,_,h06,h07,_,_=context
    with frozen_features_only(),patch.object(torch.cuda,'empty_cache'):
        if name=='x3d':
            values=base.predict(model,data.base_data(prepared,h06,name,2,ReadOnly(guard)),16,guard)[1]
        else:
            chunks=[]
            for index,rows in enumerate(h07['validation_rows']['assessment'].values()):
                half_path=folder/f'assessment-half-{index:02}.pt'
                if not half_path.exists():
                    x,mask=full.cache.half_data(prepared,h07,'slowfast_r50','assessment',index,rows,ReadOnly(guard),plan['h07_identity'])
                    probability=base.predict(model,(x,mask,torch.zeros(len(rows),1)),16,guard)[1]
                    runner.atomic_bytes(half_path,runner.tensor_bytes({'identity':stage_id,'scores':probability}))
                    del x,mask
                saved=runner.load_tensor(half_path)
                if saved['identity']!=stage_id or saved['scores'].shape!=(len(rows),1):raise ValueError("Wrong assessment-half order")
                chunks.append(saved['scores'])
                guard.check(boundary=True)
            values=torch.cat(chunks)
    runner.atomic_bytes(path,runner.tensor_bytes({'identity':stage_id,'scores':values}))
    return values


def run_stage(context,plan,name,guard,run_id):
    folder=WORK/name;folder.mkdir(parents=True,exist_ok=True)
    stage_id=audio.baseline.extractors.identity([run_id,name]);report_path=folder/'comparison.json'
    if report_path.exists():
        saved=runner.read_json(report_path)
        if saved['identity']!=stage_id or saved['weights_sha256']!=runner.digest(folder/'best.pt') or saved['scores_sha256']!=runner.digest(folder/'assessment-scores.pt'):
            raise ValueError("Completed combined-loss stage changed")
        return
    if not (folder/'best.pt').exists():
        train,calibration=load_training(context,plan,name,guard)
        seed_everything(42);model=base.make_head(name)
        if base.state_digest(model)!=plan['initial_state_sha256'][name]:raise ValueError("Paired initialization differs")
        model=model.cuda();optimizer=torch.optim.Adam(model.parameters(),lr=plan['budget']['learning_rate'])
        epoch=base.fit(model,optimizer,train,calibration,context[-1][name],guard,folder,stage_id,plan['budget'])
        runner.atomic_bytes(folder/'best.pt',runner.tensor_bytes({'identity':stage_id,'epoch':epoch,'model':model.state_dict()}))
        del train,calibration,optimizer,model
    checkpoint=runner.load_tensor(folder/'best.pt')
    if checkpoint['identity']!=stage_id:raise ValueError("Wrong combined-loss checkpoint")
    model=base.make_head(name).cuda().eval();model.load_state_dict(checkpoint['model'],strict=True)
    values=assessment_scores(context,plan,name,model,guard,stage_id,folder);del model
    if values.shape!=(33107,1) or not torch.isfinite(values).all() or not ((values>=0)&(values<=1)).all():raise ValueError("Invalid assessment probabilities")
    parent=runner.read_json(screening.WORK/'plan.json');sound=context[1];usable=sound['usable'].numpy()[:,None]
    variants=('control','smooth5','hard6s') if name=='x3d' else ('control','smooth5')
    all_variants=runner.read_json(screening.previous.BUDGET)['variants'];results={}
    for variant in variants:
        guard.check(boundary=True)
        results[variant]=screening.compare(parent,values.double().numpy(),sound['scores'].numpy(),usable,all_variants[variant],np.zeros((33107,1)),guard)
    runner.atomic_json(report_path,{'identity':stage_id,'model':name,'best_epoch':checkpoint['epoch'],
        'weights_sha256':runner.digest(folder/'best.pt'),'scores_sha256':runner.digest(folder/'assessment-scores.pt'),
        'results':results,'paired_control':plan['controls'][name],'test_used':False,'confirmation_panel_used':False})
    print(f"SAI-39B stage complete: {name}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);action=parser.add_mutually_exclusive_group()
    action.add_argument('--prepare',action='store_true');action.add_argument('--resume',action='store_true')
    parser.add_argument('--session-minutes',type=float);args=parser.parse_args()
    if not args.prepare and (args.session_minutes is None or not math.isfinite(args.session_minutes) or args.session_minutes<=0):parser.error('Specify positive --session-minutes')
    runner.torch=torch;torch.set_num_threads(1);context,plan=prepare();WORK.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        for work,resume in ((screening.WORK,False),(data.WORK,False),(full.WORK,False),(WORK,args.resume)):
            stack.enter_context(runner.locked_session(work,resume))
        runner.frozen_json(WORK/'plan.json',plan)
        if args.prepare:print(f"SAI-39B prepared without GPU training: {WORK/'plan.json'}");return
        if not torch.cuda.is_available() or torch.cuda.get_device_name()!=plan['environment']['gpu']:raise ValueError('Approved GPU required')
        guard=ArtifactBudget(plan['budget'],args.session_minutes,work=WORK,budget_file=BUDGET)
        try:
            run_id=audio.baseline.extractors.identity(plan)
            for name in MODELS:
                guard.check(boundary=True);run_stage(context,plan,name,guard,run_id)
            runner.atomic_json(WORK/'summary.json',{'identity':run_id,'stages':{n:runner.read_json(WORK/n/'comparison.json') for n in MODELS},'recipes_frozen':False,'repeat_training_started':False,'test_used':False,'confirmation_panel_used':False})
            print(f"SAI-39B complete: {WORK/'summary.json'}",flush=True)
        except runner.StopRun as error:print(str(error),flush=True)
        finally:gc.collect();torch.cuda.empty_cache();guard.close()


if __name__=='__main__':main()
