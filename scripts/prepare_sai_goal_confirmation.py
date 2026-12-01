"""Freeze Goal-only candidate lanes and development-only operating points before SAI-41."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import run_sai_multilabel as transfer
import run_sai_goal_offset as offset
from video_event_highlights.inference.events import windows

ROOT, runner, screening = transfer.ROOT, transfer.runner, transfer.screening
WORK = ROOT/'runs/sai-goal-confirmation-freeze'
MANIFEST = ROOT/'experiments/manifests/quality-cycle/confirmation-valid.json'
MODELS = tuple(transfer.MODELS)
FAMILIES = ('resnet18','x3d_s','slowfast_r50')
identity = transfer.audio.baseline.extractors.identity


def verified(work):
    proof = runner.read_json(work/'verification.json')
    for name, sha in proof['artifact_sha256'].items():
        if runner.digest(work/name) != sha: raise ValueError(f'Verified artifact changed: {work/name}')


def fit_points(grouped, truth, values, sound, usable, variant, shifts, fusion):
    """Fit once on ALL six OLD development matches. No new-panel labels accepted."""
    count = len({rows[0]['match_id'] for rows in grouped.values()})
    if count != 6: raise ValueError('Exactly six old development matches required')
    choices = []
    for weight in transfer.audio.AUDIO_WEIGHTS if fusion else (0.,):
        mixed = np.where(usable, (1-weight)*values+weight*sound, values)
        predictions = screening.candidates(grouped,mixed,variant,shifts)
        thresholds = transfer.audio.fit(predictions,truth,count)
        counts = transfer.audio.evaluate(predictions,truth,thresholds[screening.PRIMARY])
        choices.append(((counts['tp'],-counts['fp'],-weight), {'audio_weight':weight,
            'thresholds':thresholds,'development_in_sample_counts':counts}))
    return max(choices,key=lambda x:x[0])[1]


def load_head(candidate):
    model = transfer.make_head(candidate['model']) if candidate['lane']=='joint_goal' else transfer.base.make_head(candidate['model'])
    path = ROOT/candidate['weights']['path']
    if runner.digest(path) != candidate['weights']['sha256']: raise ValueError('Frozen head changed')
    model.load_state_dict(runner.load_tensor(path)['model'],strict=True)
    return model.eval()


def metadata_rows(video):
    return [{**video,'start_ms':lo,'end_ms':hi}
            for lo,hi in windows(0,int(video['duration_ms']),8000,1000)]


def prepare():
    ework=ROOT/'runs/sai-x3d-adaptation-pilot'; verified(ework)
    if runner.read_json(ework/'summary.json')['screen']['passed']: raise ValueError('This freeze follows the agreed negative-screen fallback')
    context, aplan = transfer.prepare()
    if aplan != runner.read_json(transfer.WORK/'plan.json'): raise ValueError('A protocol changed')
    verified(transfer.WORK)
    parent=context['previous'][3]
    grouped={v:parent['grouped'][v] for v in parent['half_order']}
    development_matches={r[0]['match_id'] for r in grouped.values()}
    manifest=runner.read_json(MANIFEST)
    if len(manifest['matches'])!=6 or len(manifest['videos'])!=12 or development_matches & set(manifest['matches']):
        raise ValueError('Confirmation manifest is not six disjoint matches')
    dataset=context['previous'][0][0][0]['dataset']
    for row in manifest['videos']:
        path=dataset/row['video_path']
        if path.stat().st_mtime_ns!=row['source_mtime_ns'] or path.stat().st_size!=row['bytes']:
            raise ValueError('Confirmation video metadata changed')
    sound_path=ROOT/parent['audio_scores']; sound=runner.load_tensor(sound_path)
    audio_path=transfer.audio.WORK/'best.pt'
    audio_report=runner.read_json(transfer.audio.WORK/'comparison.json')
    if runner.digest(audio_path)!=audio_report['weights_sha256'] or runner.digest(sound_path)!=audio_report['scores_sha256']:
        raise ValueError('Old Goal-audio source changed')
    variants=runner.read_json(screening.previous.BUDGET)['variants']
    count=sum(map(len,grouped.values())); candidates={}; checks={}
    provenance_paths=[Path(__file__),ROOT/'tests/test_goal_confirmation.py',MANIFEST,
        transfer.WORK/'plan.json',transfer.WORK/'verification.json',ework/'verification.json',
        transfer.previous.combined.WORK/'recipes.json',transfer.previous.WORK/'verification.json',
        audio_path,transfer.audio.WORK/'comparison.json',sound_path,
        ROOT/'scripts/run_sai_goal_combinations.py',ROOT/'scripts/evaluate_quality_threshold_transfer.py',
        ROOT/'src/video_event_highlights/evaluation/spotting.py',ROOT/'src/video_event_highlights/inference/events.py']
    for name in MODELS:
        recipe=aplan['recipes'][name]
        for lane in ('binary','joint_goal'):
            if lane=='joint_goal':
                folder=transfer.WORK/name; report=runner.read_json(folder/'comparison.json')
                weight_path=folder/'best.pt'; score_path=folder/'assessment-scores.pt'
                values=runner.load_tensor(score_path)['scores'][:,:1].double().numpy()
            else:
                weight_path=ROOT/recipe['classification_seed42_weights']
                if name=='slowfast':
                    folder=transfer.previous.combined.WORK/'slowfast'; report=runner.read_json(folder/'comparison.json')
                    score_path=folder/'assessment-scores.pt'; values=runner.load_tensor(score_path)['scores'].double().numpy()
                else:
                    report=parent['sources'][recipe['source']];score_path=ROOT/report['scores']
                    values=screening.previous.source_scores(parent,recipe['source'])
            if runner.digest(weight_path)!=report['weights_sha256'] or runner.digest(score_path)!=report['scores_sha256']:
                raise ValueError('Candidate source SHA mismatch')
            if values.shape!=(count,1) or not np.isfinite(values).all(): raise ValueError('Invalid Goal score alignment')
            entry={'model':name,'lane':lane,'seed':42,'feature_recipe':'full_frame32s' if name=='slowfast' else 'crop32s',
                'output_index':0,'trained_outputs':4 if lane=='joint_goal' else 1,
                'weights':{'path':weight_path.relative_to(ROOT).as_posix(),'sha256':runner.digest(weight_path)},
                'development_scores':{'path':score_path.relative_to(ROOT).as_posix(),'sha256':runner.digest(score_path)},'modes':{}}
            for mode in screening.MODES:
                post=recipe['modes'][mode]
                shifts=runner.load_tensor(ROOT/parent['offsets']['resnet18']['path'])['offsets_ms'].double().numpy() if post['offset'] else np.zeros_like(values)
                entry['modes'][mode]={'variant_name':post['variant'],'variant':variants[post['variant']],
                    'offset_regressor':'resnet18' if post['offset'] else None,
                    **fit_points(grouped,parent['truth'],values,sound['scores'].double().numpy(),sound['usable'].numpy()[:,None],
                                 variants[post['variant']],shifts,mode=='video_plus_audio')}
            with patch.object(torch.cuda,'is_available',return_value=False):
                model=load_head(entry)
                n,dim=(6,2304) if name=='slowfast' else ((6,2048) if name=='x3d' else (32,512))
                with torch.no_grad(): result=model(torch.zeros(2,n,dim),torch.zeros(2,n,dtype=torch.bool))
            if result.shape!=(2,entry['trained_outputs']) or not torch.isfinite(result).all(): raise ValueError('CPU head contract failed')
            cid=f'{name}-{lane}'; candidates[cid]=entry
            checks[cid]={'strict_load':True,'CPU_synthetic_forward_shape':list(result.shape),'goal_output_index':0}
            provenance_paths.extend([weight_path,score_path])
    offset_weights=offset.WORK/'resnet18/best.pt'
    if runner.digest(offset_weights)!=runner.read_json(offset.WORK/'verification.json')['families']['resnet18']['weights_sha256']:
        raise ValueError('Offset regressor changed')
    offset_plan=runner.read_json(offset.WORK/'plan.json')
    regressor=offset.make_head('resnet18',offset_plan['budget'])
    regressor.load_state_dict(runner.load_tensor(offset_weights)['model'],strict=True)
    audio=transfer.audio.GoalAudio();audio.load_state_dict(runner.load_tensor(audio_path)['model'],strict=True)
    for config in ('resnet18-input.toml','video-extractors.toml','video-preprocessing.toml','resnet18-weights.json','video-weights.json'):
        provenance_paths.append(ROOT/'configs'/config)
    for config in ('resnet18-weights.json','video-weights.json'):
        sources=runner.read_json(ROOT/'configs'/config)
        for spec in ([sources] if 'path'in sources else sources.values()): provenance_paths.append(ROOT/spec['path'])
    provenance_paths.extend([offset_weights,offset.WORK/'verification.json',offset.WORK/'plan.json',
        ROOT/'scripts/run_sai_goal_offset.py',ROOT/'scripts/run_sai_multilabel.py',ROOT/'scripts/run_sai_goal_repeats.py'])
    provenance_paths.extend(sorted((ROOT/'src/video_event_highlights/models').rglob('*.py')))
    provenance_paths.extend(ROOT/'scripts'/name for name in ('run_sai_goal_audio.py','run_sai_goal_context_loss.py',
        'run_sai_goal_context32.py','run_sai_goal_matched.py','run_sai_goal_long_context.py'))
    plan={'stage':'SAI-40-final-Goal-freeze-before-SAI-41','primary_lane':'binary','secondary_lane':'joint_goal',
        'selection':'Two complete four-architecture lanes, fixed seed42. No best-seed/model mixing: binary SAI39 primary, A4096 joint Goal challenger. Report both lanes; joint training used other class labels and is a separate comparison.',
        'candidates':candidates,'audio':{'path':audio_path.relative_to(ROOT).as_posix(),'sha256':runner.digest(audio_path)},
        'offset':{'path':offset_weights.relative_to(ROOT).as_posix(),'sha256':runner.digest(offset_weights),'budget':offset_plan['budget']},
        'operating_point_policy':'Postprocessing variants/offset flags inherited unchanged. Fit audio weight and thresholds once on all6 OLD development matches only, primary max1FP/match; select TP,-FP,-weight. Counts here are in-sample, not LOMO/confirmation. Transfer fixed values without fitting to new-panel labels.1FP/match is a fit budget, not guaranteed on new matches.',
        'development_matches':sorted(development_matches),'development_support':sum(map(len,parent['truth'].values())),
        'confirmation_manifest':{'path':MANIFEST.relative_to(ROOT).as_posix(),'sha256':runner.digest(MANIFEST)},
        'confirmation_metadata':manifest['videos'],'confirmation_source_seconds':manifest['source_seconds'],
        'confirmation_labels_used_for_fitting':False,'confirmation_predictions_created':False,'test_used':False,
        'dataset_root':dataset.relative_to(ROOT).as_posix(),'environment':aplan['environment'],
        'output_contract':{'class':'Goal','timestamp_unit':'milliseconds_from_half_start','confidence':'sigmoid score, video or frozen audio fusion; not a calibrated correctness probability',
            'nms_and_smoothing':'frozen per candidate/mode','highlight_before_ms':10000,'highlight_after_ms':10000},
        'next':'SAI-41A resource-only short probe on OLD development video; freeze full-run budget after measurements.',
        'provenance':{p.relative_to(ROOT).as_posix():runner.digest(p) for p in provenance_paths}}
    return plan,checks,parent


def main():
    runner.torch=torch;torch.set_num_threads(1);WORK.mkdir(parents=True,exist_ok=True)
    with runner.locked_session(WORK,False):
        plan,checks,_=prepare();runner.frozen_json(WORK/'plan.json',plan)
        if torch.cuda.is_initialized(): raise ValueError('CPU freeze initialized CUDA')
        runner.atomic_json(WORK/'verification.json',{'protocol_sha256':runner.digest(WORK/'plan.json'),
            'candidate_count':len(checks),'head_checks':checks,'audio_and_offset_strict_load':True,
            'confirmation_predictions_created':False,'confirmation_labels_used_for_fitting':False,'gpu_used':False})
        print(f'Goal candidate freeze complete: {WORK/"verification.json"}')


if __name__=='__main__':main()
