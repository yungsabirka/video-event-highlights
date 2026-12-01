"""Build article figures from existing development artifacts, without model inference."""
from pathlib import Path
from collections import OrderedDict
import hashlib
import json
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
OUT = ROOT / 'writing/assets/conference2026'
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 240, 'axes.labelsize': 9})
PROVENANCE = {}

def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))

def sha(path):
    return hashlib.file_digest(open(path, 'rb'), 'sha256').hexdigest()

def record(path):
    PROVENANCE[str(Path(path).relative_to(ROOT)).replace('\\', '/')] = sha(path)

def save(fig, name):
    fig.savefig(OUT / f'{name}.png', bbox_inches='tight', facecolor='white')
    fig.savefig(OUT / f'{name}.svg', bbox_inches='tight', facecolor='white')
    plt.close(fig)

models = [('resnet-pooling', 'ResNet + pooling'), ('resnet-transformer', 'ResNet + Transformer'),
          ('x3d', 'X3D-S'), ('slowfast', 'SlowFast-R50')]
metrics = []
for key, label in models:
    for context in (16, 32):
        base = ROOT / f'runs/sai-goal-context32/{key}/context-{context}'
        report = read(base.relative_to(ROOT) / 'comparison.json')
        assert sha(base / 'assessment-scores.pt') == report['scores_sha256']
        assert sha(base / 'best.pt') == report['weights_sha256']
        record(base / 'comparison.json')
        record(base / 'assessment-scores.pt')
        for mode in ('video_only', 'video_plus_audio'):
            result = report['results'][mode]
            counts = result['totals']['max_f1']
            tp, fp, fn = (counts[k] for k in ('tp', 'fp', 'fn'))
            assert tp + fn == 16
            metrics.append({'model': key, 'label': label, 'context': context, 'mode': mode,
                            **counts, 'f1': 2*tp/(2*tp+fp+fn),
                            'ap': result['local_tight_ap']})
(OUT / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')

# Original system diagram: the four alternatives are represented by one selectable video block.
fig, ax = plt.subplots(figsize=(7.0, 2.15))
ax.set(xlim=(0, 10), ylim=(0, 3.2)); ax.axis('off')
def box(x, y, w, h, text, color='#edf2f7'):
    ax.add_patch(FancyBboxPatch((x,y), w,h, boxstyle='round,pad=0.04',
                              facecolor=color, edgecolor='#24364b', linewidth=.8))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=7)
def arrow(a,b):
    ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','lw':1,'color':'#24364b'})
box(.05,1.15,1.05,.7,'Вхідне\nвідео')
box(1.55,2.05,2.6,.8,'Кадри / кліпи → екстрактор\n→ часова головка')
box(1.55,.15,2.6,.8,'Аудіо → log-mel\n→ аудіо-CNN')
box(4.75,1.15,1.35,.7,'Поєднання\nоцінок')
box(6.6,1.15,1.4,.7,'Згладжування\nNMS і поріг')
box(8.5,1.15,1.4,.7,'Таймкоди\nта MP4')
for a,b in [((1.1,1.6),(1.55,2.4)),((1.1,1.4),(1.55,.55)),((4.15,2.4),(4.75,1.7)),
            ((4.15,.55),(4.75,1.3)),((6.1,1.5),(6.6,1.5)),((8,1.5),(8.5,1.5))]: arrow(a,b)
ax.text(2.85,1.55,'Одна з чотирьох\nвідеоконфігурацій',ha='center',fontsize=8,color='#465568')
save(fig,'fig01_system')

fig, ax = plt.subplots(figsize=(7,1.7))
for y, context, intervals in [(1,16,[(-4,0),(0,8),(8,12)]), (0,32,[(-12,-8),(0,8),(16,20)])]:
    ax.hlines(y,-12,20,color='.7',lw=1)
    for j,(lo,hi) in enumerate(intervals):
        ax.add_patch(Rectangle((lo,y-.17),hi-lo,.34,facecolor='#315f8a' if j==1 else '#dc8d34'))
    ax.text(-13,y,f'{context} секунд' if context==16 else f'{context} секунди',ha='right',va='center',fontweight='bold')
    for lo,hi in intervals: ax.text((lo+hi)/2,y+.27,f'[{lo}; {hi}]',ha='center',fontsize=8)
ax.set(xlim=(-15,22),ylim=(-.45,1.65),yticks=[],xticks=[-12,-8,-4,0,4,8,12,16,20],
       xlabel='Час від початку центрального вікна, секунди')
ax.spines['left'].set_visible(False)
save(fig,'fig02_context')

fig, axes = plt.subplots(1,2,figsize=(7,2.55),sharex=True)
colors = ['#315f8a','#dc8d34']
x = np.arange(4); width=.18
for ax,field,title in zip(axes,['f1','ap'],['Подієва F1 (±2,5 секунди)','Локальний tight AP']):
    for index,(mode,context) in enumerate([('video_only',16),('video_only',32),('video_plus_audio',16),('video_plus_audio',32)]):
        values=[next(m[field] for m in metrics if m['model']==key and m['context']==context and m['mode']==mode) for key,_ in models]
        ax.bar(x+(index-1.5)*width,values,width,color=colors[index%2],
               hatch='///' if index>=2 else '',edgecolor='white' if index<2 else '#444',linewidth=.3,
               label=f'{"Відео" if index<2 else "+ аудіо"}, {context} {"секунд" if context==16 else "секунди"}')
    ax.set(title=title,ylim=(0,1.03),xticks=x,xticklabels=['RN-P','RN-T','X3D','SF'])
    ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,ncol=2,fontsize=7,loc='lower center',bbox_to_anchor=(.5,1.01),frameon=False)
fig.tight_layout(w_pad=1.3)
save(fig,'fig04_comparison')

plan=read('runs/sai-quality-scale/additional-validation-plan.json')
grouped=OrderedDict()
for block in plan['chunks']: grouped.setdefault(block[0]['video_path'],[]).extend(block)
first=next(iter(grouped)); rows=grouped[first]
labels=read('SoccerNet/videos-224p/valid.json')
entry=next(i for i in labels['data'] if i['inputs'][0]['path']==first)
goals=[e['position_ms']/1000 for e in entry['events'] if e['head']=='action' and e['label']=='Goal']
assert len(goals)==1
truth_time=goals[0]
centres=np.array([(r['start_ms']+r['end_ms'])/2000 for r in rows])
audio_cache=ROOT/'runs/sai-goal-audio/cache/assessment/0001.pt'
cache=torch.load(audio_cache,map_location='cpu',weights_only=True)
assert cache['video']==first and len(cache['spectra'])==len(rows)
pos=int(np.argmin(abs(centres-truth_time)))
neg=int(np.argmin(abs(centres-(truth_time-40))))
assert abs(centres[pos]-truth_time)<=.5 and min(abs(centres[neg]-g) for g in goals)>20
assert cache['usable'][pos] and cache['usable'][neg]
record(audio_cache)
fig,axes=plt.subplots(1,2,figsize=(7,1.95),sharey=True,layout='constrained')
for ax,index,title in zip(axes,[pos,neg],['Поблизу анотованого гола','Фонове вікно']):
    db=cache['spectra'][index].numpy().astype(float)/2.55-100
    im=ax.imshow(db,origin='lower',aspect='auto',extent=[0,8,0,40],cmap='magma',vmin=-100,vmax=0)
    ax.set(xlabel='Час у вікні, секунди',title=title)
    if index==pos: ax.axvline(truth_time-(centres[index]-4),color='white',lw=.9,ls='--')
axes[0].set_ylabel('Індекс mel-смуги')
fig.colorbar(im,ax=axes,shrink=.85,label='Відновлена шкала, dB')
save(fig,'fig03_spectrogram')

# Existing, exported SlowFast 16-second example. No new inference or re-export.
raw=torch.load(ROOT/'runs/sai-goal-speed/fusion/half-1/scores.pt',map_location='cpu',weights_only=True)
sound=torch.load(ROOT/'runs/sai-goal-audio/assessment-scores.pt',map_location='cpu',weights_only=True)['scores'][:len(rows),0].numpy()
video=raw['video'][:,0].numpy(); fused=raw['prediction'][:,0].numpy()
assert np.allclose(fused,.5*video+.5*sound,atol=2e-7,rtol=1e-6)
from evaluate_sai19_validation_postprocessing import transform_scores
from video_event_highlights.inference.events import select_events
smooth=transform_scores(fused[:,None],smooth_radius=1)
speedplan=read('runs/sai-goal-speed/plan.json')
events=read('runs/sai-goal-speed/fusion/half-1/events.json')
selected=select_events([{**r,'scores':v} for r,v in zip(rows,smooth.tolist())],['Goal'],
                       [speedplan['thresholds']['fusion']],4000)
assert len(selected)==len(events['events'])==1
assert selected[0]['timestamp_ms']==events['events'][0]['timestamp_ms']
clip=events['clips'][0]
assert clip['start_ms']<=truth_time*1000<=clip['end_ms']
fig,ax=plt.subplots(figsize=(7,2.25))
selection=(centres>=truth_time-24)&(centres<=truth_time+24)
for values,label,color in [(video,'Відео','#315f8a'),(sound,'Аудіо','#9b6b9c'),(fused,'Поєднання','#dc8d34')]:
    ax.plot(centres[selection]-truth_time,transform_scores(values[:,None],smooth_radius=1)[selection,0],
            label=label,color=color,lw=1.4)
ax.axvspan(clip['start_ms']/1000-truth_time,clip['end_ms']/1000-truth_time,color='#315f8a',alpha=.08,label='Експортований кліп')
ax.axvline(0,color='black',ls='--',lw=1,label='Анотація')
ax.axvline(selected[0]['timestamp_ms']/1000-truth_time,color='#dc8d34',ls=':',lw=1.3,label='Виявлена подія')
ax.axhline(speedplan['thresholds']['fusion'],color='.5',ls=':',lw=.8)
ax.set(xlabel='Час відносно анотованого гола, секунди',ylabel='Згладжена оцінка',ylim=(-.02,1.03),xlim=(-24,24))
ax.legend(ncol=3,fontsize=7,loc='lower center',bbox_to_anchor=(.5,1.02),frameon=False)
ax.grid(axis='y',alpha=.2)
save(fig,'fig05_predictions')
for path in ['runs/sai-goal-speed/fusion/half-1/scores.pt','runs/sai-goal-speed/fusion/half-1/events.json',
             'runs/sai-goal-speed/plan.json','runs/sai-goal-audio/assessment-scores.pt',
             'runs/sai-quality-scale/additional-validation-plan.json','SoccerNet/videos-224p/valid.json']:
    record(ROOT/path)
provenance={'created_on':'2026-11-16','new_model_inference':False,'new_training':False,
 'test_or_confirmation_used':False,'sources_sha256':PROVENANCE,
 'example':{'video':first,'match':rows[0]['match_id'],'half':1,'annotation_seconds':truth_time,
            'goal_window':{'index':pos,'start_seconds':centres[pos]-4,'end_seconds':centres[pos]+4},
            'background_window':{'index':neg,'start_seconds':centres[neg]-4,'end_seconds':centres[neg]+4},
            'spectrogram_display':'uint8 / 2.55 - 100; approximate dB after clipping/quantization',
            'prediction_model':'SlowFast 16s from existing speed benchmark, not H01 32s',
            'detected_seconds':selected[0]['timestamp_ms']/1000,
            'absolute_error_seconds':abs(selected[0]['timestamp_ms']/1000-truth_time),
            'clip_start_seconds':clip['start_ms']/1000,'clip_end_seconds':clip['end_ms']/1000},
 'method_details':{'fusion_weight_selection':'maximize TP under <=1 FP/match on five development matches; ties fewer FP then smaller audio weight',
                   'reported_threshold_policy':'maximum event F1 on five development matches',
                   'local_tight_ap':'11-point interpolated AP at radii 0.5,1,1.5,2,2.5 seconds, normalized trapezoidal integral'}}
(OUT/'provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'figures':5,'metric_rows':len(metrics),'example':provenance['example']},ensure_ascii=False,indent=2))
