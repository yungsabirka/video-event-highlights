"""Compact figures for the six-page article, using existing development artifacts."""
from pathlib import Path
import json
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'writing/assets/conference2026'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
    fig.savefig(OUT/f'{name}.png',dpi=240,bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/f'{name}.svg',bbox_inches='tight',facecolor='white')
    plt.close(fig)
provenance=json.loads((OUT/'provenance.json').read_text(encoding='utf-8'))
cache=torch.load(ROOT/'runs/sai-goal-audio/cache/assessment/0001.pt',map_location='cpu',weights_only=True)
index=provenance['example']['goal_window']['index']
db=cache['spectra'][index].numpy().astype(float)/2.55-100
fig,ax=plt.subplots(figsize=(7,1.45),layout='constrained')
im=ax.imshow(db,origin='lower',aspect='auto',extent=[0,8,0,40],cmap='magma',vmin=-100,vmax=0)
relative=provenance['example']['annotation_seconds']-provenance['example']['goal_window']['start_seconds']
ax.axvline(relative,color='white',ls='--',lw=1)
ax.set(xlabel='Час у вікні, секунди',ylabel='Mel-смуга')
fig.colorbar(im,ax=ax,label='dB',shrink=.9)
save(fig,'short_audio')
metrics=json.loads((OUT/'metrics.json').read_text(encoding='utf-8'))
models=['resnet-pooling','resnet-transformer','x3d','slowfast']; x=np.arange(4); w=.19
fig,ax=plt.subplots(figsize=(7,1.9))
for j,(mode,context) in enumerate([('video_only',16),('video_only',32),('video_plus_audio',16),('video_plus_audio',32)]):
    values=[next(m['ap'] for m in metrics if m['model']==model and m['mode']==mode and m['context']==context) for model in models]
    ax.bar(x+(j-1.5)*w,values,w,color=['#315f8a','#dc8d34'][j%2],hatch='///' if j>=2 else '',edgecolor='#444',linewidth=.3,
           label=f'{"Відео" if j<2 else "+ аудіо"}, {context} {"секунд" if context==16 else "секунди"}')
ax.set(xticks=x,xticklabels=['ResNet pooling','ResNet Transformer','X3D-S','SlowFast-R50'],ylabel='Локальний tight AP',ylim=(0,1))
ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
ax.legend(ncol=2,fontsize=8,frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01))
save(fig,'short_ap')
print('Two compact figures created from existing development cache and reports')
