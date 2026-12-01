"""Render the article's LaTeX equations into high-resolution figures for Word."""
from pathlib import Path
import re
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'writing/assets/conference2026'
text=(ROOT/'writing/Стаття_конференція_2026.md').read_text(encoding='utf-8')
equations=re.findall(r'\$\$(.*?)\$\$',text,re.S)
manifest=[]
plt.rcParams.update({'font.family':'DejaVu Serif','mathtext.fontset':'stix'})
for source in equations:
    number=int(re.search(r'\\tag\{(\d+)\}',source)[1])
    latex=re.sub(r'\\tag\{\d+\}','',source).strip().replace(r'\mathsf T',r'\mathsf{T}')
    fig=plt.figure(figsize=(9,1.3),dpi=400)
    artist=fig.text(.02,.5,'$'+latex+'$',fontsize=12,va='center',ha='left')
    fig.canvas.draw()
    extent=artist.get_window_extent(fig.canvas.get_renderer()).expanded(1.02,1.08)
    bbox=extent.transformed(fig.dpi_scale_trans.inverted())
    filename=f'equation-{number:02d}.png'
    fig.savefig(OUT/filename,bbox_inches=bbox,transparent=True,dpi=400,pad_inches=.01)
    manifest.append({'number':number,'latex':latex,'file':filename,'width_inches':bbox.width,'height_inches':bbox.height})
    plt.close(fig)
(OUT/'equations.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
assert [e['number'] for e in manifest]==list(range(1,len(manifest)+1))
print(f'Rendered {len(manifest)} equations')
