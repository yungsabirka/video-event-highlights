"""Verify manuscript numbers, document structure and development reports on CPU."""
from pathlib import Path
from collections import OrderedDict
import json
import re
import sys
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import torch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
OUT=ROOT/'writing/_build/conference2026'
torch.set_num_threads(1)
read=lambda p:json.loads((ROOT/p).read_text(encoding='utf-8'))
text=(ROOT/'writing/Стаття_конференція_2026.md').read_text(encoding='utf-8')
abstract=re.findall(r'^\*\*(.*?)\*\*$',text,re.M)[0]
assert 300<=len(abstract)<=500
equations=re.findall(r'\$\$(.*?)\$\$',text,re.S)
assert [int(re.search(r'\\tag\{(\d+)\}',e)[1]) for e in equations]==list(range(1,10))
assert [int(n) for n in re.findall(r'^Рисунок (\d+)\.',text,re.M)]==list(range(1,6))
assert all(re.search(r'(?:рис\.|Рис\.) '+str(i)+r'\b',text) for i in range(1,6))
main=text.split('## ПЕРЕЛІК ВИКОРИСТАНИХ ДЖЕРЕЛ')[0]
citations=[int(x) for x in re.findall(r'\[(\d+)\]',main)]
assert list(dict.fromkeys(citations))==list(range(1,7))
assert len(re.findall(r'^\d+\. ',text,re.M))==6

docx=ROOT/'writing/Стаття_конференція_2026_редакція.docx'
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
    'a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
with ZipFile(docx) as z:
    assert z.testzip() is None
    for name in z.namelist():
        if name.endswith('.xml'): ET.fromstring(z.read(name))
    doc=ET.fromstring(z.read('word/document.xml'))
    styles=ET.fromstring(z.read('word/styles.xml'))
    assert len(doc.findall('.//w:tbl',ns))==2
    assert len(doc.findall('.//w:drawing',ns))==14
    assert len(doc.findall('.//w:tc',ns))==40
    sect=doc.find('.//w:sectPr',ns)
    margins=sect.find('w:pgMar',ns)
    q=lambda n:'{'+ns['w']+'}'+n
    assert [int(margins.get(q(x))) for x in ['top','bottom','left','right']]==[1701,1701,1134,1134]
    normal=next(e for e in styles.findall('w:style',ns) if e.get(q('styleId'))=='Normal')
    assert normal.find('w:rPr/w:rFonts',ns).get(q('ascii'))=='Times New Roman'
    assert normal.find('w:rPr/w:sz',ns).get(q('val'))=='24'
    body='\n'.join(''.join(p.itertext()) for p in doc.findall('.//w:p',ns))
    assert '\\frac' not in body and '\\tag' not in body
    assert 'Електронна пошта: ____________________' in body
    tables=doc.findall('.//w:tbl',ns)
    extracted=[[[''.join(c.findall('.//w:t',ns)[0].itertext()) if c.findall('.//w:t',ns) else '' for c in row.findall('w:tc',ns)]
                 for row in table.findall('w:tr',ns)] for table in tables]
metrics=read('writing/assets/conference2026/metrics.json')
names=['resnet-pooling','resnet-transformer','x3d','slowfast']
for row,name in zip(extracted[1][1:],names):
    expected=[f"{next(m['f1'] for m in metrics if m['model']==name and m['context']==context and m['mode']==mode):.3f}".replace('.',',')
              for mode,context in [('video_only',16),('video_only',32),('video_plus_audio',16),('video_plus_audio',32)]]
    assert row[1:]==expected,(row,expected)

# Independently reproduce event comparisons from saved scores, with no model inference.
from video_event_highlights.inference.events import select_events as original_select
from video_event_highlights.evaluation.spotting import match_ranked, interpolated_ap
plan=read('runs/sai-quality-scale/additional-validation-plan.json')
group=OrderedDict()
for block in plan['chunks']: group.setdefault(block[0]['video_path'],[]).extend(block)
labels=read('SoccerNet/videos-224p/valid.json')
truth={}
for entry in labels['data']:
    video=entry['inputs'][0]['path']
    if video in group:
        truth[video]=[e['position_ms'] for e in entry['events'] if e['head']=='action' and e['label']=='Goal']
assert sum(map(len,truth.values()))==16
inputs={'extra_grouped':group,'extra_truth':{'Goal':truth},'deltas':[1,2,3,4,5]}

# Equivalent vectorized greedy NMS keeps this read-only audit short on CPU.
# The original implementation checks each accepted point in a Python generator.
def vectorized_select(rows,classes,thresholds,distance_ms):
    centres=np.array([(r['start_ms']+r['end_ms'])/2 for r in rows])
    selected=[]
    for k,name in enumerate(classes):
        values=np.array([r['scores'][k] for r in rows])
        blocked=values< thresholds[k]
        for index in np.lexsort((centres,-values)):
            if blocked[index]: continue
            selected.append({'class':name,'timestamp_ms':float(centres[index]),'score':float(values[index])})
            blocked |= abs(centres-centres[index])<distance_ms
    return sorted(selected,key=lambda e:(e['timestamp_ms'],e['class']))
test_rows=[{**r,'scores':[float((i*17)%31)/31]} for i,r in enumerate(next(iter(group.values()))[:300])]
assert vectorized_select(test_rows,['Goal'],[0.],4000)==original_select(test_rows,['Goal'],[0.],4000)
print('Structure and numeric tables passed; reproducing event reports',flush=True)
sound=torch.load(ROOT/'runs/sai-goal-audio/assessment-scores.pt',map_location='cpu',weights_only=True)
aud=sound['scores'].numpy().astype(np.float64); usable=sound['usable'].numpy()
verified=[]
for name in names:
    for context in (16,32):
        base=ROOT/f'runs/sai-goal-context32/{name}/context-{context}'
        score=torch.load(base/'assessment-scores.pt',map_location='cpu',weights_only=True)['scores'].numpy().astype(np.float64)
        stored=json.loads((base/'comparison.json').read_text())['results']
        for mode in ('audio_only','video_only','video_plus_audio'):
            candidates=[]; offset=0
            for video,rows in group.items():
                size=len(rows); match=rows[0]['match_id']
                vs=score[offset:offset+size,0]; aus=aud[offset:offset+size,0]
                availability=usable[offset:offset+size]
                if mode=='video_only': values=vs
                elif mode=='audio_only': values=aus
                else:
                    weight=stored[mode]['folds'][match]['audio_weight']
                    values=np.where(availability,(1-weight)*vs+weight*aus,vs)
                smooth=np.array([values[max(0,i-1):i+2].mean() for i in range(size)])
                if mode=='audio_only': smooth=np.where(availability,smooth,-1.)
                predicted=vectorized_select([{**r,'scores':[float(v)]} for r,v in zip(rows,smooth)],['Goal'],[0.],4000)
                candidates.extend({**e,'video':video} for e in predicted)
                offset+=size
            for policy in stored[mode]['totals']:
                total=dict(tp=0,fp=0,fn=0)
                for match,fold in stored[mode]['folds'].items():
                    videos={v for v,r in group.items() if r[0]['match_id']==match}
                    selected=[p for p in candidates if p['video'] in videos and p['score']>=fold[policy]['threshold']]
                    targets={v:truth.get(v,[]) for v in videos}
                    _,matched=match_ranked(selected,targets,2500)
                    tp=sum(m is not None for m in matched)
                    counts={'tp':tp,'fp':len(selected)-tp,'fn':sum(map(len,targets.values()))-tp}
                    assert counts=={k:fold[policy][k] for k in counts}
                    for k in total: total[k]+=counts[k]
                assert total==stored[mode]['totals'][policy]
            radii=[500,1000,1500,2000,2500]
            curve=[interpolated_ap(*match_ranked(candidates,truth,r),16) for r in radii]
            ap=float(np.trapezoid(curve,radii)/(radii[-1]-radii[0]))
            assert abs(ap-stored[mode]['local_tight_ap'])<1e-12
        verified.append({'model':name,'context_seconds':context,'all_mode_counts_and_ap_exact':True})
        print('Verified on CPU',name,context,flush=True)

report={'checked_on':'2026-11-16','new_training':False,'new_model_inference':False,
        'test_or_confirmation_evaluated':False,'development_reports_reproduced':verified,
        'thresholds_and_audio_weights':'frozen values from stored folds, not refitted',
        'abstract_characters':len(abstract),'figures':5,'equations':9,'tables':2,'references':6,
        'docx_zip_xml_and_page_settings':'passed','docx_numeric_table_matches_artifacts':True,
        'word_visual_render':'unavailable: LibreOffice missing; Word COM unavailable',
        'internal_pdf_reference':'separate ReportLab layout, not a DOCX conversion'}
(OUT/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print('Article checks passed',flush=True)
