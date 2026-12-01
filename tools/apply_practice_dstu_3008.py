"""Apply agreed DSTU layout and synchronized minimal editorial changes."""
from pathlib import Path
from copy import deepcopy
import hashlib
import json
import re
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from lxml import etree
from latex2mathml.converter import convert
from markdown_it import MarkdownIt

ROOT=Path(__file__).resolve().parents[1]
QA=ROOT/'.artifacts/practice-docx/dstu-final'; QA.mkdir(parents=True,exist_ok=True)
MD=ROOT/'writing/Звіт_практики.md'; DOCX=ROOT/'writing/Звіт_практики.docx'
old_md=MD.read_text(encoding='utf-8'); old_docx=DOCX.read_bytes()
assert '# ДЖЕРЕЛА' in old_md, 'One-time update: do not overwrite later edits or its backup.'
(QA/'before.md').write_bytes(MD.read_bytes()); (QA/'before.docx').write_bytes(old_docx)
parser=MarkdownIt('commonmark')
xform=etree.XSLT(etree.parse('C:/Program Files/Microsoft Office/root/Office16/MML2OMML.XSL'))
doc=Document(DOCX)

def plain(s):
    s=re.sub(r'\$\$.*?\$\$','',s,flags=re.S)
    return ''.join(t.content for t in parser.parseInline(s)[0].children if t.type in ['text','code_inline','softbreak'])

def inline(p,s):
    maths=[]
    def reserve(m): maths.append(m.group(1));return f'MATHSLOT{len(maths)-1}END'
    s=re.sub(r'\$\$(.*?)\$\$',reserve,s,flags=re.S)
    bold=italic=False
    for t in parser.parseInline(s)[0].children:
        if t.type=='strong_open':bold=True
        elif t.type=='strong_close':bold=False
        elif t.type=='em_open':italic=True
        elif t.type=='em_close':italic=False
        elif t.type in ['text','code_inline']:
            for part in re.split(r'(MATHSLOT\d+END)',t.content):
                m=re.fullmatch(r'MATHSLOT(\d+)END',part)
                if m:p._p.append(math(maths[int(m.group(1))]))
                elif part:
                    r=p.add_run(part);r.bold=bold;r.italic=italic;r.font.name='Times New Roman';r.font.size=Pt(14)
        elif t.type in ['softbreak','hardbreak']:p.add_run(' ')

def math(tex):
    node=xform(etree.fromstring(convert(tex).encode())).getroot()
    if node.tag==qn('m:oMathPara'):node=node.find(qn('m:oMath'))
    node=deepcopy(node)
    for run in node.iter(qn('m:r')):
        rp=run.find(qn('w:rPr'))
        if rp is None:rp=OxmlElement('w:rPr');run.insert(1 if len(run) and run[0].tag==qn('m:rPr') else 0,rp)
        for name in ['sz','szCs']:
            sz=rp.find(qn('w:'+name))
            if sz is None:sz=OxmlElement('w:'+name);rp.append(sz)
            sz.set(qn('w:val'),'28')
    return node

body,bib=old_md.split('# ДЖЕРЕЛА',1)
mathless=re.sub(r'\$\$.*?\$\$','',body,flags=re.S)
order=list(dict.fromkeys(int(n) for n in re.findall(r'\[(\d+)\]',mathless)))
assert sorted(order)==list(range(1,19))
renumber={old:new for new,old in enumerate(order,1)}

def citations(s):
    # Only text citations, never tensor shapes or interval mathematics.
    parts=re.split(r'(\$\$.*?\$\$)',s,flags=re.S)
    return ''.join(part if part.startswith('$$') else re.sub(r'\[(\d+)\]',lambda m:'['+str(renumber[int(m.group(1))])+']',part) for part in parts)

records={
1:('Deep Residual Learning for Image Recognition','K. He, X. Zhang, S. Ren, J. Sun','Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)','2016','P. 770–778','https://arxiv.org/abs/1512.03385','03.09.2026'),
2:('Long-term Recurrent Convolutional Networks for Visual Recognition and Description','J. Donahue, L. A. Hendricks, M. Rohrbach [et al.]','arXiv','2016','arXiv:1411.4389v4','https://arxiv.org/abs/1411.4389v4','06.09.2026'),
3:('Attention Is All You Need','A. Vaswani, N. Shazeer, N. Parmar [et al.]','Advances in Neural Information Processing Systems','2017','Vol. 30','https://proceedings.neurips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html','06.09.2026'),
4:('Quo Vadis, Action Recognition? A New Model and the Kinetics Dataset','J. Carreira, A. Zisserman','Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)','2017','P. 6299–6308','https://arxiv.org/abs/1705.07750','14.09.2026'),
5:('X3D: Expanding Architectures for Efficient Video Recognition','C. Feichtenhofer','Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)','2020','P. 203–213','https://arxiv.org/abs/2004.04730','14.09.2026'),
6:('SlowFast Networks for Video Recognition','C. Feichtenhofer, H. Fan, J. Malik, K. He','Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)','2019','P. 6202–6211','https://arxiv.org/abs/1812.03982','14.09.2026'),
7:('Is Space-Time Attention All You Need for Video Understanding?','G. Bertasius, H. Wang, L. Torresani','Proceedings of the 38th International Conference on Machine Learning','2021','Vol. 139. — P. 813–824','https://proceedings.mlr.press/v139/bertasius21a.html','06.09.2026'),
8:('ActionFormer: Localizing Moments of Actions with Transformers','C. Zhang, J. Wu, Y. Li','Computer Vision – ECCV 2022','Cham : Springer, 2022','P. 492–510','https://doi.org/10.1007/978-3-031-19772-7_29',None),
9:('ByteTrack: Multi-Object Tracking by Associating Every Detection Box','Y. Zhang, P. Sun, Y. Jiang [et al.]','Computer Vision – ECCV 2022','Cham : Springer, 2022','P. 1–21','https://doi.org/10.1007/978-3-031-20047-2_1',None),
}
entries={}
for k,(title,authors,venue,year,extent,url,date) in records.items():
    record=f'{title} [Електронний ресурс] / {authors} // {venue}. — {year}. — {extent}.'
    if date:record+=f' — Режим доступу: [{url}]({url}) (дата звернення: {date}).'
    else:record+=f' — DOI: [{url.removeprefix("https://doi.org/")}]({url}).'
    entries[k]=record
for m in re.finditer(r'(?m)^(\d+)\. (.+)$',bib):
    k=int(m.group(1));s=m.group(2)
    if k in entries:continue
    title=s.split(' URL:',1)[0].rstrip('. ')
    pairs=re.findall(r'\[([^]]+)\]\(([^)]+)\)',s)
    date=re.search(r'дата звернення: ([\d.]+)',s).group(1)
    if k==10:title='PyTorch Tutorials ; PyTorch 2.9 documentation'
    elif k==11:title='resnet18 ; torchvision.models.resnet. *Torchvision documentation*'
    elif k==17:title='ONNX Runtime ; Quantize ONNX models'
    title=title.replace('*','')
    entries[k]=title+' [Електронний ресурс]. — Режим доступу: '+ '; '.join(f'[{u}]({u})' for _,u in pairs)+f' (дата звернення: {date}).'
assert len(entries)==18

explanations={
'2.5':r'де $$\bar{\mathbf z}$$ — усереднений опис кліпу; $$\mathbf z_t$$ — вектор ознак кадру з індексом $$t$$; $$T$$ — кількість кадрів у кліпі.',
'2.7':r'де $$B$$ — кількість кліпів у пакеті; $$T$$ — кількість кадрів у кліпі; $$H,W$$ — висота та ширина кадру; $$K$$ — кількість категорій. Числа 3 і 512 позначають відповідно кількість колірних каналів і розмірність вектора ознак.',
'3.3':r'де $$a,b$$ — початок і завершення об’єднаного інтервалу; $$a_1,b_1$$ та $$a_2,b_2$$ — початок і завершення двох інтервалів-кандидатів.',
'4.3':r'де $$P_{\mathrm{int}}(r)$$ — інтерпольована точність для повноти $$r$$; $$P(r\prime)$$ — точність для повноти $$r\prime$$; $$AP_{\mathrm{int}}$$ — площа під інтерпольованою кривою для наведеного прикладу.',
}
# Rewrite only formula introductions/definitions and required table references.
changes={}
display=list(re.finditer(r'(?m)^\$\$\s*\n(.*?)\n\$\$',body,re.S))
for m in display:
    number=re.search(r'\\tag\{([^}]+)\}',m.group(1)).group(1)
    pre=body[:m.start()].rstrip().split('\n\n')[-1]
    newpre=pre.rstrip(':')+f' за формулою ({number}):'
    # Avoid repeating "формулою" where the existing introduction already ends with it.
    if pre.endswith('за формулою'):newpre=pre+f' ({number}):'
    elif pre.endswith('записом'):newpre=pre+f' ({number}):'
    else:
        endings={'можна записати як':'можна записати за формулою', 'записуються як':'записуються за формулою',
                 'задаються як':'задаються за формулою', 'має вигляд':'подано формулою',
                 'обчислюються так:':'обчислюються за формулою', 'можна описати як':'можна описати за формулою',
                 'можна задати як':'можна задати за формулою', 'а площа становить':'а площу обчислюють за формулою'}
        for ending,replacement in endings.items():
            if pre.endswith(ending):newpre=pre[:-len(ending)]+replacement+f' ({number}):';break
    changes[pre]=newpre
    after=body[m.end():].lstrip().split('\n\n')[0]
    if number in explanations:
        changes[after]=explanations[number]+'\n\n'+after
    elif after.startswith('Тут '):changes[after]='де '+after[4:]
    elif after.startswith('Функція '):changes[after]='де '+after[8:]+' '
    elif after.startswith('Позначення відповідають'):
        changes[after]=r'де $$t_{\mathrm{total}}$$ — загальний час; $$t_{\mathrm{read}}$$ — час читання відео; $$t_{\mathrm{prep}}$$ — час підготовки входу; $$t_{\mathrm{model}}$$ — час обчислень моделі; $$t_{\mathrm{post}}$$ — час оброблення оцінок; $$t_{\mathrm{export}}$$ — час формування вихідного файла. Усі часові величини вимірюються в секундах.'+'\n\n'+after.split('. ',1)[1]
    else:changes[after]='де '+after
table_pre='Пам’ять необхідно розглядати разом із формою входу та режимом обчислень.'
for chunk in body.split('\n\n'):
    if chunk.startswith(table_pre):changes[chunk]=chunk+' Показники та умови їх фіксації узагальнено в таблиці 4.1.'

newbody=body
for old,new in changes.items():
    assert newbody.count(old)==1,(old[:80],newbody.count(old))
    newbody=newbody.replace(old,new,1)
newbody=citations(newbody)
newbody=newbody.replace('- [ДЖЕРЕЛА](#джерела)','- [ПЕРЕЛІК ДЖЕРЕЛ ПОСИЛАННЯ](#перелік-джерел-посилання)')
newbody=re.sub(r'(?m)^(Рисунок \d+\.\d+) - ',r'\1 — ',newbody)
newbody=re.sub(r'(\*\*Таблиця \d+\.\d+) - ',r'\1 — ',newbody)
new_md=newbody+'# ПЕРЕЛІК ДЖЕРЕЛ ПОСИЛАННЯ\n\n'+'\n\n'.join(f'{renumber[k]}. {entries[k]}' for k in order)+'\n'
assert re.findall(r'\\tag\{([^}]+)\}',new_md)==re.findall(r'\\tag\{([^}]+)\}',old_md)
assert re.findall(r'!\[[^]]*\]\(([^)]+)\)',new_md)==re.findall(r'!\[[^]]*\]\(([^)]+)\)',old_md)

# Locate changed paragraphs by their existing text so user edits cannot disappear silently.
mapping={}
for chunk in body.split('\n\n'):
    text=chunk.strip()
    if not text or text.startswith(('#','!','|','- [')) or text.splitlines()[0]=='$$':continue
    replacement=changes.get(text,text)
    replacement=citations(replacement)
    replacement=re.sub(r'^(Рисунок \d+\.\d+) - ',r'\1 — ',replacement)
    replacement=re.sub(r'(\*\*Таблиця \d+\.\d+) - ',r'\1 — ',replacement)
    if replacement!=text:mapping[plain(text)]=replacement
applied=set()
for p in list(doc.paragraphs):
    if p.text in mapping:
        old=p.text;replacement=mapping[old];p.clear()
        chunks=replacement.split('\n\n');inline(p,chunks[0])
        if chunks[0].startswith('де '):p.paragraph_format.first_line_indent=Cm(0)
        prev=p
        for chunk in chunks[1:]:
            new=doc.add_paragraph();prev._p.addnext(new._p);inline(new,chunk)
            new.paragraph_format.first_line_indent=Cm(1.27);new.paragraph_format.line_spacing=1.5
            prev=new
        applied.add(old)
assert set(mapping)==applied,{'missing_changed_paragraphs':list(set(mapping)-applied)}

# Replace the bibliography, preserving the existing report body and sections.
head=next(p for p in doc.paragraphs if p.text=='ДЖЕРЕЛА')
following=False
for p in list(doc.paragraphs):
    if p._p is head._p:following=True;continue
    if following:p._p.getparent().remove(p._p)
head.text='ПЕРЕЛІК ДЖЕРЕЛ ПОСИЛАННЯ'
for k in order:
    p=doc.add_paragraph(style='Report Bibliography');inline(p,f'{renumber[k]}. {entries[k]}')
    p.paragraph_format.left_indent=Cm(0.65);p.paragraph_format.first_line_indent=Cm(-0.65)
    p.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.LEFT;p.paragraph_format.line_spacing=1.5

# Headings: retain 14 pt, set the required paragraph indent and generous separation.
for p in doc.paragraphs:
    if p.style.name.startswith('Heading'):
        p.paragraph_format.space_before=Pt(24);p.paragraph_format.space_after=Pt(24)
        p.paragraph_format.line_spacing=1.5;p.paragraph_format.keep_with_next=True
        p.paragraph_format.first_line_indent=Cm(1.27 if p.style.name=='Heading 2' else 0)
        p.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.LEFT if p.style.name=='Heading 2' else WD_ALIGN_PARAGRAPH.CENTER
        for run in p.runs:run.font.size=Pt(14);run.font.name='Times New Roman';run.bold=True
    if p.text.startswith('Таблиця '):
        p.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.LEFT;p.paragraph_format.first_line_indent=Cm(1.27)
        p.paragraph_format.line_spacing=1.5;p.paragraph_format.keep_with_next=True
    if p.text.startswith('Рисунок '):p.paragraph_format.line_spacing=1.5

# Main tables fit on one page; keep their captions and complete rows together.
for table in doc.tables:
    for i,row in enumerate(table.rows):
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.keep_with_next=i<len(table.rows)-1
                p.paragraph_format.keep_together=True

# Equation numbers live in an invisible right column, aligned with the final line.
eq_count=0
for p in list(doc.paragraphs):
    tag=re.fullmatch(r'\s*\((\d+\.\d+)\)\s*',p.text)
    nodes=p._p.xpath('.//m:oMath')
    if not nodes or not tag:continue
    number=tag.group(1);node=deepcopy(nodes[0])
    if number=='2.7':node=math(r'\begin{array}{l}[B,T,3,H,W]\rightarrow[BT,3,H,W]\rightarrow[BT,512]\rightarrow\\\rightarrow[B,T,512]\rightarrow[B,512]\rightarrow[B,K].\end{array}')
    if number=='2.10':node=math(r'\begin{array}{l}Y(t,h,w)=b+\\+\sum_{\tau=0}^{k_t-1}\sum_{u=0}^{k_h-1}\sum_{v=0}^{k_w-1}K(\tau,u,v)X(t+\tau,h+u,w+v).\end{array}')
    before=doc.add_paragraph();p._p.addprevious(before._p)
    before.paragraph_format.line_spacing=1.5;before.paragraph_format.space_before=Pt(0);before.paragraph_format.space_after=Pt(0)
    before.paragraph_format.keep_with_next=True;before.add_run().font.size=Pt(14)
    table=doc.add_table(rows=1,cols=2);p._p.addprevious(table._tbl)
    table.autofit=False;table.columns[0].width=Cm(14.1);table.columns[1].width=Cm(1.82)
    table.cell(0,0).width=Cm(14.1);table.cell(0,1).width=Cm(1.82)
    borders=OxmlElement('w:tblBorders')
    for edge in ['top','left','bottom','right','insideH','insideV']:
        e=OxmlElement('w:'+edge);e.set(qn('w:val'),'nil');borders.append(e)
    table._tbl.tblPr.append(borders)
    rowpr=table.rows[0]._tr.get_or_add_trPr();rowpr.append(OxmlElement('w:cantSplit'))
    for j,cell in enumerate(table.rows[0].cells):
        cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.BOTTOM
        pp=cell.paragraphs[0];pp.paragraph_format.first_line_indent=Cm(0)
        pp.paragraph_format.line_spacing=1.0;pp.paragraph_format.space_before=Pt(0);pp.paragraph_format.space_after=Pt(0)
        pp.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER if j==0 else WD_ALIGN_PARAGRAPH.RIGHT
        if j==0:pp._p.append(node)
        else:rr=pp.add_run('('+number+')');rr.font.size=Pt(14);rr.font.name='Times New Roman'
    p._p.getparent().remove(p._p)
    after=doc.add_paragraph();table._tbl.addnext(after._p)
    after.paragraph_format.line_spacing=1.5;after.paragraph_format.space_before=Pt(0);after.paragraph_format.space_after=Pt(0)
    after.add_run().font.size=Pt(14);eq_count+=1
assert eq_count==21

for sec in doc.sections:
    for p in list(sec.footer.paragraphs):p._p.getparent().remove(p._p)
    for p in list(sec.header.paragraphs):p._p.getparent().remove(p._p)
    p=sec.header.add_paragraph();p.paragraph_format.first_line_indent=Cm(0)
    p.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.RIGHT;p.paragraph_format.line_spacing=1.0
    r=p.add_run();r.font.name='Times New Roman';r.font.size=Pt(14)
    fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');r._r.addnext(fld)

# All displayed text remains at the user-requested 14 pt.
for p in doc.paragraphs:
    for run in p.runs:run.font.size=Pt(14)
doc.save(DOCX);MD.write_text(new_md,encoding='utf-8')
manifest={'source_map':renumber,'source_order_old_ids':order,'formula_blocks':21,
          'content_paragraphs_updated':len(applied),'cover_and_contents':False,'abstract_added':False,
          'bibliography_standard':'ДСТУ ГОСТ 7.1:2006','render_verified':False}
(QA/'changes.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
# Keep stable research IDs separate from changing display numbers.
(ROOT/'research/practice_bibliography.json').write_text(json.dumps([{'number':renumber[k],'source_id':'S'+str(k)} for k in order],ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(manifest,ensure_ascii=True))
