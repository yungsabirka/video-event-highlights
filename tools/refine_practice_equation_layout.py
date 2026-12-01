"""Keep equation labels at the math axis of the last line, without changing font size."""
from pathlib import Path
from copy import deepcopy
import re
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt,Cm
from lxml import etree
from latex2mathml.converter import convert

ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'writing/Звіт_практики.docx';d=Document(p)
xslt=etree.XSLT(etree.parse('C:/Program Files/Microsoft Office/root/Office16/MML2OMML.XSL'))
md=(ROOT/'writing/Звіт_практики.md').read_text(encoding='utf-8')
eqs={re.search(r'\\tag\{([^}]+)\}',x).group(1):re.sub(r'\\tag\{[^}]+\}','',x).strip() for x in re.findall(r'(?m)^\$\$\s*\n(.*?)\n\$\$',md,re.S)}
rows={
'2.7':[r'[B,T,3,H,W]\rightarrow[BT,3,H,W]\rightarrow[BT,512]\rightarrow',r'\rightarrow[B,T,512]\rightarrow[B,512]\rightarrow[B,K].'],
'2.10':[r'Y(t,h,w)=b+',r'+\sum_{\tau=0}^{k_t-1}\sum_{u=0}^{k_h-1}\sum_{v=0}^{k_w-1}K(\tau,u,v)X(t+\tau,h+u,w+v).'],
'3.2':[r'\operatorname{tIoU}(I_1,I_2)=','='+eqs['3.2'].split('=',1)[1]],
}
def native(s):
 x=xslt(etree.fromstring(convert(s).encode())).getroot()
 if x.tag==qn('m:oMathPara'):x=x.find(qn('m:oMath'))
 x=deepcopy(x)
 for run in x.iter(qn('m:r')):
  pr=run.find(qn('w:rPr'))
  if pr is None:pr=OxmlElement('w:rPr');run.insert(1 if len(run) and run[0].tag==qn('m:rPr') else 0,pr)
  size=OxmlElement('w:sz');size.set(qn('w:val'),'28');pr.append(size)
 return x
for t in d.tables:
 if not t._tbl.xpath('.//m:oMath'):continue
 number=re.search(r'\((\d+\.\d+)\)',t.cell(0,1).text).group(1)
 if number in rows:
  t.add_row()
  for i,s in enumerate(rows[number]):
   for j,c in enumerate(t.rows[i].cells):
    c.width=Cm(14.1 if j==0 else 1.82)
    c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
    pp=c.paragraphs[0];pp.clear()
    pp.paragraph_format.first_line_indent=Cm(0);pp.paragraph_format.line_spacing=1.0
    pp.paragraph_format.space_before=Pt(0);pp.paragraph_format.space_after=Pt(0)
    pp.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER if j==0 else WD_ALIGN_PARAGRAPH.RIGHT
    pp.paragraph_format.keep_with_next=True
    if j==0:pp._p.append(native(s))
    elif i==len(rows[number])-1:pp.add_run('('+number+')').font.size=Pt(14)
   t.rows[i]._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
 else:
  for c in t.rows[0].cells:
   c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   for pp in c.paragraphs:pp.paragraph_format.keep_with_next=True
 following=t._tbl.getnext()
 if following is not None and following.tag==qn('w:p'):
  pr=following.find(qn('w:pPr'))
  if pr is None:pr=OxmlElement('w:pPr');following.insert(0,pr)
  pr.append(OxmlElement('w:keepNext'))
d.save(p)
