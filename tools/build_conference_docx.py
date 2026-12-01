"""Create a conference Word draft and a separate internal layout reference.

Run using the bundled document runtime. The ReportLab PDF is NOT a DOCX render.
"""
from pathlib import Path
from copy import deepcopy
import hashlib
import json
import re
from xml.sax.saxutils import escape

from docx import Document
from docx.shared import Cm, Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, KeepTogether
from reportlab.lib.pagesizes import A4
from PIL import Image as PILImage, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'writing/Стаття_конференція_2026.md'
ASSETS=ROOT/'writing/assets/conference2026'
DOCX=ROOT/'writing/Саядов.docx'
QA=ROOT/'writing/_build/conference2026-six-pages'
QA.mkdir(parents=True,exist_ok=True)
equations=json.loads((ASSETS/'equations.json').read_text(encoding='utf-8'))
equation_map={e['number']:e for e in equations}
text=SOURCE.read_text(encoding='utf-8')

def blocks():
    lines=text.splitlines(); i=0
    while i<len(lines):
        line=lines[i].strip()
        if not line: i+=1; continue
        if line=='$$':
            raw=[]; i+=1
            while lines[i].strip()!='$$': raw.append(lines[i]); i+=1
            number=int(re.search(r'\\tag\{(\d+)\}','\n'.join(raw))[1])
            yield 'equation',number; i+=1; continue
        if line.startswith('|'):
            rows=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                row=[s.strip() for s in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch('[: -]+',c) for c in row): rows.append(row)
                i+=1
            yield 'table',rows; continue
        image=re.fullmatch(r'!\[(.*?)\]\((.*?)\)',line)
        if image: yield 'image',image.groups(); i+=1; continue
        if line.startswith('# '): yield 'title',line[2:]
        elif line.startswith('### '): yield 'h2',line[4:]
        elif line.startswith('## '): yield 'h1',line[3:]
        elif line.startswith('Рисунок '): yield 'caption',line
        elif line.startswith('Таблиця '): yield 'table_caption',line
        elif line.startswith('**') and line.endswith('**'):
            yield ('keywords' if line.startswith('**Ключові слова') else 'abstract'),line[2:-2]
        elif i<10: yield 'metadata',line
        elif re.match(r'^\d+\. ',line): yield 'reference',line
        else: yield 'paragraph',line
        i+=1

items=list(blocks())
previous=QA/'build.json'
if DOCX.exists() and previous.exists():
    expected=json.loads(previous.read_text(encoding='utf-8')).get('docx_sha256')
    actual=hashlib.sha256(DOCX.read_bytes()).hexdigest()
    if expected and actual!=expected:
        raise RuntimeError('The Word draft changed outside this exporter. Reconcile user edits with Markdown before exporting again.')
doc=Document()
sec=doc.sections[0]
sec.page_width=Cm(21); sec.page_height=Cm(29.7)
sec.top_margin=sec.bottom_margin=Cm(3)
sec.left_margin=sec.right_margin=Cm(2)
sec.header_distance=sec.footer_distance=Cm(1)
for name in ['Normal','Title','Heading 1','Heading 2','Caption']:
    st=doc.styles[name]
    st.font.name='Times New Roman'; st.font.size=Pt(12); st.font.color.rgb=RGBColor(0,0,0)
    st.element.rPr.rFonts.set(qn('w:eastAsia'),'Times New Roman')
    f=st.paragraph_format; f.line_spacing=1; f.space_before=Pt(0); f.space_after=Pt(0)
    f.first_line_indent=Cm(1); f.widow_control=True
doc.styles['Normal'].paragraph_format.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
for name in ['Title','Heading 1']:
    st=doc.styles[name]; st.font.size=Pt(14); st.font.bold=True
    st.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER
    st.paragraph_format.first_line_indent=0
    st.paragraph_format.space_after=Pt(6)
    st.paragraph_format.keep_with_next=True
doc.styles['Heading 1'].paragraph_format.space_before=Pt(6)
doc.styles['Heading 2'].font.bold=True
doc.styles['Heading 2'].paragraph_format.space_after=Pt(6)
doc.styles['Heading 2'].paragraph_format.keep_with_next=True
doc.styles['Caption'].paragraph_format.first_line_indent=0
doc.styles['Caption'].paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER
doc.styles['Caption'].paragraph_format.space_after=Pt(6)

doc.core_properties.title=next(v for k,v in items if k=='title')
doc.core_properties.author='Саядов С. І.'
doc.core_properties.subject='Конференційна стаття'
doc.core_properties.keywords='аналіз відео; SoccerNet; часовий контекст; аудіо'

for kind,value in items:
    if kind in ('title','h1','h2'):
        p=doc.add_paragraph(value,style={'title':'Title','h1':'Heading 1','h2':'Heading 2'}[kind])
    elif kind=='metadata':
        p=doc.add_paragraph(value); f=p.paragraph_format
        f.alignment=WD_ALIGN_PARAGRAPH.CENTER; f.first_line_indent=0; f.space_after=Pt(6)
    elif kind in ('abstract','keywords'):
        p=doc.add_paragraph(); p.add_run(value).bold=True
        f=p.paragraph_format; f.first_line_indent=0; f.left_indent=f.right_indent=Cm(2); f.space_after=Pt(6)
    elif kind=='image':
        alt,path=value; p=doc.add_paragraph(); f=p.paragraph_format
        f.first_line_indent=0; f.alignment=WD_ALIGN_PARAGRAPH.CENTER
        f.space_before=f.space_after=Pt(6); f.keep_with_next=True
        inline=p.add_run().add_picture(str(SOURCE.parent/path),width=Cm(17))
        inline._inline.docPr.set('descr',alt)
    elif kind=='equation':
        e=equation_map[value]; p=doc.add_paragraph(); f=p.paragraph_format
        f.first_line_indent=0; f.space_before=f.space_after=Pt(4)
        f.tab_stops.add_tab_stop(Cm(8.5),WD_TAB_ALIGNMENT.CENTER)
        f.tab_stops.add_tab_stop(Cm(17),WD_TAB_ALIGNMENT.RIGHT)
        p.add_run('\t').add_picture(str(ASSETS/e['file']),width=Inches(min(e['width_inches'],5.8)))
        p.add_run(f'\t({value})')
    elif kind in ('caption','table_caption'):
        p=doc.add_paragraph(value,style='Caption')
        if kind=='table_caption':
            p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before=Pt(6); p.paragraph_format.keep_with_next=True
    elif kind=='table':
        table=doc.add_table(rows=1,cols=len(value[0]))
        table.alignment=WD_TABLE_ALIGNMENT.CENTER; table.autofit=False
        widths=[5.0,5.9,6.1] if len(value[0])==3 else [5.2,2.6,2.6,3.3,3.3]
        # Ensure the table grid, row cells and total width agree.
        for col,width in zip(table.columns,widths): col.width=Cm(width)
        for n,row in enumerate(value):
            cells=table.rows[0].cells if n==0 else table.add_row().cells
            trpr=cells[0]._tc.getparent().get_or_add_trPr()
            trpr.append(OxmlElement('w:cantSplit'))
            if n==0: trpr.append(OxmlElement('w:tblHeader'))
            for j,(cell,content,width) in enumerate(zip(cells,row,widths)):
                cell.width=Cm(width); cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                p=cell.paragraphs[0]; f=p.paragraph_format
                f.first_line_indent=0; f.space_before=f.space_after=Pt(2)
                f.alignment=WD_ALIGN_PARAGRAPH.LEFT if j==0 else WD_ALIGN_PARAGRAPH.CENTER
                run=p.add_run(content); run.font.size=Pt(10); run.bold=n==0
                tcpr=cell._tc.get_or_add_tcPr()
                borders=OxmlElement('w:tcBorders')
                for side in ('top','left','bottom','right'):
                    edge=OxmlElement(f'w:{side}'); edge.set(qn('w:val'),'single'); edge.set(qn('w:sz'),'4'); edge.set(qn('w:color'),'D9D9D9'); borders.append(edge)
                tcpr.append(borders)
                margins=OxmlElement('w:tcMar')
                for side in ('top','left','bottom','right'):
                    elem=OxmlElement(f'w:{side}'); elem.set(qn('w:w'),'60'); elem.set(qn('w:type'),'dxa'); margins.append(elem)
                tcpr.append(margins)
                if n==0:
                    shade=OxmlElement('w:shd'); shade.set(qn('w:fill'),'F2F2F2'); tcpr.append(shade)
    else:
        p=doc.add_paragraph(value)
        if kind=='reference':
            p.paragraph_format.first_line_indent=Cm(1)
            p.paragraph_format.keep_with_next=value!=[v for k,v in items if k=='reference'][-1]

doc.save(DOCX)

# Internal PDF uses the same parsed content but is a separate layout, not a Word conversion.
fontdir=Path('C:/Windows/Fonts')
pdfmetrics.registerFont(TTFont('TNR',str(fontdir/'times.ttf')))
pdfmetrics.registerFont(TTFont('TNR-Bold',str(fontdir/'timesbd.ttf')))
pdfmetrics.registerFontFamily('TNR',normal='TNR',bold='TNR-Bold',italic='TNR',boldItalic='TNR-Bold')
from reportlab.lib.units import cm
styles={
 'paragraph':ParagraphStyle('body',fontName='TNR',fontSize=12,leading=13.8,alignment=TA_JUSTIFY,firstLineIndent=cm,spaceAfter=0),
 'reference':ParagraphStyle('reference',fontName='TNR',fontSize=12,leading=13.8,alignment=TA_JUSTIFY,firstLineIndent=cm),
 'title':ParagraphStyle('title',fontName='TNR-Bold',fontSize=14,leading=15.5,alignment=TA_CENTER,spaceAfter=6,keepWithNext=True),
 'h1':ParagraphStyle('h1',fontName='TNR-Bold',fontSize=14,leading=15.5,alignment=TA_CENTER,spaceBefore=6,spaceAfter=6,keepWithNext=True),
 'h2':ParagraphStyle('h2',fontName='TNR-Bold',fontSize=12,leading=13.8,alignment=TA_JUSTIFY,firstLineIndent=cm,spaceAfter=6,keepWithNext=True),
 'metadata':ParagraphStyle('meta',fontName='TNR',fontSize=12,leading=13.8,alignment=TA_CENTER,spaceAfter=6),
 'abstract':ParagraphStyle('abstract',fontName='TNR-Bold',fontSize=12,leading=13.8,alignment=TA_JUSTIFY,leftIndent=2*cm,rightIndent=2*cm,spaceAfter=6),
 'keywords':ParagraphStyle('keywords',fontName='TNR-Bold',fontSize=12,leading=13.8,alignment=TA_JUSTIFY,leftIndent=2*cm,rightIndent=2*cm,spaceAfter=6),
 'caption':ParagraphStyle('caption',fontName='TNR',fontSize=12,leading=13.8,alignment=TA_CENTER,spaceAfter=6),
 'table_caption':ParagraphStyle('tablecaption',fontName='TNR',fontSize=12,leading=13.8,alignment=TA_JUSTIFY,spaceBefore=6,spaceAfter=6,keepWithNext=True),
 'cell':ParagraphStyle('cell',fontName='TNR',fontSize=10,leading=11.5,alignment=TA_CENTER),
}
story=[]
for kind,value in items:
    if kind=='image':
        alt,path=value; imagepath=SOURCE.parent/path
        with PILImage.open(imagepath) as im: width,height=im.size
        story.append(Image(str(imagepath),width=17*cm,height=height/width*17*cm))
    elif kind=='equation':
        e=equation_map[value]; w=min(e['width_inches']*72,5.8*72)
        img=Image(str(ASSETS/e['file']),width=w,height=w*e['height_inches']/e['width_inches'])
        row=Table([['',img,f'({value})']],colWidths=[20,17*cm-50,30])
        row.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'MIDDLE'),('ALIGN',(1,0),(1,0),'CENTER'),
                                 ('ALIGN',(2,0),(2,0),'RIGHT'),('FONTNAME',(0,0),(-1,-1),'TNR'),('FONTSIZE',(0,0),(-1,-1),12),
                                 ('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3)]))
        story.append(row)
    elif kind=='table':
        widths=[5.0,5.9,6.1] if len(value[0])==3 else [5.2,2.6,2.6,3.3,3.3]
        rows=[[Paragraph(('<b>'+escape(c)+'</b>') if n==0 else escape(c),styles['cell']) for c in row] for n,row in enumerate(value)]
        tab=Table(rows,colWidths=[w*cm for w in widths],repeatRows=1,hAlign='CENTER')
        tab.setStyle(TableStyle([('GRID',(0,0),(-1,-1),.4,colors.HexColor('#D9D9D9')),
                                ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#F2F2F2')),
                                ('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3)]))
        story.append(tab)
    else:
        para=Paragraph(escape(value),styles[kind])
        if kind=='caption' and story and isinstance(story[-1],Image):
            image=story.pop(); story.append(KeepTogether([image,Spacer(1,4),para]))
        else: story.append(para)

reference_start=next(i for i,flow in enumerate(story) if isinstance(flow,Paragraph) and flow.getPlainText()=='ПЕРЕЛІК ВИКОРИСТАНИХ ДЖЕРЕЛ')
story[reference_start:]=[KeepTogether(story[reference_start:])]
pdf=QA/'layout_reference.pdf'
SimpleDocTemplate(str(pdf),pagesize=A4,leftMargin=2*cm,rightMargin=2*cm,topMargin=3*cm,bottomMargin=3*cm,
                  title=doc.core_properties.title,author='Саядов С. І.').build(story)
import pypdfium2 as pdfium
pdfdoc=pdfium.PdfDocument(str(pdf))
for i,page in enumerate(pdfdoc): page.render(scale=1.5).to_pil().save(QA/f'reference-page-{i+1}.png')
report={'docx':str(DOCX.relative_to(ROOT)),'source':str(SOURCE.relative_to(ROOT)),
        'equations':len(equations),'figures':sum(k=='image' for k,v in items),
        'tables':sum(k=='table' for k,v in items),'internal_layout_reference_pages':len(pdfdoc),
        'internal_pdf_is_docx_render':False,'equations_in_docx':'high-resolution raster; LaTeX retained in primary Markdown',
        'docx_visual_validation':'unavailable: packaged renderer cannot find LibreOffice; Word COM unavailable',
        'internal_reference_visual_review':'pending review of current separate layout; not a DOCX render',
        'author_contacts':[v for k,v in items if k=='metadata'],
        'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'docx_sha256':hashlib.sha256(DOCX.read_bytes()).hexdigest()}
(QA/'build.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
