"""Export the current Markdown master using reference-derived Word formatting."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import re

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from latex2mathml.converter import convert
from lxml import etree
from markdown_it import MarkdownIt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'writing/Звіт_практики.md'
REFERENCE = Path('C:/Users/sabir/Downloads/Звіт Практики Саядов.docx')
OUTPUT = ROOT / 'writing/Звіт_практики.docx'
if OUTPUT.exists():
    raise SystemExit('Initial export only: preserve the current DOCX and edit it locally; do not overwrite later user or DSTU changes.')
QA = ROOT / '.artifacts/practice-docx'
QA.mkdir(parents=True, exist_ok=True)
md = SOURCE.read_text(encoding='utf-8')
parser = MarkdownIt('commonmark')
xslt = etree.XSLT(etree.parse('C:/Program Files/Microsoft Office/root/Office16/MML2OMML.XSL'))
doc = Document(REFERENCE)
body = doc._element.body
for node in list(body):
    if node.tag != qn('w:sectPr'):
        body.remove(node)

def font(style, size=14):
    style.font.name = 'Times New Roman'
    style.font.size = Pt(14)
    style.font.color.rgb = __import__('docx').shared.RGBColor(0, 0, 0)

normal = doc.styles['Normal']
font(normal)
pf = normal.paragraph_format
pf.line_spacing = 1.5
pf.space_before = Pt(0)
pf.space_after = Pt(0)
pf.first_line_indent = Cm(1.27)
pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
pf.widow_control = True
for name in ['Heading 1', 'Heading 2']:
    s = doc.styles[name]
    font(s)
    s.font.bold = True
    f = s.paragraph_format
    f.first_line_indent = Cm(0)
    f.left_indent = Cm(0)
    f.right_indent = Cm(0)
    f.line_spacing = 1.5
    f.space_before = Pt(12)
    f.space_after = Pt(12)
    f.keep_with_next = True
    f.keep_together = True
    f.alignment = WD_ALIGN_PARAGRAPH.CENTER if name == 'Heading 1' else WD_ALIGN_PARAGRAPH.LEFT
    f.page_break_before = name == 'Heading 1'
    numpr = s.element.find('.//' + qn('w:numPr'))
    if numpr is not None:
        numpr.getparent().remove(numpr)
for name, size in [('Report Caption', 12), ('Report Bibliography', 14), ('Report Contents Title', 14)]:
    if name not in doc.styles:
        doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    s = doc.styles[name]
    s.base_style = normal
    font(s, size)
    s.paragraph_format.first_line_indent = Cm(0)
    s.paragraph_format.line_spacing = 1.0 if name == 'Report Caption' else 1.5
    s.paragraph_format.space_after = Pt(6)
for name in ['TOC 1', 'TOC 2']:
    existing = next((s for s in doc.styles if (s.name or '').lower() == name.lower()), None)
    if existing is None:
        doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    s = existing or doc.styles[name]
    font(s, 12)
    s.paragraph_format.line_spacing = 1.0
    s.paragraph_format.space_after = Pt(4)
    s.paragraph_format.first_line_indent = Cm(0)
    s.paragraph_format.left_indent = Cm(0 if name == 'TOC 1' else 0.6)
    s.paragraph_format.keep_with_next = False
    s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    s.paragraph_format.space_before = Pt(0)

# Keep the reference section geometry, but use a normal continuous page count.
for sec in doc.sections:
    sec.different_first_page_header_footer = False
    for part in [sec.header, sec.footer]:
        for p in list(part.paragraphs):
            p._element.getparent().remove(p._element)
    p = sec.footer.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    r = p.add_run(); r.font.size = Pt(14)
    fld = OxmlElement('w:fldSimple'); fld.set(qn('w:instr'), 'PAGE')
    r._r.addnext(fld)

count = {'display_equations': 0, 'inline_equations': 0, 'figures': 0, 'tables': 0, 'headings': 0}

def math_node(tex, size=None):
    tex = re.sub(r'\\tag\{[^}]*\}', '', tex).strip()
    node = xslt(etree.fromstring(convert(tex).encode('utf-8'))).getroot()
    if node.tag == qn('m:oMathPara'):
        node = node.find(qn('m:oMath'))
    node = deepcopy(node)
    if size:
        for r in node.iter(qn('m:r')):
            props = r.find(qn('w:rPr'))
            if props is None:
                props = OxmlElement('w:rPr'); r.insert(0, props)
            sz = OxmlElement('w:sz'); sz.set(qn('w:val'), str(round(size * 2))); props.append(sz)
    return node

def inline(p, text):
    maths = []
    def reserve(m):
        maths.append(m.group(1))
        return f'MATHSLOT{len(maths)-1}END'
    text = re.sub(r'\$\$(.*?)\$\$', reserve, text, flags=re.S)
    tokens = parser.parseInline(text)[0].children
    bold = italic = False
    for t in tokens:
        if t.type == 'strong_open': bold = True
        elif t.type == 'strong_close': bold = False
        elif t.type == 'em_open': italic = True
        elif t.type == 'em_close': italic = False
        elif t.type in ['text', 'code_inline']:
            for part in re.split(r'(MATHSLOT\d+END)', t.content):
                m = re.fullmatch(r'MATHSLOT(\d+)END', part)
                if m:
                    p._p.append(math_node(maths[int(m.group(1))])); count['inline_equations'] += 1
                elif part:
                    r = p.add_run(part); r.bold = bold; r.italic = italic
        elif t.type in ['softbreak', 'hardbreak']:
            p.add_run(' ' if t.type == 'softbreak' else '\n')

def paragraph(text, style=None):
    p = doc.add_paragraph(style=style)
    inline(p, text)
    return p

# The user adds the contents and cover themselves; begin directly with the introduction.
lines = md[md.index('# ВСТУП'):].splitlines()
i = 0
in_bibliography = False
while i < len(lines):
    line = lines[i].strip()
    if not line:
        i += 1; continue
    heading = re.match(r'^(#{1,2}) (.+)$', line)
    if heading:
        level = len(heading.group(1)); text = heading.group(2)
        p = doc.add_paragraph(text, 'Heading ' + str(level))
        in_bibliography = text.startswith('ДЖЕРЕЛА')
        count['headings'] += 1
        i += 1; continue
    if line == '$$':
        i += 1; equation = []
        while i < len(lines) and lines[i].strip() != '$$':
            equation.append(lines[i]); i += 1
        tex = '\n'.join(equation)
        tag = re.search(r'\\tag\{([^}]*)\}', tex)
        if tag and tag.group(1) == '2.7':
            tex = (r'\begin{array}{l}[B,T,3,H,W]\rightarrow[BT,3,H,W]\rightarrow[BT,512]'
                   r'\\\rightarrow[B,T,512]\rightarrow[B,512]\rightarrow[B,K].\end{array}')
        p = doc.add_paragraph()
        f = p.paragraph_format
        f.first_line_indent = Cm(0); f.line_spacing = 1.0
        f.space_before = Pt(8); f.space_after = Pt(8)
        f.keep_together = True
        width = doc.sections[0].page_width - doc.sections[0].left_margin - doc.sections[0].right_margin
        from docx.enum.text import WD_TAB_ALIGNMENT
        f.tab_stops.add_tab_stop(int(width / 2), WD_TAB_ALIGNMENT.CENTER)
        f.tab_stops.add_tab_stop(width, WD_TAB_ALIGNMENT.RIGHT)
        p.add_run('\t'); p._p.append(math_node(tex, 14))
        if tag:
            r = p.add_run('\t(' + tag.group(1) + ')'); r.font.size = Pt(14)
        count['display_equations'] += 1
        i += 1; continue
    image = re.match(r'^!\[(.*?)\]\((.*?)\)$', line)
    if image:
        src = Path(image.group(2)); im = Image.open(src)
        width = min(15.5, 7.5 * im.width / im.height)
        if 'resnet_article' in src.name: width = 7.0
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.keep_with_next = True
        shape = p.add_run().add_picture(str(src), width=Cm(width))
        shape._inline.docPr.set('descr', image.group(1))
        count['figures'] += 1
        i += 1; continue
    if line.startswith('Рисунок '):
        p = paragraph(line, 'Report Caption')
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_together = True
        i += 1; continue
    if line.startswith('|'):
        rows = []
        while i < len(lines) and lines[i].strip().startswith('|'):
            r = [s.strip() for s in lines[i].strip().strip('|').split('|')]
            if not all(re.fullmatch(r':?-+:?', s) for s in r): rows.append(r)
            i += 1
        table = doc.add_table(rows=len(rows), cols=len(rows[0]))
        table.autofit = False
        borders = OxmlElement('w:tblBorders')
        for edge in ['top', 'left', 'bottom', 'right', 'insideH', 'insideV']:
            border = OxmlElement('w:' + edge)
            for key, value in [('val', 'single'), ('sz', '4'), ('color', '000000')]:
                border.set(qn('w:' + key), value)
            borders.append(border)
        table._tbl.tblPr.append(borders)
        for rowno, row in enumerate(rows):
            trpr = table.rows[rowno]._tr.get_or_add_trPr()
            cant = OxmlElement('w:cantSplit'); trpr.append(cant)
            if rowno == 0: trpr.append(OxmlElement('w:tblHeader'))
            for j, celltext in enumerate(row):
                cell = table.cell(rowno,j)
                p = cell.paragraphs[0]
                p.paragraph_format.first_line_indent = Cm(0)
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.space_after = Pt(5)
                p.paragraph_format.space_before = Pt(5)
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                inline(p,celltext)
                for run in p.runs: run.font.size = Pt(14); run.bold = rowno == 0 or run.bold
        count['tables'] += 1
        doc.add_paragraph().paragraph_format.space_after = Pt(0)
        continue
    if 'Таблиця ' in line and len(line) < 180:
        p = paragraph(line, 'Report Caption')
        p.paragraph_format.keep_with_next = True
        i += 1; continue
    chunk = [line]; i += 1
    while i < len(lines) and lines[i].strip() and not re.match(r'^(#|!\[|\| |\$\$$|Рисунок )', lines[i].strip()):
        chunk.append(lines[i].strip()); i += 1
    p = paragraph(' '.join(chunk), 'Report Bibliography' if in_bibliography else None)
    if in_bibliography:
        p.paragraph_format.left_indent = Cm(0.65)
        p.paragraph_format.first_line_indent = Cm(-0.65)
        p.paragraph_format.keep_together = False

doc.core_properties.title = 'Звіт із практики з аналізу відео на основі просторово-часових моделей'
doc.core_properties.author = ''
doc.core_properties.last_modified_by = ''
doc.core_properties.subject = 'Теоретична підготовка системи виявлення подій та виділення значущих фрагментів відео'
doc.save(OUTPUT)
count.update({'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(), 'reference_sha256': hashlib.sha256(REFERENCE.read_bytes()).hexdigest(), 'output':str(OUTPUT)})
(QA/'export_manifest.json').write_text(json.dumps(count,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(count,ensure_ascii=True))
