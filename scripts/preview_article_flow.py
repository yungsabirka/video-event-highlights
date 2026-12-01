"""Separate ReportLab layout check of the revised DOCX, NOT a Word render."""
from pathlib import Path
import json
from docx import Document
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
QA = ROOT / 'writing/_build/conference2026-flow'
SOURCE = ROOT / 'writing/Саядов_редакція.docx'
ASSETS = ROOT / 'writing/assets/conference2026'
equations = json.loads((ASSETS / 'equations.json').read_text(encoding='utf-8'))
equation_map = {e['number']: e for e in equations}
doc = Document(SOURCE)
items = []
for i, el in enumerate(doc.element.body):
    if el.tag == qn('w:tbl'):
        from docx.table import Table as DocxTable
        table = DocxTable(el, doc)
        items.append(('table', [[c.text for c in row.cells] for row in table.rows]))
    elif el.tag == qn('w:p'):
        p = next(p for p in doc.paragraphs if p._p is el)
        if el.findall('.//' + qn('w:drawing')):
            if p.text.strip():
                items.append(('equation', int(p.text.strip().strip('()'))))
            else:
                blip = el.find('.//{http://schemas.openxmlformats.org/drawingml/2006/main}blip')
                part = doc.part.related_parts[blip.get(qn('r:embed'))]
                imagepath = QA / Path(str(part.partname)).name
                imagepath.write_bytes(part.blob)
                items.append(('image', ('', str(imagepath))))
        else:
            if i == 0: kind = 'title'
            elif i in (1, 2, 3): kind = 'metadata'
            elif i == 4: kind = 'abstract'
            elif i == 5: kind = 'keywords'
            elif i >= 52: kind = 'reference'
            elif p.style.name == 'Heading 1': kind = 'h1'
            elif p.style.name == 'Heading 2': kind = 'h2'
            elif p.text.startswith('Рисунок '): kind = 'caption'
            elif p.text.startswith('Таблиця '): kind = 'table_caption'
            else: kind = 'paragraph'
            items.append((kind, p.text))

template = (ROOT / 'scripts/build_conference_docx.py').read_text(encoding='utf-8')
exec(template[:template.index('ROOT=')])
start = template.index("fontdir=Path('C:/Windows/Fonts')")
end = template.index("report={'docx':")
exec(template[start:end])
print(json.dumps({'reference_pages':len(pdfdoc), 'is_docx_render':False}))
