"""Replace the four equation drawings with editable Office Math (OMML)."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from copy import deepcopy
import hashlib
import json
import re
from lxml import etree as E

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / 'writing/Саядов_редакція.docx'
QA = ROOT / 'writing/_build/conference2026-native-math'
BACKUP = ROOT / '.artifacts/conference2026/before-native-equations/Саядов_редакція.docx'
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
M = 'http://schemas.openxmlformats.org/officeDocument/2006/math'
NS = {'w': W, 'm': M}

def node(tag, *children, **attrs):
    n = E.Element('{%s}%s' % (M, tag))
    for k, v in attrs.items(): n.set('{%s}%s' % (M, k), v)
    n.extend(children)
    return n

def r(text, upright=False):
    n = node('r')
    n.append(node('rPr', node('sty', val='p' if upright else 'i')))
    wp = E.SubElement(n, '{%s}rPr' % W)
    fonts = E.SubElement(wp, '{%s}rFonts' % W)
    for key in ['ascii', 'hAnsi', 'eastAsia', 'cs']: fonts.set('{%s}%s' % (W, key), 'Cambria Math')
    sz = E.SubElement(wp, '{%s}sz' % W); sz.set('{%s}val' % W, '24')
    t = node('t'); t.text = text
    t.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
    n.append(t)
    return n

def sub(base, index): return node('sSub', node('e', base), node('sub', r(index)))
def sup(base, power): return node('sSup', node('e', base), node('sup', r(power)))
def subsup(base, index, power): return node('sSubSup', node('e', base), node('sub', r(index)), node('sup', r(power)))
def var(letter): return sub(r(letter), 'i')
def d(*elements, left='(', right=')'):
    return node('d', node('dPr', node('begChr', val=left), node('endChr', val=right)), node('e', *elements))
def func(name, *elements):
    return node('func', node('fName', r(name, True)), node('e', d(*elements)))

equations = {
 1: [var('Z'), r('='), sub(r('E'),'θ'), d(var('U')), r(',    '),
     subsup(r('p'),'i','v'), r('='), r('σ'), d(sub(r('g'),'φ'), d(var('Z'),r(','),var('M'))), r('.')],
 2: [func('Attention',r('Q'),r(','),r('K'),r(','),r('V')), r('='),
     func('softmax', node('f', node('num',r('Q'),sup(r('K'),'T')),
                         node('den',node('rad',node('radPr',node('degHide',val='1')),node('deg'),node('e',sub(r('d'),'k')))))),
     r('V'),r('.')],
 3: [var('p'),r('='),d(r('1−α')),subsup(r('p'),'i','v'),r('+α'),subsup(r('p'),'i','a'),r(',    '),
     r('α∈'),d(r('0; 0,25; 0,5; 0,75',True),left='{',right='}'),r('.')],
 4: [var('C'),r('='),d(func('max',r('0'),r(','),var('τ'),r('−b')),r(',  '),
                     func('min',r('T'),r(','),var('τ'),r('+a')),left='[',right=']'),r('.')],
}

with ZipFile(TARGET) as z:
    parts = {i.filename: (i, z.read(i.filename)) for i in z.infolist()}
xml = E.fromstring(parts['word/document.xml'][1])
original = deepcopy(xml)
changed = []
for idx, p in enumerate(xml.find('w:body', NS)):
    if p.tag != '{%s}p' % W or not p.findall('.//w:drawing', NS): continue
    label = ''.join(p.xpath('.//w:t/text()', namespaces=NS))
    match = re.fullmatch(r'\s*\((\d)\)\s*', label)
    if not match: continue
    number = int(match[1])
    drawings = p.findall('.//w:drawing', NS)
    assert len(drawings) == 1
    drawing_run = drawings[0].getparent()
    math = node('oMath', *equations[number])
    assert drawing_run.tag == '{%s}r' % W
    # The image run also contains the leading centering tab: retain that run.
    drawing_run.remove(drawings[0])
    p.insert(p.index(drawing_run) + 1, math)
    changed.append((idx, number))
assert [n for _,n in changed] == [1,2,3,4], changed
assert len(xml.findall('.//m:oMath',NS)) == 4
assert len(xml.findall('.//w:drawing',NS)) == 3
changed_indices = {i for i,_ in changed}
for i, (a,b) in enumerate(zip(original.find('w:body',NS),xml.find('w:body',NS))):
    if i not in changed_indices: assert E.tostring(a) == E.tostring(b), i
assert original.xpath('//w:t/text()',namespaces=NS) == xml.xpath('//w:t/text()',namespaces=NS)
BACKUP.parent.mkdir(parents=True,exist_ok=True)
if BACKUP.exists():
    assert BACKUP.read_bytes() == TARGET.read_bytes(), 'Backup differs; inspect before replacement.'
else:
    BACKUP.write_bytes(TARGET.read_bytes())
newxml = E.tostring(xml,xml_declaration=True,encoding='UTF-8',standalone=True)
temp = TARGET.with_suffix('.native.tmp.docx')
with ZipFile(temp,'w',ZIP_DEFLATED) as z:
    for name,(info,data) in parts.items():
        z.writestr(info,newxml if name=='word/document.xml' else data)
with ZipFile(temp) as z:
    assert z.testzip() is None
    for name,(_,data) in parts.items():
        if name!='word/document.xml': assert z.read(name)==data, name
temp.replace(TARGET)
QA.mkdir(parents=True,exist_ok=True)
report={'editable_OMML_equations':4,'remaining_figure_drawings':3,'equation_numbers':[n for _,n in changed],
        'all_existing_word_text_unchanged':True,'unmodified_body_elements_identical':True,
        'only_document_xml_changed':True,'backup':str(BACKUP),
        'output_sha256':hashlib.sha256(TARGET.read_bytes()).hexdigest(),
        'visual_validation':'pending; Word/LibreOffice previously unavailable'}
(QA/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
