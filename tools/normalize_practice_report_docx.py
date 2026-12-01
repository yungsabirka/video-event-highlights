"""Make the current DOCX uniformly 14 pt and remove its generated contents."""
from pathlib import Path
from io import BytesIO
import hashlib
import json
import zipfile
from lxml import etree

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / 'writing/Звіт_практики.docx'
QA = ROOT / '.artifacts/practice-docx/font14-no-contents'
QA.mkdir(parents=True, exist_ok=True)
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
NS = {'w': W, 'm': 'http://schemas.openxmlformats.org/officeDocument/2006/math'}
def tag(name): return '{' + W + '}' + name

original = PATH.read_bytes()
backup = QA / ('before_' + hashlib.sha256(original).hexdigest()[:12] + '.docx')
backup.write_bytes(original)
md = ROOT / 'writing/Звіт_практики.md'
md_hash = hashlib.sha256(md.read_bytes()).hexdigest()
changed_parts = []
contents_removed = 0
with zipfile.ZipFile(BytesIO(original)) as src:
    document = etree.fromstring(src.read('word/document.xml'))
    body = document.find('w:body', NS)
    intro = next(n for n in body if ''.join(n.xpath('.//w:t/text()', namespaces=NS)) == 'ВСТУП')
    intro_index = list(body).index(intro)
    expected = ''.join(''.join(n.xpath('.//w:t/text() | .//m:t/text()', namespaces=NS)) for n in list(body)[intro_index:])
    for n in list(body)[:intro_index]:
        body.remove(n)
        contents_removed += 1
    assert ''.join(body.xpath('.//w:t/text() | .//m:t/text()', namespaces=NS)) == expected
    output = BytesIO()
    with zipfile.ZipFile(output, 'w') as dest:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename.startswith('word/') and item.filename.endswith('.xml'):
                tree = document if item.filename == 'word/document.xml' else etree.fromstring(data)
                changed = item.filename == 'word/document.xml'
                for size in tree.xpath('//w:sz | //w:szCs', namespaces=NS):
                    if size.get(tag('val')) != '28':
                        size.set(tag('val'), '28'); changed = True
                # Add explicit size to text and native-math runs to override inherited styles.
                for run in tree.xpath('//w:r | //m:r', namespaces=NS):
                    props = run.find(tag('rPr'))
                    if props is None:
                        props = etree.Element(tag('rPr'))
                        run.insert(1 if len(run) and etree.QName(run[0]).localname == 'rPr' else 0, props)
                        changed = True
                    for name in ['sz', 'szCs']:
                        size = props.find(tag(name))
                        if size is None:
                            size = etree.SubElement(props, tag(name)); changed = True
                        if size.get(tag('val')) != '28':
                            size.set(tag('val'), '28'); changed = True
                if changed:
                    data = etree.tostring(tree, encoding='UTF-8', xml_declaration=True, standalone=True)
                    changed_parts.append(item.filename)
            dest.writestr(item, data)
assert PATH.read_bytes() == original
PATH.write_bytes(output.getvalue())
assert hashlib.sha256(md.read_bytes()).hexdigest() == md_hash
with zipfile.ZipFile(PATH) as z:
    x = etree.fromstring(z.read('word/document.xml'))
    assert len(x.xpath('//m:oMath', namespaces=NS)) == 149
    assert not x.xpath('//w:instrText[contains(., "TOC")] | //w:fldSimple[contains(@w:instr,"TOC")]', namespaces=NS)
    sizes = set()
    for name in changed_parts:
        xml = etree.fromstring(z.read(name))
        sizes.update(xml.xpath('//w:sz/@w:val | //w:szCs/@w:val', namespaces=NS))
    assert sizes == {'28'}
manifest = {'backup': str(backup), 'contents_elements_removed': contents_removed,
            'font_points': 14, 'native_math': 149, 'markdown_unchanged_sha256': md_hash,
            'body_text_and_math_unchanged': True, 'changed_parts': changed_parts,
            'visual_review_complete': False}
(QA / 'verification.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(manifest, ensure_ascii=True))
