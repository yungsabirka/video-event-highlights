"""Stabilize the existing diary booklet without rewriting its content."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
from xml.dom import minidom
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/practice/Щоденник_мп_2026_нова_тема_редакція.docx"
TARGET = ROOT / "docs/practice/Щоденник_мп_2026_нова_тема_форматування_v2.docx"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def children(node, name):
    return [e for e in node.childNodes if e.nodeType == e.ELEMENT_NODE and e.namespaceURI == W and e.localName == name]


def elements(node, name):
    return list(node.getElementsByTagNameNS(W, name))


def text(node):
    return "".join(e.firstChild.data if e.firstChild else "" for e in elements(node, "t"))


def add(doc, parent, name, **attributes):
    node = doc.createElementNS(W, "w:" + name)
    for key, value in attributes.items():
        node.setAttribute("w:" + key, str(value))
    parent.appendChild(node)
    return node


def paragraph(doc, value, size=24, alignment="left", bold=False, before=0, after=40, line=290, keep_next=False):
    p = doc.createElementNS(W, "w:p")
    pp = add(doc, p, "pPr")
    add(doc, pp, "keepNext", val=int(keep_next))
    add(doc, pp, "keepLines", val=1)
    add(doc, pp, "widowControl", val=1)
    add(doc, pp, "spacing", before=before, after=after, line=line, lineRule="exact")
    add(doc, pp, "ind", left=0, right=0, firstLine=0)
    add(doc, pp, "jc", val=alignment)
    run = add(doc, p, "r")
    rp = add(doc, run, "rPr")
    add(doc, rp, "rFonts", ascii="Times New Roman", hAnsi="Times New Roman", eastAsia="Times New Roman", cs="Times New Roman")
    add(doc, rp, "b", val=int(bold))
    add(doc, rp, "bCs", val=int(bold))
    add(doc, rp, "sz", val=size)
    add(doc, rp, "szCs", val=size)
    add(doc, rp, "lang", val="uk-UA")
    if value:
        node = add(doc, run, "t")
        node.setAttribute("xml:space", "preserve")
        node.appendChild(doc.createTextNode(value))
    return p


def read_weeks(cell):
    ps = children(cell, "p")
    headers = [i for i, p in enumerate(ps) if "тиждень практики" in text(p)]
    result = []
    for i, start in enumerate(headers):
        end = headers[i + 1] if i + 1 < len(headers) else len(ps)
        label = next(k for k in range(start, end) if "Записи про виконання завдання" in text(ps[k]))
        record = " ".join(text(p).strip() for p in ps[label + 1:end] if text(p).strip() and set(text(p).strip()) != {"_"})
        record = re.sub(r"^_+\s*", "", record)
        result.append((text(ps[start]), record))
    return result


def main():
    if TARGET.exists():
        raise FileExistsError("Preserve the existing output; use a new filename for another revision.")
    original_hash = sha256(SOURCE.read_bytes()).hexdigest()
    report = []
    with ZipFile(SOURCE) as source_zip:
        doc = minidom.parseString(source_zip.read("word/document.xml"))
        body = elements(doc, "body")[0]
        old_table = elements(doc, "tbl")[0]
        old_rows = children(old_table, "tr")
        section = deepcopy(children(body, "sectPr")[0])
        pairs = [(0, (8, 1)), (3, (2, 7)), (6, (6, 3)), (9, (4, 5))]
        expected = []
        for row, _ in pairs:
            for cell in children(old_rows[row], "tc"):
                if any("тиждень практики" in text(p) for p in children(cell, "p")):
                    expected.extend(record for _, record in read_weeks(cell))
        for node in list(body.childNodes):
            body.removeChild(node)

        for spread, (old_index, page_numbers) in enumerate(pairs):
            if spread:
                separator = paragraph(doc, "", size=2, after=0, line=20)
                pp = children(separator, "pPr")[0]
                # Explicit boundary, independent of paragraph count in preceding cells.
                node = doc.createElementNS(W, "w:pageBreakBefore")
                node.setAttribute("w:val", "1")
                pp.insertBefore(node, children(pp, "widowControl")[0])
                body.appendChild(separator)
            table = add(doc, body, "tbl")
            props = add(doc, table, "tblPr")
            add(doc, props, "tblW", w=16000, type="dxa")
            add(doc, props, "jc", val="center")
            add(doc, props, "tblInd", w=0, type="dxa")
            borders = add(doc, props, "tblBorders")
            for name in ["top", "left", "bottom", "right", "insideH"]:
                add(doc, borders, name, val="nil")
            add(doc, borders, "insideV", val="single", sz=4, color="000000")
            add(doc, props, "tblLayout", type="fixed")
            margins = add(doc, props, "tblCellMar")
            for name, width in [("top", 60), ("left", 160), ("bottom", 60), ("right", 160)]:
                add(doc, margins, name, w=width, type="dxa")
            grid = add(doc, table, "tblGrid")
            add(doc, grid, "gridCol", w=8000)
            add(doc, grid, "gridCol", w=8000)
            content_row = add(doc, table, "tr")
            rp = add(doc, content_row, "trPr")
            add(doc, rp, "cantSplit", val=1)
            add(doc, rp, "trHeight", val=10200, hRule="atLeast")

            for column, old_cell in enumerate(children(old_rows[old_index], "tc")):
                cell = add(doc, content_row, "tc")
                cp = add(doc, cell, "tcPr")
                add(doc, cp, "tcW", w=8000, type="dxa")
                add(doc, cp, "vAlign", val="top")
                old_ps = children(old_cell, "p")
                is_records = any("тиждень практики" in text(p) for p in old_ps)
                if is_records:
                    cell.appendChild(paragraph(doc, text(old_ps[0]), alignment="center", bold=True, after=180, keep_next=True))
                    for index, (heading, record) in enumerate(read_weeks(old_cell)):
                        cell.appendChild(paragraph(doc, heading, alignment="center", bold=True, before=1200 if index else 0, after=100, keep_next=True))
                        cell.appendChild(paragraph(doc, "Дати: ____________________", size=22, after=80, keep_next=True))
                        cell.appendChild(paragraph(doc, "Записи про виконання завдання", size=22, bold=True, after=100, keep_next=True))
                        cell.appendChild(paragraph(doc, record, after=100))
                else:
                    previous_blank = False
                    for p in old_ps:
                        value = text(p)
                        if not value.strip():
                            if not previous_blank:
                                cell.appendChild(paragraph(doc, "", size=2, after=0, line=80))
                            previous_blank = True
                            continue
                        previous_blank = False
                        is_title = value.strip() in {
                            "Відгук", "Висновок", "Щ О Д Е Н Н И К", "Р О З П О Р Я Д Ж Е Н Н Я",
                            "Порядок проходження практики", "Як вести щоденник", "Індивідуальне завдання з практики",
                        }
                        # Give long text a predictable font and spacing; preserve words.
                        size = 22 if (old_index == 0 and column == 1) or (old_index == 3 and column == 0) else 24
                        if value.strip() == "Щ О Д Е Н Н И К":
                            size = 28
                        alignment = "center" if is_title else "left"
                        cell.appendChild(paragraph(doc, value, size=size, alignment=alignment, bold=is_title, after=100 if is_title else 30, line=280 if size <= 24 else 340, keep_next=is_title))
                    while children(cell, "p") and not text(children(cell, "p")[-1]).strip():
                        cell.removeChild(children(cell, "p")[-1])
                report.append({"spread": spread + 1, "page": page_numbers[column], "width_twips": 7680, "paragraphs": [
                    {"text": text(p), "size": children(children(children(p, "r")[0], "rPr")[0], "sz")[0].getAttribute("w:val"),
                     "spacing": {name: children(children(p, "pPr")[0], "spacing")[0].getAttribute("w:" + name) for name in ["before", "after", "line"]}}
                    for p in children(cell, "p")
                ]})

            footer_row = add(doc, table, "tr")
            footer_props = add(doc, footer_row, "trPr")
            add(doc, footer_props, "cantSplit", val=1)
            add(doc, footer_props, "trHeight", val=320, hRule="atLeast")
            for number in page_numbers:
                cell = add(doc, footer_row, "tc")
                cp = add(doc, cell, "tcPr")
                add(doc, cp, "tcW", w=8000, type="dxa")
                add(doc, cp, "vAlign", val="center")
                cell.appendChild(paragraph(doc, str(number), size=22, alignment="center", after=0, line=240))

        body.appendChild(paragraph(doc, "", size=2, after=0, line=20))
        body.appendChild(section)
        new_text = " ".join(text(p) for p in elements(doc, "p"))
        for row, _ in pairs:
            for old_cell in children(old_rows[row], "tc"):
                if not any("тиждень практики" in text(p) for p in children(old_cell, "p")):
                    for p in children(old_cell, "p"):
                        if text(p).strip():
                            assert text(p) in new_text, text(p)
        for record in expected:
            assert record in new_text, record
        assert len(elements(doc, "tbl")) == 4
        assert len(elements(doc, "pageBreakBefore")) == 3
        assert len(elements(doc, "cantSplit")) == 8
        for boundary in elements(doc, "pageBreakBefore"):
            assert [e.localName for e in boundary.parentNode.childNodes if e.nodeType == e.ELEMENT_NODE][:4] == ["keepNext", "keepLines", "pageBreakBefore", "widowControl"]
        assert children(body, "sectPr")[0].toxml() == section.toxml()
        with ZipFile(TARGET, "w") as output:
            for entry in source_zip.infolist():
                data = doc.toxml(encoding="UTF-8") if entry.filename == "word/document.xml" else source_zip.read(entry.filename)
                output.writestr(entry, data)

    assert sha256(SOURCE.read_bytes()).hexdigest() == original_hash
    with ZipFile(SOURCE) as source_zip, ZipFile(TARGET) as output:
        assert output.testzip() is None
        minidom.parseString(output.read("word/document.xml"))
        for entry in source_zip.namelist():
            if entry != "word/document.xml":
                assert source_zip.read(entry) == output.read(entry), entry
    review = ROOT / "docs/practice/review"
    review.mkdir(exist_ok=True)
    (review / "diary_layout.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Created:", TARGET)
    print("Verified: all source wording and 8 records retained, 4 spread tables, 3 explicit breaks, unsplittable rows, page labels 8/1, 2/7, 6/3, 4/5, source unchanged.")


if __name__ == "__main__":
    main()
