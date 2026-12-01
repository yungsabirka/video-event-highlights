"""Prepare a separate practice diary revision and verify its DOCX structure."""

from hashlib import sha256
from pathlib import Path
from textwrap import wrap
from xml.dom import minidom
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/practice/templates/Щоденник_мп_2026_old.docx"
TARGET = ROOT / "docs/practice/Щоденник_мп_2026_нова_тема_редакція.docx"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
TOPIC = "Розроблення системи автоматичного виявлення подій та виділення значущих фрагментів відео на основі просторово-часових моделей"

# The user confirmed completion of the theoretical practice program.
# This does not mark later experiments or the thesis as completed.
RECORDS = [
    "Проаналізовано задачі класифікації відеокліпів, розпізнавання подій, часової локалізації та формування відеодобірок. Сформульовано постановку задачі, основні поняття й межі майбутньої системи.",
    "Опрацьовано принципи згорткових мереж і ResNet, отримання просторових ознак кадрів та використання попередньо навчених ваг. Описано базовий підхід ResNet-18 із часовим усередненням ознак і його обмеження.",
    "Вивчено temporal pooling, CNN + LSTM, self-attention, позиційну інформацію та часовий Transformer. Розглянуто TimeSformer; обґрунтовано часовий модуль на ознаках ResNet-18 і його відмінність від повного відеотрансформера.",
    "Опрацьовано просторово-часові згорткові підходи I3D, X3D та SlowFast. Порівняно способи врахування часу, структуру входу, складність і можливості адаптації. Підготовлено порівняльну таблицю та обґрунтовано вибір X3D-S і SlowFast-R50.",
    "Вивчено transfer learning, заморожування екстракторів, кешування ознак, навчання класифікаторів і часткове донавчання. Розглянуто mixed precision, малі пакети та накопичення градієнтів. Складено план адаптації моделей за обмежених ресурсів.",
    "Проаналізовано ковзні вікна, впевненість моделі, об’єднання спрацювань і temporal NMS. Розглянуто ActionFormer та принципи визначення часових меж і контексту подій. Сформовано попередній алгоритм пошуку подій і виділення фрагментів.",
    "Вивчено метрики класифікації та часової локалізації, дисбаланс класів і аналіз помилок. Сформовано попередній протокол порівняння з поділом за незалежними відеозаписами, повторними запусками та обліком часу й пам’яті.",
    "Вивчено декодування, монтаж, FastAPI, MLflow і Docker, принципи FP16, ONNX та INT8, можливості YOLO і ByteTrack. Підготовлено структурну схему системи, обмежений план оптимізації, узагальнений огляд літератури та звіт із практики. Програму теоретичної практики виконано повністю.",
]
ASSIGNMENT = (
    "Зміст__Опрацювати наукові джерела щодо розпізнавання подій, часової локалізації та виділення значущих фрагментів відео. "
    "Вивчити просторові ознаки, часову агрегацію й увагу, просторово-часові згорткові моделі; порівняти ResNet-18 з temporal pooling, ResNet-18 з часовим Transformer, X3D-S і SlowFast-R50. "
    "Проаналізувати transfer learning та адаптацію моделей за обмежених обчислювальних ресурсів. "
    "Сформулювати постановку задачі, попередній алгоритм пошуку подій і формування добірки, принципи оцінювання якості та витрат. "
    "Підготувати огляд літератури, порівняльну таблицю підходів, структурну схему локальної системи, попередній план експериментів і звіт із практики. "
    "Розглянути можливі напрями оптимізації та розширення системи."
)


def children(node, name):
    return [e for e in node.childNodes if e.nodeType == e.ELEMENT_NODE and e.namespaceURI == W and e.localName == name]


def elements(node, name):
    return list(node.getElementsByTagNameNS(W, name))


def text(node):
    return "".join(e.firstChild.data if e.firstChild else "" for e in elements(node, "t"))


def replace(doc, paragraph, value, left=False):
    runs = children(paragraph, "r")
    run = doc.createElementNS(W, "w:r")
    if runs:
        properties = children(runs[0], "rPr")
        if properties:
            run.appendChild(properties[0].cloneNode(True))
    for child in list(paragraph.childNodes):
        if child.nodeType == child.ELEMENT_NODE and child.namespaceURI == W and child.localName != "pPr":
            paragraph.removeChild(child)
    if value:
        node = doc.createElementNS(W, "w:t")
        node.setAttribute("xml:space", "preserve")
        node.appendChild(doc.createTextNode(value))
        run.appendChild(node)
    paragraph.appendChild(run)
    if left:
        alignment = children(children(paragraph, "pPr")[0], "jc")
        if alignment:
            alignment[0].setAttribute("w:val", "left")


def main():
    if TARGET.exists():
        raise FileExistsError("Output already exists; preserve user edits and use a new revision.")
    original_hash = sha256(SOURCE.read_bytes()).hexdigest()
    with ZipFile(SOURCE) as source_zip:
        doc = minidom.parseString(source_zip.read("word/document.xml"))
        rows = children(elements(doc, "tbl")[0], "tr")

        def cell(row, column):
            return children(rows[row], "tc")[column]

        cover = children(cell(0, 1), "p")
        replace(doc, cover[21], "з «____» ____________ 20__ р. по «____» ____________ 20__ р., враховуючи проїзд.")
        replace(doc, cover[32], "«____» ____________ 20__ р.              «____» ____________ 20__ р.")
        task = children(cell(6, 1), "p")
        replace(doc, task[2], "Тема ___" + TOPIC)
        replace(doc, task[4], ASSIGNMENT)
        count = 0
        # Booklet pages 4, 5, 6, 7; XML table order differs from reading order.
        for row, column in [(9, 0), (9, 1), (6, 0), (3, 1)]:
            paragraphs = children(cell(row, column), "p")
            headers = [i for i, p in enumerate(paragraphs) if "тиждень практики" in text(p)]
            for index, start in enumerate(headers):
                count += 1
                replace(doc, paragraphs[start], f"{count} тиждень практики")
                end = headers[index + 1] if index + 1 < len(headers) else len(paragraphs)
                date_header = next(i for i in range(start, end) if "Записи про виконання завдання" in text(paragraphs[i]))
                slots = [i for i in range(date_header + 1, end) if text(paragraphs[i]).strip() and set(text(paragraphs[i]).strip()) == {"_"}]
                lines = wrap("________  " + RECORDS[count - 1], width=62, break_long_words=False, break_on_hyphens=False)
                assert len(lines) <= len(slots), (count, len(lines), len(slots))
                for i, slot in enumerate(slots):
                    replace(doc, paragraphs[slot], lines[i] if i < len(lines) else "", left=True)
        assert count == 8
        with ZipFile(TARGET, "w") as target_zip:
            for entry in source_zip.infolist():
                data = doc.toxml(encoding="UTF-8") if entry.filename == "word/document.xml" else source_zip.read(entry.filename)
                target_zip.writestr(entry, data)

    assert sha256(SOURCE.read_bytes()).hexdigest() == original_hash
    with ZipFile(SOURCE) as old_zip, ZipFile(TARGET) as new_zip:
        assert new_zip.testzip() is None
        assert old_zip.namelist() == new_zip.namelist()
        for name in old_zip.namelist():
            if name != "word/document.xml":
                assert old_zip.read(name) == new_zip.read(name), name
        old = minidom.parseString(old_zip.read("word/document.xml"))
        new = minidom.parseString(new_zip.read("word/document.xml"))
        for tag in ["tbl", "tr", "tc", "p", "sectPr"]:
            assert len(elements(old, tag)) == len(elements(new, tag)), tag
        full = " ".join(text(p) for p in elements(new, "p"))
        for removed in ["Stockfish", "NLP", "шахов", "серпня 2026", "жовтня 2026"]:
            assert removed not in full, removed
        for retained in ["Саядов Сабір Ісмаіл огли", "Булах Б.В.", "Харитонов Олександр Дмитрович", "Єфремов К.В.", TOPIC]:
            assert retained in full, retained
        for row, column in [(0, 0), (3, 0)]:
            a = children(elements(old, "tbl")[0], "tr")[row]
            b = children(elements(new, "tbl")[0], "tr")[row]
            assert children(a, "tc")[column].toxml() == children(b, "tc")[column].toxml()
    print("Created:", TARGET)
    print("Verified: ZIP/XML, 8 weekly records, original unchanged, table and paragraphs preserved, personnel and blank dates, feedback unchanged.")
    print("Source SHA256:", original_hash)


if __name__ == "__main__":
    main()
