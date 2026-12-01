"""Update the practice assignment in one DOCX, preserving its template."""

from hashlib import sha256
from pathlib import Path
import re
from xml.dom import minidom
from zipfile import ZipFile

from prepare_practice_diary import TOPIC, children, elements, replace, text

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/practice/templates/ТЗ_Саядов_OLD.docx"
TARGET = ROOT / "docs/practice/ТЗ_Саядов.docx"

CONTENT = {
    11: "«___» ____________ 20__ р.",
    19: "Процес автоматичного виявлення подій та виділення значущих фрагментів відео на основі аналізу просторових і часових ознак із використанням попередньо навчених моделей.",
    22: "Тема магістерської дисертації; погоджений план теоретичної підготовки; вимоги до структури та змісту звіту з практики й перших розділів дисертації; наукові статті та офіційна документація щодо розпізнавання подій у відео, просторово-часових моделей, часового моделювання й уваги, transfer learning, часової локалізації, оцінювання якості та обчислювальних витрат; початкова концепція локальної системи аналізу відео.",
    25: "Мета практики — сформувати теоретичну основу для розроблення системи та майбутніх експериментів. Проаналізувати задачі розпізнавання подій, часової локалізації та формування відеодобірок. Вивчити просторові ознаки, часову агрегацію й увагу, просторово-часові згорткові моделі. Порівняти підходи ResNet-18 з temporal pooling, ResNet-18 з часовим Transformer, X3D-S і SlowFast-R50. Дослідити принципи використання попередньо навчених моделей, заморожування екстракторів, кешування ознак і часткового донавчання за обмежених ресурсів. Сформулювати постановку задачі та попередній алгоритм пошуку подій і виділення фрагментів. Визначити принципи оцінювання якості, часу й пам’яті та сформувати попередній план експериментів. Підготувати структурну схему локальної системи, огляд можливих напрямів оптимізації й розширення, літературний огляд і звіт із практики.",
    28: "Структурна схема локальної системи аналізу відео. Схеми отримання просторових ознак, часової агрегації та просторово-часової обробки. Порівняльна таблиця моделей і принципів їх адаптації. Схема попереднього алгоритму пошуку подій, часової постобробки та формування добірки фрагментів. Таблиця принципів оцінювання якості й обчислювальних витрат.",
    31: "Стаття або тези доповіді за тематикою виявлення подій у відео та адаптації попередньо навчених просторово-часових моделей за обмежених обчислювальних ресурсів. Остаточну назву й дослідницький внесок визначити після аналізу літератури та фактичних результатів майбутніх експериментів.",
    33: "8. Дата видачі завдання – «___» ____________ 20__ р.",
}
STAGES = [
    "Початок практики. Ознайомлення з нормативними документами",
    "Аналіз задач відео та постановка задачі дослідження",
    "Вивчення просторових ознак і базового підходу ResNet-18 з temporal pooling",
    "Вивчення часової інформації та уваги",
    "Аналіз просторово-часових згорткових моделей",
    "Вивчення transfer learning за обмежених ресурсів",
    "Вивчення часової локалізації та виділення фрагментів",
    "Формування попередньої методики оцінювання й плану експериментів",
    "Формування структурної схеми локальної системи. Огляд напрямів оптимізації та розширення",
    "Узагальнення огляду літератури та підготовка звіту з практики",
    "Захист дисертації",
]


def set_flag(doc, paragraph, name, value):
    pp = children(paragraph, "pPr")[0]
    found = children(pp, name)
    if found:
        node = found[0]
    else:
        node = doc.createElementNS("http://schemas.openxmlformats.org/wordprocessingml/2006/main", "w:" + name)
        existing = [e for e in pp.childNodes if e.nodeType == e.ELEMENT_NODE]
        before = next((e for e in existing if e.localName not in ["pStyle", "keepNext", "keepLines"]), None)
        if before:
            pp.insertBefore(node, before)
        else:
            pp.appendChild(node)
    node.setAttribute("w:val", str(value))


def main():
    if TARGET.exists():
        raise FileExistsError("Preserve the existing working DOCX rather than generating another version.")
    template_hash = sha256(SOURCE.read_bytes()).hexdigest()
    with ZipFile(SOURCE) as source_zip:
        doc = minidom.parseString(source_zip.read("word/document.xml"))
        body = elements(doc, "body")[0]
        nodes = [e for e in body.childNodes if e.nodeType == e.ELEMENT_NODE]
        original_text = {i: text(p) for i, p in enumerate(nodes) if p.localName == "p"}
        topic_pattern = re.compile(r"(?<=Тема дисертації «).*?(?=»)")
        topic_line, count = topic_pattern.subn(TOPIC, original_text[15], count=1)
        assert count == 1
        replacements = {15: topic_line, **CONTENT}
        for index, value in replacements.items():
            replace(doc, nodes[index], value)
        table = elements(doc, "tbl")[0]
        rows = children(table, "tr")
        assert len(rows) == len(STAGES) + 1
        for index, stage in enumerate(STAGES, 1):
            cells = children(rows[index], "tc")
            for column, value in enumerate([str(index), stage, "", ""]):
                replace(doc, children(cells[column], "p")[0], value)
        for index, row in enumerate(rows):
            rp = children(row, "trPr")[0]
            children(rp, "cantSplit")[0].setAttribute("w:val", "1")
            children(rp, "tblHeader")[0].setAttribute("w:val", "1" if index == 0 else "0")
            for cell in children(row, "tc"):
                for p in children(cell, "p"):
                    set_flag(doc, p, "keepNext", 0)
                    set_flag(doc, p, "keepLines", 1)
        # Keep field names with their content and the signature pair together.
        for index in [0, 1, 2, 3, 8, 9, 10, 12, 13, 14, 18, 21, 24, 27, 30, 34, 38, 39]:
            set_flag(doc, nodes[index], "keepNext", 1)
        for index in [15, 16, 19, 22, 25, 28, 31, 33]:
            set_flag(doc, nodes[index], "keepLines", 1)
        for index, value in original_text.items():
            if index not in replacements:
                assert text(nodes[index]) == value, index
        assert original_text[16] == text(nodes[16])  # submission deadline
        assert "15 грудня 2026" in text(nodes[16])
        full = " ".join(text(p) for p in elements(doc, "p"))
        for old_word in ["NLP", "LLM", "Stockfish", "FEN", "PGN", "шахов", "06 червня", "вересня 2026", "жовтня 2026", "серпня 2026", "cерпня 2026"]:
            assert old_word not in full, old_word
        for index, row in enumerate(rows[1:], 1):
            cells = children(row, "tc")
            assert text(cells[0]) == str(index)
            assert not text(cells[2]).strip()
            assert not text(cells[3]).strip()
        with ZipFile(TARGET, "w") as output:
            for entry in source_zip.infolist():
                output.writestr(entry, doc.toxml(encoding="UTF-8") if entry.filename == "word/document.xml" else source_zip.read(entry.filename))

    assert sha256(SOURCE.read_bytes()).hexdigest() == template_hash
    with ZipFile(SOURCE) as original, ZipFile(TARGET) as saved:
        assert saved.testzip() is None
        old = minidom.parseString(original.read("word/document.xml"))
        new = minidom.parseString(saved.read("word/document.xml"))
        for tag in ["tbl", "tr", "tc", "p", "sectPr"]:
            assert len(elements(old, tag)) == len(elements(new, tag)), tag
        for tag in ["tblGrid", "tblPr", "sectPr"]:
            assert elements(old, tag)[0].toxml() == elements(new, tag)[0].toxml(), tag
        for name in original.namelist():
            if name != "word/document.xml":
                assert original.read(name) == saved.read(name), name
        assert "Саядову Сабіру Ісмаіл огли" in full
        assert "Булах Богдан Вікторович, к.т.н" in full
        assert "Вадим МУХІН" in full
    print("Created:", TARGET)
    print("Verified: eight numbered fields, calendar with 11 numbered stages, blank dates and remarks, unchanged personnel, deadline, structure, table widths, template hash and other DOCX parts.")


if __name__ == "__main__":
    main()
