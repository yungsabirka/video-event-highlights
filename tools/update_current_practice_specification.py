"""Patch the current assignment, keeping user edits and DOCX formatting.

Only selected text nodes in document.xml change. This does not regenerate
the assignment from its old template or alter dates and personal details.
"""
from hashlib import sha256
import json
from pathlib import Path
from xml.dom import minidom
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'docs/practice/ТЗ_Саядов.docx'
WORK = ROOT / '.artifacts/specification-update'
STAGED = WORK / 'ТЗ_Саядов_перевірка.docx'
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'


def descendants(node, tag):
    return list(node.getElementsByTagNameNS(W, tag))


def direct(node, tag):
    return [child for child in node.childNodes if child.nodeType == child.ELEMENT_NODE
            and child.namespaceURI == W and child.localName == tag]


def text(node):
    return ''.join(t.firstChild.data if t.firstChild else '' for t in descendants(node, 't'))


def set_text(node, value, document):
    nodes = descendants(node, 't')
    assert nodes, 'Missing existing text slot'
    for index, target in enumerate(nodes):
        for child in list(target.childNodes):
            target.removeChild(child)
        if index == 0 and value:
            target.appendChild(document.createTextNode(value))


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    original = SOURCE.read_bytes()
    digest = sha256(original).hexdigest()
    backup = ROOT / '.artifacts/report-edits' / ('ТЗ_Саядов_before_update_' + digest[:12] + '.docx')
    if not backup.exists():
        backup.write_bytes(original)
    with ZipFile(SOURCE) as package:
        document = minidom.parseString(package.read('word/document.xml'))
        body = descendants(document, 'body')[0]
        paragraphs = direct(body, 'p')
        original_text = [text(p) for p in paragraphs]
        altered = set()
        topic = next(p for p in paragraphs if text(p).startswith('1. Тема дисертації'))
        topic_word = next(t for t in descendants(topic, 't')
                          if t.firstChild and t.firstChild.data == 'Розробка')
        topic_word.firstChild.data = 'Розроблення'
        altered.add(paragraphs.index(topic))
        replacements = [
            ('Мета практики',
             'Мета практики — сформувати теоретичну й методичну основу для розроблення системи та майбутніх експериментів. '
             'Проаналізувати задачу виявлення подій і виділення значущих фрагментів відео, визначити вимоги до результату та межі системи. '
             'Розглянути формування просторових ознак, часову агрегацію, увагу та просторово-часові моделі. '
             'Порівняти підходи ResNet-18 з temporal pooling, ResNet-18 з малим часовим Transformer, X3D-S і SlowFast-R50 та обґрунтувати їх використання для подальшого дослідження. '
             'Розглянути принципи використання попередньо навчених моделей і вимоги до підготовки їхнього входу. '
             'Сформувати попередній алгоритм отримання оцінок у повному відеозаписі, визначення меж подій і підготовки добірки фрагментів. '
             'Підготувати структурну концепцію локальної системи, методику оцінювання якості, часу й пам’яті та план подальшої реалізації й експериментів. '
             'Узагальнити літературний огляд, можливі напрями розширення та результати теоретичної роботи у звіті з практики.'),
            ('Структурна схема локальної системи',
             'Структурна схема локальної системи аналізу відео. '
             'Схеми формування просторових ознак і вектора кадру, часового усереднення та уваги, архітектур ResNet, X3D і SlowFast. '
             'Ілюстрація просторово-часового об’єму та роботи фільтра. Порівняльна таблиця чотирьох підходів. '
             'Схема переходу від оцінок відеокліпів до інтервалів подій і добірки фрагментів. '
             'Ілюстрації принципів оцінювання якості та таблиця показників обчислювальної ефективності.'),
            ('Стаття або тези доповіді',
             'Стаття або тези доповіді за тематикою автоматичного виявлення подій та виділення значущих фрагментів відео на основі просторово-часових моделей. '
             'Остаточну назву й дослідницький внесок визначити після аналізу літератури та фактичних результатів майбутніх експериментів.'),
        ]
        for prefix, replacement in replacements:
            matches = [p for p in paragraphs if text(p).startswith(prefix)]
            assert len(matches) == 1, prefix
            set_text(matches[0], replacement, document)
            altered.add(paragraphs.index(matches[0]))
        table = descendants(body, 'tbl')[0]
        rows = direct(table, 'tr')
        original_rows = [[text(c) for c in direct(row, 'tc')] for row in rows]
        assert len(rows) == 13, len(rows)
        for index, row in enumerate(rows[1:], 1):
            cells = direct(row, 'tc')
            assert len(cells) == 4
            set_text(cells[0], str(index), document)
            stage = text(cells[1])
            if stage.startswith('Проаналізувати предметну область'):
                set_text(cells[1], 'Постановка задачі та визначення вимог до системи', document)
            elif stage == 'Вивчення transfer learning за обмежених ресурсів':
                set_text(cells[1], 'Вивчення принципів використання попередньо навчених моделей', document)
            elif stage == 'Вивчення часової локалізації та виділення фрагментів':
                set_text(cells[1], 'Визначення часових меж подій та підготовка відеофрагментів', document)
            elif stage == 'Захист дисертації':
                set_text(cells[1], 'Подання магістерської дисертації', document)
                set_text(cells[3], '', document)
        new_rows = [[text(c) for c in direct(row, 'tc')] for row in rows]
        assert [row[2] for row in original_rows] == [row[2] for row in new_rows], 'Dates changed'
        assert next(row for row in new_rows if row[2] == '19 жовтня 2026')[3] == 'Виконано'
        assert new_rows[-1] == ['12', 'Подання магістерської дисертації', '15 грудня 2026', '']
        assert [row[3] for row in original_rows[:-1]] == [row[3] for row in new_rows[:-1]]
        for index, paragraph in enumerate(paragraphs):
            if index not in altered:
                assert text(paragraph) == original_text[index], index
        with ZipFile(STAGED, 'w') as output:
            for entry in package.infolist():
                output.writestr(entry, document.toxml(encoding='UTF-8')
                    if entry.filename == 'word/document.xml' else package.read(entry.filename))

    with ZipFile(SOURCE) as old, ZipFile(STAGED) as updated:
        assert updated.testzip() is None
        previous = minidom.parseString(old.read('word/document.xml'))
        current = minidom.parseString(updated.read('word/document.xml'))
        for tag in ('p', 'r', 't', 'tbl', 'tr', 'tc', 'sectPr'):
            assert len(descendants(previous,tag)) == len(descendants(current,tag)), tag
        for tag in ('pPr', 'rPr', 'tblPr', 'tblGrid', 'tcPr', 'sectPr'):
            assert [n.toxml() for n in descendants(previous,tag)] == [n.toxml() for n in descendants(current,tag)], tag
        for name in old.namelist():
            if name != 'word/document.xml':
                assert old.read(name) == updated.read(name), name
    assert SOURCE.read_bytes() == original
    (WORK/'verification.json').write_text(json.dumps({
        'source':str(SOURCE),'source_sha256':digest,'backup':str(backup),
        'staged':str(STAGED),'staged_sha256':sha256(STAGED.read_bytes()).hexdigest(),
        'checks':'unchanged structure, dates, styles, package parts and user-approved October 19 completion',
        'calendar':new_rows},ensure_ascii=False,indent=2),encoding='utf-8')
    print('Prepared staged revision; verified formatting, dates, 12 numbered stages and October 19 completion.')


if __name__ == '__main__':
    main()
