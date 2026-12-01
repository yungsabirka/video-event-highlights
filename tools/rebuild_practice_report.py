"""One-time guarded assembly of the approved four-chapter report revision.

After assembly, edit the main Markdown file directly. Internal chapter drafts
must never replace subsequent user edits or become an independent master.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re

from restore_report_tex_math import heading_slug

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / 'writing' / '_build' / 'practice_revision_2026-10-11'
TARGET = ROOT / 'writing' / 'Звіт_практики.md'
BASELINE = ROOT / '.artifacts/report-edits/Звіт_практики_before_four_chapters_a59bab85e8a7.md'


def assemble():
    source = TARGET.read_text(encoding='utf-8')
    if TARGET.read_bytes() != BASELINE.read_bytes():
        raise SystemExit('The main report has changed. Preserve user edits and edit the current Markdown directly.')
    intro = source.split('# ВСТУП\n',1)[1].split('# 1 ',1)[0].strip()
    bibliography = source.split('# ДЖЕРЕЛА ІНФОРМАЦІЇ\n',1)[1].strip()
    bibliography = bibliography.replace('таблиці 1 і 3: побудова блоків', 'рисунок 1, таблиці 1 і 3: побудова блоків')
    chapters = [(BUILD/name).read_text(encoding='utf-8').strip() for name in
                ('chapter_1.md','chapter_2a.md','chapter_2b.md','chapter_3.md','chapter_4.md')]
    body = '# ВСТУП\n\n' + intro + '\n\n' + '\n\n'.join(chapters)
    body += '\n\n# ДЖЕРЕЛА ІНФОРМАЦІЇ\n\n' + bibliography + '\n'
    toc = ['# ЗМІСТ','']
    for level,title in re.findall(r'(?m)^(#{1,2}) (.+)$',body):
        toc.append(('  ' if level=='##' else '') + '- [' + title + '](#' + heading_slug(title) + ')')
    result = '\n'.join(toc) + '\n\n' + body
    assert result.split('# ВСТУП\n',1)[1].split('# 1 ',1)[0].strip() == intro
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply',action='store_true')
    args = parser.parse_args()
    result = assemble()
    output = TARGET if args.apply else BUILD/'report_preview.md'
    output.write_text(result,encoding='utf-8')
    if args.apply:
        (BUILD/'assembly_state.json').write_text(json.dumps({
            'main_file':str(TARGET),'sha256':hashlib.sha256(TARGET.read_bytes()).hexdigest(),
            'stage':'initial revision assembly only; current Markdown is the master'},indent=2),encoding='utf-8')
    print('Assembled',len(result),'characters in',output)
