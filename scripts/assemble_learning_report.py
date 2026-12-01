"""Assemble the sole reader-facing learning document and standardize math."""
from pathlib import Path
import hashlib
import json
import re
from restore_report_tex_math import format_preview_document

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "writing" / "_build"
parts = [(BUILD / name).read_text(encoding="utf-8") for name in
         ["learning_part1.md", "learning_part2.md", "learning_bibliography.md"]]
text = "\n\n".join(p.strip() for p in parts) + "\n"
text = text.replace("настінний час", "час від початку до завершення всього запуску")

# Preserve code literally; $ and $$ are the working Markdown math convention.
segments = re.split(r"(```[^\n]*\n.*?\n```)", text, flags=re.S)
for i in range(0, len(segments), 2):
    segments[i] = segments[i].replace(r"\[", "$$").replace(r"\]", "$$")
    segments[i] = segments[i].replace(r"\(", "$").replace(r"\)", "$")
text = "".join(segments)

toc = ["## Зміст\n\n", "- [Вступ і карта системи](#intro)\n"]
titles = re.findall(r"(?m)^## (\d+)\. (.+)$", text)
for number, title in titles:
    toc.append(f"- [{number}. {title}](#chapter-{number})\n")
toc.append("- [Джерела та місця ключових тверджень](#sources)\n\n")
text = text.replace("\n\n## Вступ.", "\n\n" + "".join(toc) + '<a id="intro"></a>\n\n## Вступ.', 1)
for number, title in titles:
    text = text.replace(f"## {number}. {title}", f'<a id="chapter-{number}"></a>\n\n## {number}. {title}', 1)
text = text.replace("## Джерела та місця ключових тверджень", '<a id="sources"></a>\n\n## Джерела та місця ключових тверджень', 1)

# Link stand-alone source IDs; leave existing descriptive links and bibliography intact.
head, bibliography = text.split('<a id="sources"></a>', 1)
head = re.sub(r"\[(S\d+)\](?!\()", lambda m: f"[{m[1]}](#source-{m[1].lower()})", head)
text = head + '<a id="sources"></a>' + bibliography

overview = """Початкова карта показує лише послідовність операцій. Назви технологій на докладнішому рисунку поступово набудуть змісту під час читання.

```mermaid
flowchart LR
    A[Відео] --> B[Підготовлені кадри]
    B --> C[Оцінки подій]
    C --> D[Часові межі]
    D --> E[Вибрані фрагменти]
    E --> F[Відеодобірка]
```

"""
text = text.replace("![Оглядова карта повної системи]", overview + "![Оглядова карта повної системи]", 1)
text = format_preview_document(text)
target = ROOT / "writing" / "Навчальний_звіт_про_аналіз_відео.md"
state_file = BUILD / "learning_assembly_state.json"
if target.exists() and state_file.exists():
    previous = json.loads(state_file.read_text(encoding="utf-8"))
    actual = hashlib.sha256(target.read_bytes()).hexdigest()
    if actual != previous["sha256"]:
        raise SystemExit("The main Markdown document has changed; edit it directly to preserve reader edits.")
target.write_text(text, encoding="utf-8")
state_file.write_text(json.dumps({"sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                      "main_file": target.name, "stage": "initial assembly only"}, indent=2), encoding="utf-8")
print(f"Assembled {len(titles)} chapters, {len(text)} characters in {target}")
