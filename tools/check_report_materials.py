"""Read-only quality checks for the two Markdown documents and toy figures."""
from pathlib import Path
import ast
import json
import math
import re

ROOT = Path(__file__).resolve().parents[1]
REPORTS = [ROOT / "writing" / "Звіт_практики.md",
           ROOT / "writing" / "Навчальний_звіт_про_аналіз_відео.md"]
known = {s["id"] for s in json.loads((ROOT / "research" / "source_catalog.json").read_text(encoding="utf-8"))}
summary = []
errors = []
for path in REPORTS:
    text = path.read_text(encoding="utf-8")
    blocks = re.findall(r"```([^\n]*)\n(.*?)\n```", text, flags=re.S)
    prose = re.sub(r"```[^\n]*\n.*?\n```", "", text, flags=re.S)
    if len(re.findall(r"(?m)^```", text)) != 2*len(blocks):
        errors.append(f"Unbalanced code fences: {path.name}")
    if len(re.findall(r"(?m)^\$\$\s*$", prose)) % 2:
        errors.append(f"Unbalanced display math: {path.name}")
    preview_prose = re.sub(r"\$\$.*?\$\$", "", prose, flags=re.S)
    preview_prose = re.sub(r"`[^`\n]*`", "", preview_prose)
    unsupported_inline_math = re.findall(r"(?<!\$)\$([^\n$]+)\$(?!\$)", preview_prose)
    if unsupported_inline_math:
        errors.append(f"Inline dollar mathematics unsupported by chat file preview: {path.name}")
    if re.search(r'<a\s+id=', preview_prose):
        errors.append(f"Raw HTML anchor visible in chat preview: {path.name}")
    headings = re.findall(r"(?m)^#+ (.+)$", prose)
    slugs = {re.sub(r"[^\w\s-]", "", title.lower()).replace(" ", "-") for title in headings}
    for fragment in re.findall(r"\]\(#([^)]+)\)", prose):
        if fragment not in slugs:
            errors.append(f"Missing Markdown heading destination #{fragment}: {path.name}")
    if re.search(r"(?m)^(<<<<<<<|=======|>>>>>>>)", text):
        errors.append(f"Conflict marker: {path.name}")
    if "[ПОТРІБНА ПЕРЕВІРКА]" in text or "TODO" in text:
        errors.append(f"Unresolved placeholder: {path.name}")
    images = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    for img in images:
        if not Path(img).is_file():
            errors.append(f"Missing image {img}")
    used = set(re.findall(r"\bS\d+\b", prose))
    if path.name == "Звіт_практики.md":
        citation_body, bibliography = re.split(r"(?m)^# (?:ДЖЕРЕЛА(?: ІНФОРМАЦІЇ)?|ПЕРЕЛІК ДЖЕРЕЛ ПОСИЛАННЯ)\s*$", prose, maxsplit=1)
        citation_body = re.sub(r"\$\$.*?\$\$", "", citation_body, flags=re.S)
        if re.search(r"\[\d+,\s*(?:розд\.|с\.|стор\.|п\.|розділ|табл\.|рис\.)", citation_body) or re.search(r"\[\d+\]\s*\(п\.", citation_body):
            errors.append("Citation locators in official report; use plain numeric brackets")
        numbers = set(re.findall(r"\[(\d+)(?:,[^\]\n]*)?\]", citation_body))
        entries = re.findall(r"(?m)^(\d+)\. ", bibliography)
        if numbers - set(entries):
            errors.append(f"Citation absent from bibliography: {numbers-set(entries)}")
        if len(entries) != len(set(entries)):
            errors.append("Duplicate bibliography numbers")
        if used:
            errors.append("Legacy S citation identifiers in official report")
        mapping_path = ROOT / "research" / "practice_bibliography.json"
        if mapping_path.exists():
            source_map = {str(item['number']): item['source_id'] for item in json.loads(mapping_path.read_text(encoding='utf-8'))}
            used.update(source_map[number] for number in numbers if number in source_map)
            if numbers - set(source_map):
                errors.append("Missing stable source mapping for official bibliography")
            first = list(dict.fromkeys(re.findall(r"\[(\d+)\]", citation_body)))
            if first != entries:
                errors.append("Official bibliography differs from order of first citation")
        else:
            used.update("S" + number for number in numbers)
    if used - known:
        errors.append(f"Unknown source IDs {used-known}: {path.name}")
    for language, code in blocks:
        if language.strip() == "python":
            try:
                ast.parse(code)
            except SyntaxError as err:
                errors.append(f"Python syntax: {path.name}: {err}")
    tags = re.findall(r"\\tag\{([^}]+)\}", prose)
    if len(tags) != len(set(tags)):
        errors.append(f"Duplicate equation tags: {path.name}")
    if path.name == "Звіт_практики.md":
        main = re.findall(r"(?m)^# ([1-4]) ", prose)
        sub = re.findall(r"(?m)^## ([1-4]\.\d+) ", prose)
        expected_sub = [f"{chapter}.{index}" for chapter, count in enumerate([4,7,3,4],1)
                        for index in range(1,count+1)]
        if main != [str(i) for i in range(1,5)] or sub != expected_sub:
            errors.append("Official report structure differs from 4 chapters / 18 ordered subsections")
        if re.search(r"(?i)заморож|кешув|донавчан|розроблено автором|адаптовано за|власн(?:ий|а) (?:схема|графік)", prose):
            errors.append("Unrequested adaptation details or authorship labels in official report")
        captions = re.findall(r"(?m)^Рисунок (\d+\.\d+) [—-] .+$", prose)
        if len(captions) != len(images) or len(captions) != len(set(captions)):
            errors.append("Figure captions differ from images or repeat numbering")
        for chapter in main:
            group = [int(n.split('.')[1]) for n in captions if n.startswith(chapter+'.')]
            if group != list(range(1,len(group)+1)):
                errors.append(f"Nonsequential figure numbers in chapter {chapter}")
        if re.search(r"(?i)RTX|2060|6\s*(?:GB|ГБ)|бюджет|грив|долар|євро", prose):
            errors.append("Personal hardware or financial wording in official report")
    else:
        main = re.findall(r"(?m)^## (\d+)\. ", prose)
        if main != [str(i) for i in range(1,14)]:
            errors.append("Learning document differs from 13 ordered chapters")
    # Count ordinary Ukrainian words, excluding display formulas and bibliography/code.
    body = re.split(r"(?m)^# ДЖЕРЕЛА|^# ПЕРЕЛІК ДЖЕРЕЛ ПОСИЛАННЯ|^## Джерела та місця", prose)[0]
    body = re.sub(r"\$\$.*?\$\$", "", body, flags=re.S)
    body = re.sub(r"\$[^\n$]+\$", "", body)
    uk_words = re.findall(r"[А-Яа-яІіЇїЄєҐґ]+(?:[’'-][А-Яа-яІіЇїЄєҐґ]+)*", body)
    table_headers = re.findall(r"(?m)^\|\s*:?-{3,}", prose)
    summary.append({"file": path.name, "characters": len(text), "ukrainian_words_body": len(uk_words),
                    "numbered_equations": len(tags), "image_references": len(images),
                    "tables": len(table_headers), "mermaid_blocks": sum(lang=="mermaid" for lang,_ in blocks),
                    "display_math_blocks": len(re.findall(r"(?m)^\$\$\s*$", prose))//2,
                    "inline_double_dollar_math": len(re.findall(r"\$\$[^\n$]+\$\$", prose)),
                    "unsupported_inline_math": len(unsupported_inline_math),
                    "python_blocks_checked_without_execution": sum(lang=="python" for lang,_ in blocks),
                    "source_ids": sorted(used, key=lambda x:int(x[1:]))})

manifest = json.loads((ROOT / "writing" / "assets" / "figure_manifest.json").read_text(encoding="utf-8"))
for item in manifest:
    assert not item["experimental_results"]
    if item["id"] == "attention_weights":
        for row in item["numbers"]["weights"]:
            assert math.isclose(sum(row), 1.0, abs_tol=1e-12)
    if item["id"] == "precision_recall":
        assert math.isclose(item["numbers"]["interpolated_ap"], 34/45, abs_tol=1e-12)
    if item["id"] == "temporal_pooling":
        values = item["numbers"]
        assert sum(values["a"])/4 == sum(values["b"])/4 == values["mean"] == 1.5
result = {"reports": summary, "source_cards": len(list((ROOT / "research" / "notes").glob("S*.md"))),
          "figure_pairs": len(manifest), "errors": errors,
          "scope": "Markdown structure, existing images, syntax and toy arithmetic; not model experiments or DOCX pagination"}
target = ROOT / "writing" / "_build" / "quality_check.json"
target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=True, indent=2))
raise SystemExit(bool(errors))
