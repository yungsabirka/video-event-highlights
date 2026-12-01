"""Restore recorded TeX in current reports without replacing later prose edits.

Only expressions whose original converted spans still match are restored.
Snapshots are used for provenance, never as replacement document content.
"""
from pathlib import Path
import argparse
import difflib
import hashlib
import json
import re

from format_report_inline_math import format_document, move_complex_prose, native_math

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".artifacts" / "math-format"
PROTECTED = r"(```[^\n]*\n.*?\n```|\$\$.*?\$\$|`[^`\n]+`)"


def heading_slug(title):
    return re.sub(r"[^\w\s-]", "", title.lower()).replace(" ", "-")


def format_preview_document(text):
    """Use double dollars in prose and native Markdown heading navigation."""
    segments = re.split(PROTECTED, text, flags=re.S)
    for index in range(0, len(segments), 2):
        segments[index] = re.sub(r"(?<!\$)\$([^\n$]+)\$(?!\$)",
                                 lambda m: "$$" + m[1] + "$$", segments[index])
    text = "".join(segments)
    anchors = {}
    for match in re.finditer(r'^<a id="([^"]+)"></a>\n\n([^\n]+)', text, re.M):
        key, following = match.groups()
        if following.startswith("#"):
            anchors[key] = "#" + heading_slug(following.lstrip("# "))
        else:
            link = re.search(r"\[[^\]]+\]\((https?://[^)]+)\)", following)
            if not link:
                raise ValueError(f"No destination for anchor {key}")
            anchors[key] = link[1]
    text = re.sub(r'(?m)^<a id="[^"]+"></a>\n\n', "", text)
    for key, destination in anchors.items():
        text = text.replace("](#" + key + ")", "](" + destination + ")")
    return text


def converted_spans(original):
    segments = re.split(PROTECTED, move_complex_prose(original), flags=re.S)
    output, spans = [], []
    offset = 0
    for index, segment in enumerate(segments):
        if index % 2:
            output.append(segment)
            offset += len(segment)
            continue
        cursor = 0
        for match in re.finditer(r"(?<!\$)\$([^\n$]+)\$(?!\$)", segment):
            prefix = segment[cursor:match.start()]
            output.append(prefix)
            offset += len(prefix)
            converted = "`" + native_math(match[1]) + "`"
            spans.append((offset, offset + len(converted), match[1]))
            output.append(converted)
            offset += len(converted)
            cursor = match.end()
        output.append(segment[cursor:])
        offset += len(segment) - cursor
    baseline = "".join(output)
    assert baseline == format_document(original)[0]
    return baseline, spans


def prepare(row):
    path = Path(row["file"])
    current = path.read_text(encoding="utf-8")
    original = Path(row["snapshot"]).read_text(encoding="utf-8")
    baseline, spans = converted_spans(original)
    baseline_lines = baseline.splitlines(keepends=True)
    current_lines = current.splitlines(keepends=True)
    def offsets(lines):
        values = [0]
        for line in lines:
            values.append(values[-1] + len(line))
        return values
    left, right = offsets(baseline_lines), offsets(current_lines)
    matches = difflib.SequenceMatcher(None, baseline_lines, current_lines,
                                     autojunk=False).get_matching_blocks()
    blocks = [(left[b.a], right[b.b], left[b.a + b.size] - left[b.a]) for b in matches]
    edits = []
    for start, end, tex in spans:
        containing = next((block for block in blocks
                           if block[0] <= start and end <= block[0] + block[2]), None)
        if containing is None:
            raise ValueError(f"Edited math needs individual review: {path.name}: {tex}")
        target_start = containing[1] + start - containing[0]
        target_end = target_start + end - start
        assert current[target_start:target_end] == baseline[start:end]
        edits.append((target_start, target_end, "$$" + tex + "$$"))
    restored = current
    for start, end, replacement in reversed(edits):
        restored = restored[:start] + replacement + restored[end:]
    # Prove that restoring TeX changed only the recorded expression spans.
    expected = []
    cursor = 0
    for start, end, replacement in edits:
        expected.extend((current[cursor:start], replacement))
        cursor = end
    expected.append(current[cursor:])
    assert restored == "".join(expected)
    final = format_preview_document(restored)
    fences = lambda s: re.findall(r"```[^\n]*\n.*?\n```", s, flags=re.S)
    assert fences(current) == fences(final), "Code changed"
    assert re.findall(r"\\tag\{[^}]+\}", current) == re.findall(r"\\tag\{[^}]+\}", final)
    assert re.findall(r"!\[[^\]]*\]\([^)]+\)", current) == re.findall(r"!\[[^\]]*\]\([^)]+\)", final)
    assert re.findall(r"(?m)^#+ .+$", current) == re.findall(r"(?m)^#+ .+$", final)
    assert '<a id="' not in final
    return path, current, final, len(edits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    rows = json.loads((WORK / "applied.json").read_text(encoding="utf-8"))
    prepared = [prepare(row) for row in rows]
    results = []
    for path, current, final, count in prepared:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        snapshot = WORK / (path.stem + "_before_double_dollars_" + digest[:10] + ".md")
        if args.apply:
            if not snapshot.exists():
                snapshot.write_bytes(path.read_bytes())
            path.write_text(final, encoding="utf-8")
        results.append({"file": str(path), "restored_inline_tex": count,
                        "removed_html_anchors": len(re.findall(r'^<a id=', current, re.M)),
                        "snapshot": str(snapshot), "content_checks": "passed"})
    if args.apply:
        (WORK / "double_dollars_applied.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=True, indent=2))
