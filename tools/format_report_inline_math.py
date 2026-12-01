"""Historical native-math conversion, retained for restoring recorded TeX.

The preview renders display mathematics but leaves dollar-delimited inline
expressions literal. Keep display math and code untouched; use native Unicode
and compact inline notation for short expressions. Preserve source TeX in an
internal manifest and snapshots for eventual Word equation conversion.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".artifacts" / "math-format"
REPORTS = [ROOT / "writing" / "Навчальний_звіт_про_аналіз_відео.md",
           ROOT / "writing" / "Звіт_практики.md"]
SYMBOLS = {"alpha":"α", "beta":"β", "theta":"θ", "phi":"φ", "eta":"η",
           "delta":"δ", "Delta":"Δ", "tau":"τ", "rho":"ρ", "mu":"μ",
           "sigma":"σ", "pi":"π", "varepsilon":"ε", "epsilon":"ε",
           "ell":"ℓ", "times":" × ", "cdot":" · ", "in":" ∈ ",
           "approx":" ≈ ", "geq":" ≥ ", "ge":" ≥ ", "leq":" ≤ ",
           "le":" ≤ ", "odot":"⊙", "lfloor":"⌊", "rfloor":"⌋",
           "ldots":"…", "top":"ᵀ", "tanh":"tanh", "log":"log", "ln":"ln",
           "sum":"Σ", "max":"max", "cap":"∩", "cup":"∪"}
SUPERSCRIPTS = str.maketrans("0123456789+-()T", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁽⁾ᵀ")


def take_group(text, start):
    while start < len(text) and text[start].isspace():
        start += 1
    if text[start] != "{":
        if text[start] == "\\":
            match = re.match(r"\\[A-Za-z]+", text[start:])
            return match[0], start + len(match[0])
        return text[start], start + 1
    depth = 1
    end = start + 1
    while end < len(text) and depth:
        depth += (text[end] == "{") - (text[end] == "}")
        end += 1
    if depth:
        raise ValueError(f"Unclosed TeX group: {text}")
    return text[start+1:end-1], end


def bold_math(text):
    output = []
    for char in text:
        if "A" <= char <= "Z": output.append(chr(0x1D400 + ord(char)-ord("A")))
        elif "a" <= char <= "z": output.append(chr(0x1D41A + ord(char)-ord("a")))
        elif "0" <= char <= "9": output.append(chr(0x1D7CE + ord(char)-ord("0")))
        elif char == "ℓ": output.append("ℓ\u20d7")
        else: output.append(char)
    return "".join(output)


def native_math(tex):
    if tex in {"Q=UW_Q", "K=UW_K", "V=UW_V"}:
        return tex[0] + " = U · " + tex[3:]
    if tex == "Tr/f":
        return "T · r / f"
    # Preserve decimal commas while making tuple/interval boundaries explicit.
    # [10{,}5,14{,}5] must become [10,5; 14,5], never a four-item tuple.
    def separate_decimal_tuple(match):
        content = match[2].replace("{,}", "\uE000")
        content = content.replace(",", "; ").replace("\uE000", "{,}")
        return match[1] + content + match[3]
    tex = re.sub(r"([\[(])([^\[\]()]*\{,\}[^\[\()]*)([\])])", separate_decimal_tuple, tex)
    result = ""
    i = 0
    while i < len(tex):
        char = tex[i]
        if char == "\\":
            if i+1 < len(tex) and tex[i+1] in ",;! ":
                result += " " if tex[i+1] != "!" else ""
                i += 2
                continue
            match = re.match(r"\\([A-Za-z]+)", tex[i:])
            if not match:
                raise ValueError(f"Unknown TeX escape in {tex!r}")
            command = match[1]
            i += len(match[0])
            if command in {"mathbf", "boldsymbol", "mathrm", "mathsf", "mathcal", "mathbb",
                           "operatorname", "bar", "overline", "hat", "widetilde", "sqrt"}:
                arg, i = take_group(tex, i)
                value = native_math(arg)
                if command in {"mathbf", "boldsymbol"}: value = bold_math(value)
                elif command == "mathbb": value = {"R":"ℝ"}.get(value, value)
                elif command == "mathcal": value = {"L":"ℒ", "A":"𝒜"}.get(value, value)
                elif command in {"bar", "overline", "hat", "widetilde"}:
                    accent = {"bar":"\u0304", "overline":"\u0304", "hat":"\u0302", "widetilde":"\u0303"}[command]
                    value = unicodedata.normalize("NFC", value + accent)
                elif command == "sqrt": value = "√(" + value + ")"
                result += value
            elif command in SYMBOLS:
                result += SYMBOLS[command]
            else:
                raise ValueError(f"Unsupported inline command {command!r} in {tex!r}")
        elif char in "_^":
            arg, i = take_group(tex, i+1)
            value = native_math(arg)
            if char == "^":
                if all(c in "0123456789+-()Tᵀ" for c in value):
                    result += value.translate(SUPERSCRIPTS)
                else:
                    result += "^(" + value + ")"
            else:
                result += "_" + (value if re.fullmatch(r"[^\W_]+|[+−-]", value) else "(" + value + ")")
        elif char == "{":
            arg, i = take_group(tex, i)
            result += native_math(arg)
        else:
            result += char
            i += 1
    result = re.sub(r"\s+", " ", result).strip()
    result = re.sub(r"(?<![<>=])=(?!=)", " = ", result)
    result = re.sub(r"\s+", " ", result).strip()
    return result


def move_complex_prose(text):
    # Explicit edits retain the sentence's meaning and avoid fragments after
    # an automatic paragraph break in the middle of a phrase.
    edits = [
        (r"Справді, $W(\sum_t\mathbf z_t/T)+\mathbf b=\sum_t(W\mathbf z_t+\mathbf b)/T$. Проте",
         "Справді:\n\n$$\nW(\\sum_t\\mathbf z_t/T)+\\mathbf b=\\sum_t(W\\mathbf z_t+\\mathbf b)/T.\n$$\n\nПроте"),
        (r"правильна середня втрата має ваги $B_k/\sum_j B_j$.",
         "правильна середня втрата використовує такі ваги:\n\n$$\n\\frac{B_k}{\\sum_j B_j}.\n$$"),
        (r"записується як $\hat{\mathbf{c}}_{k|k-1}=\mathbf{c}_{k-1}+\mathbf{v}_{k-1}\Delta t$: беремо",
         "записується так:\n\n$$\n\\hat{\\mathbf{c}}_{k|k-1}=\\mathbf{c}_{k-1}+\\mathbf{v}_{k-1}\\Delta t.\n$$\n\nБеремо"),
        (r"Для інтерпольованої огинаючої $P_{\mathrm{int}}(r)=\max_{r'\geq r}P(r')$ площа в цьому прикладі становить",
         "Інтерпольована огинаюча задається так:\n\n$$\nP_{\\mathrm{int}}(r)=\\max_{r'\\geq r}P(r').\n$$\n\nПлоща під цією огинаючою в умовному прикладі становить"),
        (r"отримаємо $(128/255-0.5)/0.25\approx0.00784$. Значення",
         "отримаємо:\n\n$$\n\\frac{128/255-0.5}{0.25}\\approx0.00784.\n$$\n\nЗначення"),
        (r"Тоді $c_t=0.8\cdot0.6+0.5\cdot0.4=0.68$. За output gate $o_t=0.7$ прихований стан $h_t=0.7\tanh(0.68)\approx0.414$. Ми",
         "Тоді:\n\n$$\nc_t=0.8\\cdot0.6+0.5\\cdot0.4=0.68.\n$$\n\nЗа output gate $o_t=0.7$ прихований стан дорівнює:\n\n$$\nh_t=0.7\\tanh(0.68)\\approx0.414.\n$$\n\nМи"),
        (r"Для знайомої голови $\mathbf{y}=\mathbf{x}\mathbf{W}+\mathbf{b}$ граф містить",
         "Розглянемо знайому лінійну голову:\n\n$$\n\\mathbf{y}=\\mathbf{x}\\mathbf{W}+\\mathbf{b}.\n$$\n\nЇї граф містить"),
    ]
    for before, after in edits:
        text = text.replace(before, after)
    return text


def format_document(text):
    text = move_complex_prose(text)
    conversions = []
    # Protect complete fenced code, display mathematics and existing inline code.
    segments = re.split(r"(```[^\n]*\n.*?\n```|\$\$.*?\$\$|`[^`\n]+`)", text, flags=re.S)
    for index in range(0, len(segments), 2):
        def replace(match):
            original = match[1]
            converted = native_math(original)
            conversions.append({"tex": original, "readable": converted})
            return "`" + converted + "`"
        segments[index] = re.sub(r"(?<!\$)\$([^\n$]+)\$(?!\$)", replace, segments[index])
    return "".join(segments), conversions


if __name__ == "__main__":
    raise SystemExit("Legacy formatter disabled: the agreed preview format is $$TeX$$. "
                     "Use format_preview_document from restore_report_tex_math.py for new text.")
    args = argparse.ArgumentParser()
    args.add_argument("--apply", action="store_true")
    args.add_argument("--repair-current", action="store_true")
    options = args.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if options.repair_current:
        records = json.loads((WORK / "applied.json").read_text(encoding="utf-8"))
        repair_count = 0
        for row in records:
            path = Path(row["file"])
            current = path.read_text(encoding="utf-8")
            for expression in row["expressions"]:
                corrected = native_math(expression["tex"])
                if corrected != expression["readable"]:
                    before = "`" + expression["readable"] + "`"
                    after = "`" + corrected + "`"
                    repair_count += current.count(before)
                    current = current.replace(before, after)
                    expression["readable"] = corrected
            path.write_text(current, encoding="utf-8")
        (WORK / "applied.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Repaired {repair_count} native notation occurrences.")
        raise SystemExit(0)
    outputs = []
    for path in REPORTS:
        original = path.read_text(encoding="utf-8")
        formatted, conversions = format_document(original)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        snapshot = WORK / (path.stem + "_before_" + digest[:10] + ".md")
        if options.apply:
            if not snapshot.exists(): snapshot.write_bytes(path.read_bytes())
            path.write_text(formatted, encoding="utf-8")
        else:
            (WORK / (path.stem + "_preview.md")).write_text(formatted, encoding="utf-8")
        outputs.append({"file": str(path), "snapshot": str(snapshot), "original_sha256": digest,
                        "inline_conversions": len(conversions), "expressions": conversions})
    (WORK / ("applied.json" if options.apply else "planned.json")).write_text(
        json.dumps(outputs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps([{k:v for k,v in row.items() if k!="expressions"} for row in outputs], ensure_ascii=True))
