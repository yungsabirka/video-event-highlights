"""Build source registry and partial-reading cards from verified task metadata."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"
NOTES = RESEARCH / "notes"
NOTES.mkdir(parents=True, exist_ok=True)
sources = json.loads((RESEARCH / "source_catalog.json").read_text(encoding="utf-8"))

# Additional primary pages inspected by the three document authors for this edition.
reviewed_pages = {
    "S8": ["https://github.com/happyharrycn/actionformer_release/blob/main/libs/utils/metrics.py"],
    "S9": ["https://github.com/FoundationVision/ByteTrack/blob/main/yolox/tracker/byte_tracker.py",
           "https://github.com/FoundationVision/ByteTrack/blob/main/yolox/tracker/kalman_filter.py"],
    "S10": ["https://docs.pytorch.org/docs/2.14/generated/torch.nn.Conv3d.html",
            "https://docs.pytorch.org/docs/2.14/generated/torch.nn.LSTM.html",
            "https://docs.pytorch.org/docs/2.14/generated/torch.nn.TransformerEncoderLayer.html",
            "https://docs.pytorch.org/docs/2.14/generated/torch.nn.MultiheadAttention.html",
            "https://docs.pytorch.org/docs/2.14/generated/torch.nn.Module.html",
            "https://docs.pytorch.org/docs/2.14/generated/torch.nn.CrossEntropyLoss.html",
            "https://docs.pytorch.org/docs/2.9/notes/amp_examples.html",
            "https://docs.pytorch.org/docs/2.9/generated/torch.nn.Module.html",
            "https://docs.pytorch.org/docs/2.9/benchmark_utils.html",
            "https://docs.pytorch.org/docs/main/notes/randomness.html"],
    "S11": ["https://docs.pytorch.org/vision/stable/_modules/torchvision/models/resnet.html"],
    "S12": ["https://pytorchvideo.readthedocs.io/en/latest/api/models/x3d.html",
            "https://pytorchvideo.readthedocs.io/en/latest/_modules/pytorchvideo/models/x3d.html",
            "https://pytorchvideo.readthedocs.io/en/latest/api/models/slowfast.html",
            "https://pytorchvideo.readthedocs.io/en/latest/api/models/head.html"],
    "S13": ["https://ffmpeg.org/ffprobe.html#Main-options",
            "https://ffmpeg.org/ffmpeg-formats.html#concat"],
    "S14": ["https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html",
            "https://docs.opencv.org/4.x/de/d25/imgproc_color_conversions.html"],
    "S17": ["https://onnxruntime.ai/docs/api/python/api_summary.html"],
    "S18": ["https://docs.nvidia.com/deeplearning/tensorrt/latest/architecture/how-trt-works.html",
            "https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html",
            "https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/quantized-types-workflows.html",
            "https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/quick-start-guide.html"],
    "S19": ["https://docs.ultralytics.com/tasks/detect/"],
}
for source in sources:
    extra = source.get("extra_urls", []) + reviewed_pages.get(source["id"], [])
    if extra:
        source["extra_urls"] = list(dict.fromkeys(extra))
    if source["id"] == "S8" and "первинний metrics.py" not in source["locator"]:
        source["locator"] += "; первинний metrics.py: compute_average_precision_detection / interpolated_prec_rec"
    if source["id"] == "S9" and "первинний код BYTETracker" not in source["locator"]:
        source["locator"] += "; первинний код BYTETracker / STrack; KalmanFilter.predict / update"
(RESEARCH / "source_catalog.json").write_text(json.dumps(sources, ensure_ascii=False, indent=2), encoding="utf-8")

intro = """# Реєстр джерел для звіту з практики та навчального документа

Дата перевірки: 10 жовтня 2026 року.

Реєстр фіксує роботу над текстами, а не підтверджує читання джерел користувачем. Для статей перевірено бібліографію та релевантні розділи методу; статус — **частково опрацьовано**. Для документації перевірено потрібні сторінки й розділи. Жодну роботу не позначено повністю прочитаною. Препринт і конференційна публікація можуть мати різну пагінацію, тому твердження прив'язано насамперед до розділів, формул, таблиць і рисунків.

URL/метадані перевірялися через вебінструмент. Частина адрес CVF повертала 403; релевантний текст прочитано в первинних arXiv-версіях. Картки вказують фактично використану версію. DOI не додається, якщо його окремо не перевірено.

## Первинні дослідження

| ID | Джерело | Роль у нашій роботі | Статус | Місце твердження | Картка |
| --- | --- | --- | --- | --- | --- |
"""
rows = []
software = ["\n## Офіційна документація\n\n| ID | Документ | Для чого перевірено | Місце | Картка |\n| --- | --- | --- | --- | --- |\n"]
bib = ["## Джерела та місця ключових тверджень\n\nПосилання [S1]–[S19] ведуть до первинних статей або офіційної документації. Числові навчальні приклади й рисунки створено для пояснення; вони не є результатами запуску цих моделей.\n"]
for s in sources:
    sid = s["id"]
    status = "Частково опрацьовано" if s["kind"] == "paper" else "Перевірено потрібні розділи"
    date = f" {s['year']}." if s["year"] else ""
    bibliography = f"{s['authors']} {s['title']}.{date} {s['venue']}."
    links = [s["url"]] + s.get("extra_urls", [])
    card = f"""# {sid} {s['title']}

Дата перевірки: 10 жовтня 2026 року.

## Бібліографія та доступ

{bibliography}

Основне посилання: [{s['title']}]({s['url']}).

Фактично використаний текст: [{s.get('text', s['url'])}]({s.get('text', s['url'])}).

Статус: **{status.lower()}**. Це стан перевірки під час підготовки матеріалів; він не приписує користувачеві прочитання джерела.

## Перевірене місце

{s['locator']}.

## Твердження джерела

{s['claim']}

## Наша інтерпретація та роль

{s['role']} Це пояснює вибір або місце методу в попередній концепції, а не доводить його якість у нашому експерименті.

## Межі та подальша перевірка

{s['limit']}

Повного систематичного читання й остаточного експериментального протоколу ця картка не замінює. Не переносити числові результати авторів у твердження про нашу систему.
"""
    if s.get("extra_urls"):
        card += "\nДодаткові перевірені сторінки:\n\n" + "\n".join(f"- [{u}]({u})" for u in s["extra_urls"]) + "\n"
    (NOTES / f"{sid}.md").write_text(card, encoding="utf-8")
    if s["kind"] == "paper":
        rows.append(f"| {sid} | [{s['title']}]({s['url']}) | {s['role']} | {status} | {s['locator']} | [Картка](notes/{sid}.md) |\n")
    else:
        software.append(f"| {sid} | [{s['title']}]({s['url']}) | {s['role']} | {s['locator']} | [Картка](notes/{sid}.md) |\n")
    bib.append(f"\n<a id=\"source-{sid.lower()}\"></a>\n\n**[{sid}]** {bibliography} [{s['title']}]({s['url']}). Перевірене місце: {s['locator']}.\n")
    if s.get("extra_urls"):
        bib.append("Додаткові сторінки: " + "; ".join(f"[Документація {i}]({u})" for i,u in enumerate(s["extra_urls"],1)) + ".\n")

closing = """
## Що можна й чого поки не можна встановити

Огляд дає теоретичну основу залишкових ознак, часових модулів, просторово-часових мереж, локалізації й трекінгу. Порівняння ResNet-18 + pooling із ResNet-18 + часовим Transformer планується на однакових просторових ознаках. Міжсімейне порівняння також залежатиме від попереднього навчання, підготовки входу та режиму адаптації.

Власний внесок і новизну статті ще не встановлено. Цей реєстр не є вичерпним оглядом усіх близьких робіт. Наступне дослідницьке завдання — систематично прочитати джерела, доповнити близькі дослідження та визначити перевірювану прогалину. Дані авторів у джерелах не є вибором нашого датасету.
"""
(RESEARCH / "related_work.md").write_text(intro + "".join(rows) + "".join(software) + closing, encoding="utf-8")
build = ROOT / "writing" / "_build"
build.mkdir(parents=True, exist_ok=True)
(build / "learning_bibliography.md").write_text("".join(bib), encoding="utf-8")
print(f"Created registry, {len(sources)} source cards and bibliography fragment.")
