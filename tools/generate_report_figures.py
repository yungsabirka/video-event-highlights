"""Reproducible educational figures; no video, model weights or experiments.

Dependencies live in .artifacts/report-runtime and are confined to this workspace.
Every numerical plot uses explicitly constructed toy values.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".artifacts" / "report-runtime"
sys.path.insert(0, str(RUNTIME))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".artifacts" / "matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle
import numpy as np

OUT = ROOT / "writing" / "assets"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none", "figure.facecolor": "white"})
BLUE, ORANGE, GREEN, GRAY = "#2563a6", "#cf7026", "#26805b", "#536273"
records = []


def save(fig, name, purpose, numbers=None):
    fig.savefig(OUT / f"{name}.png", dpi=190, bbox_inches="tight", pad_inches=.18)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", pad_inches=.18)
    records.append({"id": name, "purpose": purpose, "status": "original educational figure",
                    "numbers": numbers, "experimental_results": False})
    plt.close(fig)


def box(ax, x, y, w, h, label, color=BLUE, fontsize=11):
    ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h,
                 boxstyle="round,pad=0.012,rounding_size=0.018", linewidth=1.5,
                 edgecolor=color, facecolor=color+"10"))
    ax.text(x, y, label, ha="center", va="center", fontsize=fontsize, color="#182332")


def arrow(ax, start, end, color=GRAY, style="-", label=None):
    ax.annotate("", xy=end, xytext=start,
                arrowprops={"arrowstyle": "->", "lw": 1.5, "color": color, "linestyle": style})
    if label:
        ax.text((start[0]+end[0])/2+.026, (start[1]+end[1])/2+.017, label,
                ha="left", va="bottom", fontsize=9, color=color)


def system_overview():
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")
    ax.text(.27, .985, "Оброблення одного відео", ha="center", fontsize=15, weight="bold")
    ax.text(.76, .985, "Підготовка моделі", ha="center", fontsize=15, weight="bold")
    labels = ["Відеозапис і часові позначки", "Читання кадрів: FFmpeg / OpenCV",
              "Підготовка коротких кліпів", "Одна вибрана модель\nResNet + pooling / Transformer\nабо X3D-S / SlowFast-R50",
              "Оцінки класів і часові інтервали", "Постобробка й потрібні типи подій",
              "Контекст, вирізання й монтаж: FFmpeg", "Відеодобірка й перелік подій"]
    ys = [.91, .80, .69, .565, .44, .33, .22, .11]
    heights = [.062, .062, .062, .096, .062, .062, .062, .062]
    for i, (label, y, h) in enumerate(zip(labels, ys, heights)):
        box(ax, .27, y, .43, h, label, fontsize=10)
        if i:
            arrow(ax, (.27, ys[i-1]-heights[i-1]/2-.012), (.27, y+h/2+.012))
    right = [("Попередньо навчені ваги\nй навчальні приклади", .90),
             ("Заморожений екстрактор\nі кеш ознак", .755),
             ("Навчання малого модуля", .625),
             ("Оцінювання якості, часу й пам'яті", .495),
             ("Вибрана конфігурація й ваги", .365)]
    for i, (label, y) in enumerate(right):
        box(ax, .77, y, .38, .085, label, GREEN, 10)
        if i:
            arrow(ax, (.77, right[i-1][1]-.055), (.77, y+.055), GREEN)
    arrow(ax, (.77, .315), (.77, .27), GREEN)
    box(ax, .77, .225, .38, .066, "MLflow: параметри й результати", GREEN, 10)
    # Weights go to the selected model; they are not inferred from a new input video.
    ax.annotate("", xy=(.497, .565), xytext=(.568, .365),
                arrowprops={"arrowstyle": "->", "lw": 1.6, "linestyle": "--", "color": GREEN})
    ax.text(.55, .58, "ваги", color=GREEN, ha="center", fontsize=9)
    ax.text(.77, .105, "FastAPI — локальний доступ\nDocker — середовище запуску\nGit — версії коду", ha="center", fontsize=10, color=GRAY)
    fig.text(.5, .005, "Концептуальна схема майбутньої системи. Модельні підходи є альтернативами.", ha="center", fontsize=10)
    save(fig, "system_overview", "Roles of processing and training components; planned system.")


def residual():
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")
    ax.text(.5, .95, "Залишковий блок: уточнення вже наявного представлення", ha="center", fontsize=15)
    box(ax, .12, .52, .12, .15, "$x$")
    box(ax, .44, .52, .27, .15, "$F(x)$\nзгортки й активація")
    ax.add_patch(Circle((.72, .52), .045, facecolor="#fff7ed", edgecolor=ORANGE, linewidth=2))
    ax.text(.72, .52, "+", fontsize=22, ha="center", va="center")
    box(ax, .91, .52, .13, .15, "ReLU\nвихід")
    arrow(ax, (.19, .52), (.295, .52)); arrow(ax, (.59, .52), (.672, .52)); arrow(ax, (.77, .52), (.83, .52))
    ax.plot([.23, .23, .72], [.52, .23, .23], color=GREEN, linewidth=2)
    arrow(ax, (.72, .23), (.72, .47), GREEN)
    ax.text(.48, .15, "Прямий шлях: x або проєкція P(x), якщо розміри різні", ha="center", color=GREEN, fontsize=10)
    ax.text(.47, .76, "$y=F(x)+x$ за однакових розмірностей", ha="center", fontsize=13)
    save(fig, "resnet_residual", "Original simplified residual-block illustration; final activation shown.")


def pooling():
    a = np.arange(4); b = a[::-1]; mean = float(a.mean())
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(range(1, 5), a, "o-", color=BLUE, label="Послідовність A: 0, 1, 2, 3", lw=2.5)
    ax.plot(range(1, 5), b, "s--", color=ORANGE, label="Послідовність B: 3, 2, 1, 0", lw=2.5)
    ax.axhline(mean, color=GREEN, linestyle=":", lw=2.5, label="Середнє обох = 1,5")
    ax.set(xlabel="Номер кадру", ylabel="Умовна скалярна ознака", xticks=range(1, 5), ylim=(-.2, 3.5))
    ax.set_title("Порядок різний, часове середнє однакове", pad=15)
    ax.grid(alpha=.22); ax.legend(loc="upper center", bbox_to_anchor=(.5, -.17), frameon=False)
    save(fig, "temporal_pooling", "Permutation invariance of temporal mean; toy scalar features.",
         {"a": a.tolist(), "b": b.tolist(), "mean": mean})


def attention():
    q = np.array([[1., 0.], [0., 1.], [1., 1.], [-1., 0.]])
    scores = q @ q.T / math.sqrt(2)
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights = exp / exp.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.4, 6))
    im = ax.imshow(weights, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{weights[i,j]:.2f}", ha="center", va="center", color="#152b43", fontsize=14)
    ax.set(xticks=range(4), yticks=range(4), xticklabels=["Кадр 1", "Кадр 2", "Кадр 3", "Кадр 4"],
           yticklabels=["Кадр 1", "Кадр 2", "Кадр 3", "Кадр 4"], xlabel="Ключі K", ylabel="Запити Q")
    ax.set_title("Умовні ваги уваги: нормалізація за рядками", pad=15)
    fig.text(.5, .005, "Сума ваг рядка = 1 до округлення показаних значень.", ha="center", fontsize=10)
    fig.colorbar(im, ax=ax, label="Вага після softmax", fraction=.046, pad=.04)
    save(fig, "attention_weights", "Exact row-softmax of QK^T/sqrt(2), K=Q; artificial values, not learned attention.",
         {"q": q.tolist(), "k": q.tolist(), "weights": weights.tolist()})


def conv3d():
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.2))
    for i, ax in enumerate(axes):
        frame = np.zeros((7, 7)); frame[3, 2+i] = 1
        ax.imshow(frame, cmap="Blues", vmin=0, vmax=1, extent=(-.5, 6.5, 6.5, -.5))
        ax.add_patch(Rectangle((1.5, 1.5), 3, 3, fill=False, edgecolor=ORANGE, linewidth=3))
        ax.set(xticks=range(7), yticks=range(7), title=f"Час t = {i+1}")
        ax.grid(color="#d6dee8", linewidth=.6)
    fig.suptitle("Ядро 3 × 3 × 3 охоплює три кадри", fontsize=15)
    fig.text(.5, .02, "Помаранчеві області утворюють одне просторово-часове вікно. Піксель рухається вправо.", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .08, 1, .91))
    save(fig, "conv3d", "Illustrative temporal extent of a 3D kernel; synthetic moving pixel.", {"kernel_size": [3, 3, 3]})


def slowfast():
    fig, ax = plt.subplots(figsize=(10, 4))
    times = np.arange(16)
    ax.plot(times, np.zeros(16), "o", color=BLUE, markersize=8, label="Fast: густіша вибірка")
    ax.plot(times[::4], np.ones(4), "s", color=ORANGE, markersize=11, label="Slow: рідша вибірка")
    for t in times[::4]:
        ax.plot([t, t], [0, 1], ":", color="#cbd5e1")
    ax.set(xticks=range(16), yticks=[0, 1], yticklabels=["Fast", "Slow"],
           xlabel="Індекс кадру в умовному кліпі", ylim=(-.4, 1.4))
    ax.set_title("Два потоки одного часового проміжку", pad=15)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.24), frameon=False, ncol=2)
    save(fig, "slowfast_sampling", "Toy 4:1 sampling ratio illustrates SlowFast principle; not a fixed model configuration.",
         {"fast_indices": times.tolist(), "slow_indices": times[::4].tolist(), "illustrative_ratio": 4})


def event_timeline():
    fig, ax = plt.subplots(figsize=(11, 5.5))
    rows = [(8, 12, 4.7, "Вікно 1; оцінка 0,74", BLUE),
            (10, 14, 3.7, "Вікно 2; оцінка 0,91", BLUE),
            (12, 16, 2.7, "Вікно 3; оцінка 0,83", BLUE),
            (8, 16, 1.7, "Об'єднана зона [8; 16]", ORANGE),
            (6.5, 18, .7, "Фрагмент із контекстом [6,5; 18]", GREEN)]
    for start, end, y, text, color in rows:
        ax.broken_barh([(start, end-start)], (y-.25, .5), facecolors=color, alpha=.85)
        ax.text(start+.15, y, text, color="white", va="center", fontsize=10)
    ax.axvspan(10, 15, color="#94a3b8", alpha=.13)
    ax.text(12.5, 5.28, "Умовні еталонні межі [10; 15]", ha="center", color=GRAY, fontsize=10)
    ax.set(xlim=(5, 20), ylim=(.1, 5.65), xlabel="Час, с", yticks=[], xticks=range(5, 21))
    ax.set_title("Вікна, кандидатна зона та контекст фрагмента", pad=15)
    ax.grid(axis="x", alpha=.2)
    save(fig, "event_timeline", "Toy temporal candidates: union is not precise event localization; NMS and union differ.",
         {"windows": [[8,12,.74],[10,14,.91],[12,16,.83]], "union": [8,16],
          "context_before": 1.5, "context_after": 2, "clip": [6.5,18], "reference": [10,15]})


def precision_recall():
    is_tp = np.array([1, 0, 1, 0, 1])
    precision = np.cumsum(is_tp) / np.arange(1, 6)
    recall = np.cumsum(is_tp) / 3
    interp = np.maximum.accumulate(precision[::-1])[::-1]
    recall_full = np.r_[0, recall]
    ap = float(np.sum(np.diff(recall_full) * interp))
    assert math.isclose(ap, 34/45)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(recall, precision, "o--", color=ORANGE, label="Послідовність передбачень")
    ax.step([0,1/3,2/3,1], [1, 2/3, .6, .6], where="post", color=BLUE, lw=2.5, label="Інтерпольована precision")
    ax.fill_between([0,1/3,2/3,1], [1, 2/3, .6, .6], step="post", color=BLUE, alpha=.12)
    ax.set(xlim=(-.03,1.03), ylim=(0,1.06), xlabel="Recall", ylabel="Precision", title="Умовний приклад AP = 34/45 ≈ 0,756")
    for i,(r,p) in enumerate(zip(recall,precision),1):
        ax.annotate(str(i), (r,p), xytext=(7, 5 if i%2 else -15), textcoords="offset points", fontsize=10)
    ax.grid(alpha=.2); ax.legend(loc="lower left", frameon=False)
    save(fig, "precision_recall", "Interpolated all-points AP from toy TP,FP,TP,FP,TP sequence with 3 ground truths.",
         {"tp_sequence": is_tp.tolist(), "truth_count": 3, "precision": precision.tolist(),
          "recall": recall.tolist(), "interpolated_ap": ap})


def transfer_learning():
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set(xlim=(0,1), ylim=(0,1)); ax.axis("off")
    ax.text(.5,.96,"Спочатку ознаки, потім навчання малого модуля",ha="center",fontsize=15)
    labels=[("Вхідний кліп",.10,.12),("Заморожений\nекстрактор",.32,.20),
            ("Кеш ознак",.55,.16),("Класифікатор /\nчасовий модуль",.80,.25)]
    for label,x,w in labels: box(ax,x,.63,w,.16,label, GREEN if x<.65 else BLUE)
    arrow(ax,(.17,.63),(.205,.63)); arrow(ax,(.435,.63),(.455,.63)); arrow(ax,(.645,.63),(.662,.63))
    box(ax,.80,.26,.25,.12,"Функція втрат",ORANGE)
    arrow(ax,(.80,.53),(.80,.34)); arrow(ax,(.86,.34),(.86,.53),ORANGE,label="градієнт")
    box(ax,.52,.10,.26,.078,"Правильні позначення",GRAY,10)
    arrow(ax,(.655,.14),(.69,.20),GRAY)
    ax.text(.34,.28,"Ваги екстрактора не змінюються;\nознаки обчислюються за фіксованою підготовкою входу.",ha="center",fontsize=10,color=GRAY)
    fig.text(.5,.015,"Часткове донавчання змінює режим і може вимагати нового обчислення кешу.",ha="center",fontsize=10)
    save(fig,"transfer_learning","Frozen extraction/cache versus gradient-updated small head; conceptual adaptation.")


if __name__ == "__main__":
    for make in [system_overview,residual,pooling,attention,conv3d,slowfast,event_timeline,precision_recall,transfer_learning]:
        make()
    (OUT / "figure_manifest.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Created {len(records)} figure pairs PNG/SVG in {OUT}")
