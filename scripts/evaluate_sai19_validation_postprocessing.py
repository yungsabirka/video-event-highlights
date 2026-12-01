"""Compare one postprocessing change at a time on frozen SAI-19 validation scores."""

import argparse
import json
import math
from pathlib import Path
import statistics
import tomllib

import numpy as np
import torch

from evaluate_sai19_spotting import ROOT, RUN, RADIUS, digest, evaluate, load_split, read
from video_event_highlights.evaluation.spotting import calibrate_threshold, match_ranked
from video_event_highlights.inference.events import select_events


HEAD = "resnet18-transformer"
VARIANTS = {
    "baseline": {"nms_ms": 4000},
    "nms_2s": {"nms_ms": 2000},
    "nms_6s": {"nms_ms": 6000},
    "nms_8s": {"nms_ms": 8000},
    "smooth_3": {"nms_ms": 4000, "smooth_radius": 1},
    "smooth_5": {"nms_ms": 4000, "smooth_radius": 2},
    "local_peak_3": {"nms_ms": 4000, "peak_radius": 1},
    "local_peak_5": {"nms_ms": 4000, "peak_radius": 2},
}


def transform_scores(values, smooth_radius=0, peak_radius=0):
    if smooth_radius:
        values = np.array([
            values[max(0, i - smooth_radius):i + smooth_radius + 1].mean(axis=0)
            for i in range(len(values))
        ])
    if peak_radius:
        peaks = np.ones(values.shape, dtype=bool)
        for offset in range(1, min(peak_radius + 1, len(values))):
            peaks[offset:] &= values[offset:] > values[:-offset]
            peaks[:-offset] &= values[:-offset] >= values[offset:]
        values = np.where(peaks, values, -1.0)
    return values


def make_candidates(grouped, classes, scores, nms_ms, **transform):
    result = {name: [] for name in classes}
    offset = 0
    for video, windows in grouped.items():
        values = transform_scores(scores[offset:offset + len(windows)], **transform)
        offset += len(windows)
        rows = [{**row, "scores": score} for row, score in zip(windows, values.tolist())]
        for candidate in select_events(rows, classes, [0.] * len(classes), nms_ms):
            result[candidate["class"]].append({**candidate, "video": video})
    return result


def precision_threshold(ranked, matched, minimum_tp, fallback):
    if not minimum_tp:
        return fallback
    best = (0., 0, fallback)
    tp = 0
    for i, (row, match) in enumerate(zip(ranked, matched), start=1):
        tp += match is not None
        if tp < minimum_tp or (i < len(ranked) and row["score"] == ranked[i]["score"]):
            continue
        best = max(best, (tp / i, tp, row["score"]))
    return best[-1]


def summarize(predictions, truth, thresholds, deltas, match_by_video):
    rows = evaluate(predictions, truth, thresholds, deltas)
    matches = sorted(set(match_by_video.values()))
    per_match = {name: dict(tp=0, fp=0, fn=0) for name in matches}
    for label, row in rows.items():
        for video, targets in truth[label].items():
            per_match[match_by_video[video]]["tp"] += len(targets)
        for pred in row.pop("false_positives"):
            per_match[match_by_video[pred["video"]]]["fp"] += 1
        for missed in row.pop("misses"):
            match = per_match[match_by_video[missed["video"]]]
            match["fn"] += 1
            match["tp"] -= 1
    ap_curve = [statistics.mean(row["ap11_by_delta"][str(delta)] for row in rows.values() if row["support"])
                for delta in deltas]
    return {
        "thresholds": thresholds,
        "event_macro_f1": statistics.mean(row["f1"] for row in rows.values() if row["support"]),
        "local_tight_average_map": float(np.trapezoid(ap_curve, deltas) / (deltas[-1] - deltas[0])),
        "fp_per_match": statistics.mean(match["fp"] for match in per_match.values()),
        "classes": rows,
        "matches": per_match,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists; use a new filename to preserve the previous report")
    torch.set_num_threads(2)
    task = tomllib.loads((ROOT / "configs/task.toml").read_text(encoding="utf-8"))
    plan_path = RUN / "train-valid-plan.json"
    recipe = read(RUN / "spotting-v1/frozen-recipe.json")
    plan = read(plan_path)
    classes = plan["classes"]
    if (classes != task["task"]["classes"] or classes != recipe["classes"]
            or digest(plan_path) != recipe["validation_plan_sha256"]
            or RADIUS != recipe["radius_ms"] or recipe["nms_ms"] != VARIANTS["baseline"]["nms_ms"]):
        raise ValueError("Baseline recipe and validation plan differ")
    grouped, truth, identity = load_split("valid", plan, task)
    head = RUN / "heads" / HEAD
    score_path = head / "valid-scores.pt"
    score_hash = digest(score_path)
    if (read(head / "validation.json")["identity"] != identity
            or score_hash != recipe["heads"][HEAD]["validation_scores_sha256"]
            or digest(head / "best.pt") != recipe["checkpoints"][HEAD]):
        raise ValueError("Frozen score or weight provenance differs")
    scores = torch.load(score_path, weights_only=True, map_location="cpu").numpy().astype(np.float64)
    if scores.shape != (sum(map(len, grouped.values())), len(classes)) or not np.isfinite(scores).all():
        raise ValueError("Invalid score matrix")
    if (scores < 0).any() or (scores > 1).any():
        raise ValueError("Scores outside probability range")

    baseline_thresholds = recipe["heads"][HEAD]["thresholds"]
    deltas = recipe["delta_grids_seconds"][0]
    match_by_video = {video: rows[0]["match_id"] for video, rows in grouped.items()}
    support = {label: sum(map(len, truth[label].values())) for label in classes}
    results = {}
    threshold_results = {}
    for name, variant in VARIANTS.items():
        predictions = make_candidates(grouped, classes, scores, **variant)
        ranks = {label: match_ranked(predictions[label], truth[label], RADIUS) for label in classes}
        thresholds = {label: calibrate_threshold(*ranks[label], support[label]) for label in classes}
        fixed = summarize(predictions, truth, baseline_thresholds, deltas, match_by_video)
        recalibrated = fixed if thresholds == baseline_thresholds else summarize(
            predictions, truth, thresholds, deltas, match_by_video
        )
        results[name] = {"variant": variant, "fixed": fixed, "recalibrated": recalibrated}
        if name == "baseline":
            if thresholds != baseline_thresholds:
                raise ValueError("Baseline threshold reproduction failed")
            choices = {
                "uniform_0_5": dict.fromkeys(classes, 0.5),
                "precision_keep_75pct_baseline_tp": {
                    label: precision_threshold(*ranks[label], math.ceil(0.75 * fixed["classes"][label]["tp"]),
                                               thresholds[label])
                    for label in classes
                },
            }
            threshold_results = {key: summarize(predictions, truth, value, deltas, match_by_video)
                                 for key, value in choices.items()}

    payload = {
        "split": "validation_only", "head": HEAD, "training_seed": plan["splits"]["train"][0][0]["seed"],
        "windows": len(scores), "validation_plan_sha256": digest(plan_path),
        "score_sha256": score_hash, "weight_sha256": recipe["checkpoints"][HEAD],
        "script_sha256": digest(Path(__file__)), "torch_version": torch.__version__,
        "numpy_version": np.__version__, "radius_ms": RADIUS, "tight_delta_seconds": deltas,
        "metric": recipe["metric"], "calibration": recipe["threshold_rule"],
        "postprocessing": results, "threshold_only": threshold_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
