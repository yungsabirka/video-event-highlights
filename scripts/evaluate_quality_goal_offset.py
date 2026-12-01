"""Measure cross-match transfer of a fixed backward goal offset."""

import tomllib

import torch

from evaluate_quality_scale_postprocessing import score_matrix, validation_annotations
from evaluate_quality_threshold_transfer import ROOT, WORK, evaluate, make_candidates
from run_sai19 import digest, frozen_json, read_json


def shifted(rows, offset):
    return [{**row, "timestamp_ms": max(0., row["timestamp_ms"] + offset)} for row in rows]


def f1(counts):
    tp = counts["tp"]
    denominator = 2 * tp + counts["fp"] + counts["fn"]
    return 2 * tp / denominator if denominator else 0.


def main():
    torch.set_num_threads(1)
    source = WORK / "threshold-transfer-lomo.json"
    settings = read_json(source)
    plan_path = WORK / "additional-validation-plan.json"
    arm = settings["results"]["goal-negatives"]
    scores = ROOT / "runs/sai-quality-composition/goal-negatives/additional-valid-scores.pt"
    task = tomllib.loads((ROOT / "configs/task.toml").read_text(encoding="utf-8"))
    labels = ROOT / task["dataset"]["root"] / task["dataset"]["validation_manifest"]
    if (digest(plan_path) != settings["plan_sha256"] or digest(scores) != arm["scores_sha256"]
            or digest(labels) != settings["labels_sha256"] or settings["radius_ms"] != 2500):
        raise ValueError("Frozen timing inputs changed")
    grouped = {}
    for block in read_json(plan_path)["chunks"]:
        grouped.setdefault(block[0]["video_path"], []).extend(block)
    classes = task["task"]["classes"]
    truth = validation_annotations(labels, grouped, classes)["Goal"]
    candidates = make_candidates(grouped, classes, score_matrix(scores, grouped, classes),
                                 settings["nms_ms"], smooth_radius=settings["smooth_windows"] // 2)["Goal"]
    reference = arm["classes"]["Goal"]
    match_by_video = {video: rows[0]["match_id"] for video, rows in grouped.items()}
    if set(match_by_video.values()) != set(reference["folds"]):
        raise ValueError("Saved folds differ from validation matches")
    grid = (0, -1000, -2000, -3000, -4000)
    results = {}
    for policy in ("max_2_fp_per_match", "max_f1"):
        folds = {}
        for match, fold in reference["folds"].items():
            threshold = fold[policy]["threshold"]
            train = [r for r in candidates if match_by_video[r["video"]] != match and r["score"] >= threshold]
            valid = [r for r in candidates if match_by_video[r["video"]] == match and r["score"] >= threshold]
            train_truth = {v: t for v, t in truth.items() if match_by_video[v] != match}
            valid_truth = {v: t for v, t in truth.items() if match_by_video[v] == match}
            counts = {offset: evaluate(shifted(train, offset), train_truth, threshold) for offset in grid}
            offset = max(grid, key=lambda value: (f1(counts[value]), value))
            baseline = evaluate(valid, valid_truth, threshold)
            if any(baseline[k] != fold[policy][k] for k in baseline):
                raise ValueError("Zero offset does not reproduce the original fold")
            folds[match] = {"offset_ms": offset, "threshold": threshold, "baseline": baseline,
                            "corrected": evaluate(shifted(valid, offset), valid_truth, threshold),
                            "calibration": counts}
        totals = {mode: {k: sum(fold[mode][k] for fold in folds.values()) for k in ("tp", "fp", "fn")}
                  for mode in ("baseline", "corrected")}
        results[policy] = {"totals": totals, "folds": folds}
        print(policy, totals, [fold["offset_ms"] for fold in folds.values()], flush=True)
    frozen_json(WORK / "goal-offset-lomo.json", {"threshold_report_sha256": digest(source),
                "grid_ms": grid, "radius_ms": settings["radius_ms"], "results": results})


if __name__ == "__main__":
    main()
