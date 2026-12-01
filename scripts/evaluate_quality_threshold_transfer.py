"""Compare validation-only threshold policies with one match held out at a time."""

import tomllib

import torch

from evaluate_quality_scale_postprocessing import score_matrix, validation_annotations
from evaluate_sai19_validation_postprocessing import make_candidates, match_ranked
from prepare_sai_quality_scale import ROOT, WORK, identity
from run_sai19 import digest, frozen_json, read_json

TARGETS = ("Goal", "Shots on target")
BUDGETS = (1, 2, 4)
RADIUS = 2500


def operating_points(predictions, truth):
    ranked, matches = match_ranked(predictions, truth, RADIUS)
    tp = 0
    yield 2., 0, 0
    for i, (row, match) in enumerate(zip(ranked, matches), 1):
        tp += match is not None
        if i == len(ranked) or row["score"] != ranked[i]["score"]:
            yield row["score"], tp, i - tp


def fit(predictions, truth, count):
    support = sum(map(len, truth.values()))
    points = list(operating_points(predictions, truth))
    f1 = max(points, key=lambda p: (2 * p[1] / (support + p[1] + p[2]) if support + p[1] + p[2] else 0., p[0]))
    result = {"max_f1": f1[0]}
    for limit in BUDGETS:
        best = max((p for p in points if p[2] <= limit * count), key=lambda p: (p[1], -p[2], p[0]))
        result[f"max_{limit}_fp_per_match"] = best[0]
    return result


def evaluate(predictions, truth, threshold):
    selected = [row for row in predictions if row["score"] >= threshold]
    _, matches = match_ranked(selected, truth, RADIUS)
    tp = sum(match is not None for match in matches)
    return {"tp": tp, "fp": len(selected) - tp, "fn": sum(map(len, truth.values())) - tp}


def main():
    torch.set_num_threads(1)
    plan_path = WORK / "additional-validation-plan.json"
    plan = read_json(plan_path)
    scale = read_json(WORK / "scale-plan.json")
    parent = identity(read_json(WORK / "run-plan.json"))
    if plan["identity"] != identity([parent, plan["chunks"]]):
        raise ValueError("Additional validation plan changed")
    grouped = {}
    for block in plan["chunks"]:
        grouped.setdefault(block[0]["video_path"], []).extend(block)
    match_by_video = {video: rows[0]["match_id"] for video, rows in grouped.items()}
    match_ids = sorted(set(match_by_video.values()))
    if match_ids != sorted(scale["additional_valid_matches"]) or len(match_ids) != 6:
        raise ValueError("Expected the six frozen development matches")
    task = tomllib.loads((ROOT / "configs/task.toml").read_text(encoding="utf-8"))
    labels = ROOT / task["dataset"]["root"] / task["dataset"]["validation_manifest"]
    label_hash = digest(labels)
    if label_hash != scale["source_sha256"][labels.relative_to(ROOT).as_posix()]:
        raise ValueError("Validation labels changed")
    classes = scale["classes"]
    truth = validation_annotations(labels, grouped, classes)
    results = {}
    for arm in ("8192", "goal-negatives", "diverse-shots"):
        if arm == "8192":
            path = WORK / "additional-valid-8192-scores.pt"
            expected = read_json(WORK / "additional-validation-postprocessing.json")["results"][arm]["additional_scores_sha256"]
        else:
            folder = ROOT / "runs/sai-quality-composition" / arm
            path = folder / "additional-valid-scores.pt"
            expected = read_json(folder / "comparison.json")["additional_scores_sha256"]
        if digest(path) != expected:
            raise ValueError(f"Scores changed for {arm}")
        candidates = make_candidates(grouped, classes, score_matrix(path, grouped, classes), 4000, smooth_radius=2)
        results[arm] = {"scores_sha256": expected, "classes": {}}
        for name in TARGETS:
            folds = {}
            for match in match_ids:
                train = [r for r in candidates[name] if match_by_video[r["video"]] != match]
                valid = [r for r in candidates[name] if match_by_video[r["video"]] == match]
                train_truth = {v: points for v, points in truth[name].items() if match_by_video[v] != match}
                valid_truth = {v: points for v, points in truth[name].items() if match_by_video[v] == match}
                thresholds = fit(train, train_truth, len(match_ids) - 1)
                folds[match] = {policy: {"threshold": threshold, **evaluate(valid, valid_truth, threshold)}
                                for policy, threshold in thresholds.items()}
            totals = {}
            for policy in next(iter(folds.values())):
                counts = {k: sum(fold[policy][k] for fold in folds.values()) for k in ("tp", "fp", "fn")}
                totals[policy] = counts
                print(arm, name, policy, counts, flush=True)
            results[arm]["classes"][name] = {"totals": totals, "folds": folds}
    frozen_json(WORK / "threshold-transfer-lomo.json", {"radius_ms": RADIUS, "nms_ms": 4000,
                "smooth_windows": 5, "plan_sha256": digest(plan_path), "labels_sha256": label_hash,
                "results": results})


if __name__ == "__main__":
    main()
