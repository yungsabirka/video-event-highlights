"""Evaluate frozen SAI-19 window scores on full halves using local event metrics."""

import hashlib
import json
from pathlib import Path
import statistics
import tomllib

import numpy as np
import torch

from video_event_highlights.data.protocol import normalise_events, write_json
from video_event_highlights.evaluation.spotting import calibrate_threshold, interpolated_ap, match_ranked
from video_event_highlights.inference.events import select_events

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/sai19"
OUTPUT = RUN / "spotting-v1"
RADIUS = 2500


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_split(split, plan, task):
    plan_path = RUN / ("test-plan.json" if split == "test" else "train-valid-plan.json")
    identity = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    done = read(RUN / ("test-complete.json" if split == "test" else "train-valid-complete.json"))
    if done["identity"] != identity:
        raise ValueError("Completed split identity differs from frozen plan")
    grouped = {}
    for block in plan["splits"][split]:
        for row in block:
            grouped.setdefault(row["video_path"], []).append(row)
    dataset = ROOT / task["dataset"]["root"]
    source = dataset / task["dataset"]["test_manifest" if split == "test" else "validation_manifest"]
    checks = read(ROOT / "experiments/manifests/soccernet-v1/checks.json")
    if digest(source) != checks["input_sha256"][source.relative_to(ROOT).as_posix()]:
        raise ValueError("Annotation manifest changed")
    truth = {name: {} for name in plan["classes"]}
    seen = set()
    for item in read(source)["data"]:
        video = item["inputs"][0]["path"]
        if video not in grouped:
            continue
        seen.add(video)
        events, _ = normalise_events(item["events"], grouped[video][0]["duration_ms"])
        for event in events:
            label = event["label"]
            if label in truth and event["head"] == "action":
                truth[label].setdefault(video, []).append(event["position_ms"])
    if seen != grouped.keys():
        raise ValueError("Missing annotations for selected halves")
    return grouped, truth, identity


def candidates(head, split, grouped, classes, identity, distance):
    path = RUN / "heads" / head
    report = read(path / ("test.json" if split == "test" else "validation.json"))
    if report["identity"] != identity:
        raise ValueError("Score provenance mismatch")
    score_path = path / f"{split}-scores.pt"
    scores = torch.load(score_path, weights_only=True, map_location="cpu")
    if scores.shape != (sum(map(len, grouped.values())), len(classes)) or not torch.isfinite(scores).all():
        raise ValueError("Invalid score matrix")
    if (scores < 0).any() or (scores > 1).any():
        raise ValueError("Scores outside probability range")
    result = {name: [] for name in classes}
    offset = 0
    for video, windows in grouped.items():
        rows = [{**row, "scores": value} for row, value in
                zip(windows, scores[offset:offset + len(windows)].tolist())]
        offset += len(rows)
        for event in select_events(rows, classes, [0.] * len(classes), distance):
            result[event["class"]].append({**event, "video": video})
    return result, digest(score_path)


def evaluate(predictions, truth, thresholds, deltas):
    per_class = {}
    for name, rows in predictions.items():
        targets = truth[name]
        support = sum(map(len, targets.values()))
        selected = [r for r in rows if r["score"] >= thresholds[name]]
        ranked, matched = match_ranked(selected, targets, RADIUS)
        used = {m for m in matched if m is not None}
        tp = len(used)
        fp = []
        errors = []
        for row, match in zip(ranked, matched):
            if match is not None:
                errors.append(abs(row["timestamp_ms"] - targets[match[0]][match[1]]))
                continue
            point = row["timestamp_ms"]
            video = row["video"]
            nearest = min((abs(point - t) for t in targets.get(video, [])), default=float("inf"))
            other = any(abs(point-t) <= RADIUS for label in truth if label != name
                        for t in truth[label].get(video, []))
            kind = ("duplicate" if nearest <= RADIUS else "same_class_nearby" if nearest <= 10000
                    else "other_class_nearby" if other else "background")
            fp.append({**row, "kind": kind})
        fn = [{"video": video, "timestamp_ms": point} for video, points in targets.items()
              for i, point in enumerate(points) if (video, i) not in used]
        ap = {}
        for delta in deltas:
            all_ranked, all_matches = match_ranked(rows, targets, delta * 500)
            ap[str(delta)] = interpolated_ap(all_ranked, all_matches, support)
        per_class[name] = {"support": support, "tp": tp, "fp": len(fp), "fn": len(fn),
                           "precision": tp / len(ranked) if ranked else 0.,
                           "recall": tp / support if support else None,
                           "f1": 2 * tp / (len(ranked) + support) if support else None,
                           "median_absolute_error_ms": statistics.median(errors) if errors else None,
                           "ap11_by_delta": ap, "false_positives": fp, "misses": fn}
    return per_class


def main():
    torch.set_num_threads(2)
    task = tomllib.loads((ROOT / "configs/task.toml").read_text(encoding="utf-8"))
    protocol = tomllib.loads((ROOT / "configs/protocol.toml").read_text(encoding="utf-8"))
    validation = read(RUN / "train-valid-plan.json")
    frozen_test = read(RUN / "test-plan.json")
    classes = validation["classes"]
    if frozen_test["classes"] != classes or task["task"]["classes"] != classes:
        raise ValueError("Class order changed")
    for head, expected in frozen_test["frozen_checkpoints"].items():
        if digest(RUN / "heads" / head / "best.pt") != expected:
            raise ValueError("Frozen weights changed")
    distance = protocol["postprocessing"]["same_class_min_distance_ms"]
    grids = [protocol["evaluation"][f"{key}_delta_seconds"] for key in ("tight", "loose")]
    deltas = sorted(set(grids[0] + grids[1]))
    OUTPUT.mkdir(exist_ok=False)
    grouped, truth, identity = load_split("valid", validation, task)
    recipe = {"radius_ms": RADIUS, "nms_ms": distance, "classes": classes, "delta_grids_seconds": grids,
              "threshold_rule": "max event F1 on validation, higher threshold wins ties",
              "metric": "local exact-ms score-ranked nearest one-to-one matching; 11-point AP",
              "heads": {}, "checkpoints": frozen_test["frozen_checkpoints"],
              "validation_plan_sha256": digest(RUN / "train-valid-plan.json"),
              "script_sha256": digest(Path(__file__))}
    reports = {"valid": {}, "test": {}}
    for head in recipe["checkpoints"]:
        pred, score_hash = candidates(head, "valid", grouped, classes, identity, distance)
        thresholds = {}
        for name in classes:
            ranked, matched = match_ranked(pred[name], truth[name], RADIUS)
            thresholds[name] = calibrate_threshold(ranked, matched, sum(map(len, truth[name].values())))
        recipe["heads"][head] = {"thresholds": thresholds, "validation_scores_sha256": score_hash}
        reports["valid"][head] = {"classes": evaluate(pred, truth, thresholds, deltas)}
    write_json(OUTPUT / "frozen-recipe.json", recipe)

    grouped, truth, identity = load_split("test", frozen_test, task)
    for head, settings in recipe["heads"].items():
        pred, score_hash = candidates(head, "test", grouped, classes, identity, distance)
        reports["test"][head] = {"classes": evaluate(pred, truth, settings["thresholds"], deltas),
                                 "test_scores_sha256": score_hash}
    for split, models in reports.items():
        for head, report in models.items():
            rows = list(report["classes"].values())
            report["event_macro_f1_at_2500ms"] = statistics.mean(r["f1"] for r in rows if r["f1"] is not None)
            for key, grid in zip(("tight", "loose"), grids):
                curve = [statistics.mean(r["ap11_by_delta"][str(d)] for r in rows if r["support"]) for d in grid]
                report[f"local_{key}_average_map"] = float(np.trapezoid(curve, grid) / (grid[-1] - grid[0]))
            print(split, head, round(report["event_macro_f1_at_2500ms"], 4),
                  round(report["local_tight_average_map"], 4), flush=True)
    write_json(OUTPUT / "results.json", reports)


if __name__ == "__main__":
    main()
