"""Explain event-level errors from saved scores on the six development matches."""

from collections import Counter
from pathlib import Path
import statistics
import tomllib

import torch

from evaluate_sai19_validation_postprocessing import make_candidates
from run_sai_quality_scale import BASELINE, ROOT, WORK, HEAD, identity, new_validation, runner
from video_event_highlights.evaluation.spotting import match_ranked


def nearest(rows, point):
    return min(rows, key=lambda row: (abs(row["timestamp_ms"] - point), -row["score"]), default=None)


def inspect_label(label, truth, candidates, grouped, scores, threshold, radius, annotations):
    ranked, matches = match_ranked([row for row in candidates if row["score"] >= threshold], truth, radius)
    assigned = {match for match in matches if match is not None}
    by_video = {video: [] for video in grouped}
    for row in candidates:
        by_video[row["video"]].append(row)

    events = []
    for video, points in truth.items():
        for index, point in enumerate(points):
            raw = [(score, t) for t, score in scores[video] if abs(t - point) <= radius]
            raw_best = max(raw, default=None)
            nearby = [row for row in by_video[video] if abs(row["timestamp_ms"] - point) <= radius]
            nms_best = max(nearby, key=lambda row: row["score"], default=None)
            if (video, index) in assigned:
                reason = "matched"
            elif raw_best is None:
                reason = "no_window_center_within_tolerance"
            elif raw_best[0] < threshold:
                reason = "all_nearby_raw_scores_below_threshold"
            elif nms_best is None or nms_best["score"] < threshold:
                reason = "in_tolerance_score_suppressed_by_nms"
            else:
                reason = "candidate_assigned_to_another_event"
            events.append({"video": video, "timestamp_ms": point, "event_index": index, "reason": reason,
                           "best_raw_score_and_time": raw_best, "best_nms_candidate": nms_best,
                           "nearest_accepted_candidate": nearest(
                               [row for row in by_video[video] if row["score"] >= threshold], point)})

    def near_annotations(video, point):
        return [{"class": event["label"], "offset_ms": event["position_ms"] - point}
                for event in annotations[video] if event["head"] == "action"
                and abs(event["position_ms"] - point) <= 10000]

    false_positives = [{**row, "nearby_annotations": near_annotations(row["video"], row["timestamp_ms"])}
                       for row, match in zip(ranked, matches) if match is None]
    true_scores = [row["score"] for row, match in zip(ranked, matches) if match is not None]
    false_scores = [row["score"] for row in false_positives]
    return {"threshold": threshold, "event_outcomes": dict(Counter(e["reason"] for e in events)),
            "matched_score_median": statistics.median(true_scores) if true_scores else None,
            "false_score_median": statistics.median(false_scores) if false_scores else None,
            "events": events, "false_positives": false_positives}


def main():
    torch.set_num_threads(1)
    scale = runner.read_json(WORK / "scale-plan.json")
    result = runner.read_json(WORK / "additional-validation.json")
    transferred = runner.read_json(WORK / "additional-validation-transferred-thresholds.json")
    plan = runner.read_json(WORK / "additional-validation-plan.json")
    if (result["identity"] != identity(runner.read_json(WORK / "run-plan.json"))
            or transferred["identity"] != result["identity"]
            or plan["identity"] != identity([result["identity"], plan["chunks"]])):
        raise ValueError("Additional validation identities differ")
    classes = scale["classes"]
    chunks, truth = new_validation(scale, classes)
    if chunks != plan["chunks"]:
        raise ValueError("Additional validation plan changed")
    grouped = {}
    for block in chunks:
        grouped.setdefault(block[0]["video_path"], []).extend(block)
    task = tomllib.loads((ROOT / "configs/task.toml").read_text(encoding="utf-8"))
    source = ROOT / task["dataset"]["root"] / task["dataset"]["validation_manifest"]
    annotations = {item["inputs"][0]["path"]: item["events"] for item in runner.read_json(source)["data"]
                   if item["inputs"][0]["path"] in grouped}
    recipe = runner.read_json(BASELINE / "spotting-v1/frozen-recipe.json")
    radius = recipe["radius_ms"]
    hashes = {}
    analyses = {}
    for arm in ("4096", "8192"):
        path = WORK / f"additional-valid-{arm}-scores.pt"
        hashes[arm] = runner.digest(path)
        if arm == "8192" and hashes[arm] != transferred["scores_sha256"]:
            raise ValueError("8192 score hash differs from transferred threshold report")
        scores = torch.load(path, map_location="cpu", weights_only=True).numpy()
        if scores.shape != (sum(map(len, grouped.values())), len(classes)):
            raise ValueError("Score matrix does not match the validation plan")
        candidates = make_candidates(grouped, classes, scores, recipe["nms_ms"])
        modes = {f"{arm}_shared": result["thresholds"]}
        if arm == "8192":
            modes["8192_transferred"] = transferred["thresholds"]
        for mode, thresholds in modes.items():
            analyses[mode] = {}
            for name in ("Goal", "Shots on target"):
                cls = classes.index(name)
                by_video = {}
                offset = 0
                for video, rows in grouped.items():
                    by_video[video] = [((row["start_ms"] + row["end_ms"]) / 2, float(scores[i, cls]))
                                       for i, row in enumerate(rows, offset)]
                    offset += len(rows)
                analysis = inspect_label(name, truth[name], candidates[name], grouped, by_video,
                                         thresholds[name], radius, annotations)
                expected = (transferred["arm"] if mode == "8192_transferred" else result["arms"][arm])["classes"][name]
                if (analysis["event_outcomes"].get("matched", 0) != expected["tp"]
                        or len(analysis["false_positives"]) != expected["fp"]):
                    raise ValueError("Diagnostic does not reproduce the saved event counts")
                analyses[mode][name] = analysis
                print(mode, name, analysis["event_outcomes"], flush=True)
    runner.frozen_json(WORK / "additional-validation-error-audit.json",
                       {"identity": result["identity"], "scores_sha256": hashes, "radius_ms": radius,
                        "script_sha256": runner.digest(Path(__file__)), "analyses": analyses})


if __name__ == "__main__":
    main()
