"""H06 metadata audit and train-only selection. No decoding or model inference."""

from collections import Counter
import math
from pathlib import Path

import torch

import run_sai_goal_fusion as previous
from video_event_highlights.data.protocol import labels_for_window, normalise_events

ROOT, runner, audio = previous.ROOT, previous.runner, previous.audio
WORK = ROOT / "runs/sai-goal-data"
BUDGET = ROOT / "configs/goal-data-budget.json"
MODELS = previous.MODELS
ARMS = ("base4096", "expanded8192", "hard4096")


def key(row):
    return row["video_path"], row["start_ms"], row["end_ms"]


def goal_points(events):
    return sorted({e["position_ms"] for e in events if e["head"] == "action" and e["label"] == "Goal"})


def centered(rows, events):
    return torch.tensor([[float(any(abs(point - (r["start_ms"] + r["end_ms"]) / 2) <= 2500
                                    for point in goal_points(events[r["video_path"]])))] for r in rows])


def describe(rows, events, classes):
    coverage, nearest, clusters = set(), set(), set()
    cluster_map = {}
    for video in {row["video_path"] for row in rows}:
        points = goal_points(events[video])
        start, previous_point = None, None
        for point in points:
            if previous_point is None or point - previous_point > 2000:
                start = point
            cluster_map[video, point] = start
            previous_point = point
    for row in rows:
        video = row["video_path"]
        center = (row["start_ms"] + row["end_ms"]) / 2
        points = [p for p in goal_points(events[video]) if abs(p - center) <= 2500]
        coverage.update((video, p) for p in points)
        clusters.update((video, cluster_map[video, p]) for p in points)
        if points:
            nearest.add((video, min(points, key=lambda p: (abs(p - center), p))))
    return {"windows": len(rows), "unique_windows": len({key(row) for row in rows}),
        "positive_windows": int(centered(rows, events).sum()), "covered_goal_timestamps": len(coverage),
        "nearest_goal_target_ids": len(nearest), "covered_close_groups_2000ms_diagnostic": len(clusters),
        "matches": len({r["match_id"] for r in rows}), "video_halves": len({r["video_path"] for r in rows}),
        "random_background_windows": sum(r["origin"] == "uniform_background_rejection" and not any(r["target"]) for r in rows),
        "multiclass_positive_windows": {label: sum(r["target"][i] for r in rows) for i, label in enumerate(classes)},
        "origins": dict(Counter(r["origin"] for r in rows))}


def label_audit(events, prepared):
    exact, close = 0, []
    for video, annotations in events.items():
        raw = [e["position_ms"] for e in annotations if e["head"] == "action" and e["label"] == "Goal"]
        points = sorted(set(raw))
        exact += len(raw) - len(points)
        close.extend({"video_path": video, "points_ms": [a, b], "difference_ms": b - a}
                     for a, b in zip(points, points[1:]) if b - a <= 5000)
    panels = {}
    for name, truth in (("calibration", prepared[0]["truth"]["Goal"]),
                        ("development", prepared[0]["extra_truth"]["Goal"])):
        panels[name] = {"goal_rows": sum(map(len, truth.values())),
            "exact_duplicate_goal_rows": sum(len(points) - len(set(points)) for points in truth.values()),
            "close_pairs_5000ms": sum(b - a <= 5000 for points in truth.values()
                                      for a, b in zip(sorted(set(points)), sorted(set(points))[1:]))}
    return {"train_exact_duplicate_goal_rows": exact, "train_close_goal_pairs_5000ms": close,
        "train_annotation_heads": dict(Counter(e["head"] for annotations in events.values() for e in annotations)),
        "existing_panels": panels,
        "policy": "Keep source labels unchanged. 2000ms groups are diagnostic, not confirmed physical events.",
        "replays": "No replay annotations in local action manifests; replay category cannot be certified automatically."}


def eligible(row, events, goal_index, exclusion_ms):
    center = (row["start_ms"] + row["end_ms"]) / 2
    return not row["target"][goal_index] and all(abs(point - center) > exclusion_ms
                                               for point in goal_points(events[row["video_path"]]))


def overlap(left, right):
    if left["video_path"] != right["video_path"]:
        return 0.
    intersection = max(0, min(left["end_ms"], right["end_ms"]) - max(left["start_ms"], right["start_ms"]))
    return intersection / (max(left["end_ms"], right["end_ms"]) - min(left["start_ms"], right["start_ms"]))


def mine(base, extra, base_scores, extra_scores, events, classes, budget):
    if len(base_scores) != len(base) or len(extra_scores) != len(extra):
        raise ValueError("Mining scores do not follow train row order")
    if any(not math.isfinite(float(score)) or not 0 <= float(score) <= 1 for score in (*base_scores, *extra_scores)):
        raise ValueError("Invalid mining confidence")
    goal = classes.index("Goal")
    easy = {}
    for i, row in enumerate(base):
        if (row["origin"] == "uniform_background_rejection" and not any(row["target"])
                and eligible(row, events, goal, budget["goal_exclusion_ms"])):
            easy.setdefault(row["video_path"], []).append(i)
    for indices in easy.values():
        indices.sort(key=lambda i: (float(base_scores[i]), key(base[i])))
    candidates = [i for i, row in enumerate(extra) if eligible(row, events, goal, budget["goal_exclusion_ms"])]
    candidates.sort(key=lambda i: (-float(extra_scores[i]), key(extra[i])))
    pairs, used, selected = [], set(), []
    for candidate in candidates:
        row = extra[candidate]
        if any(overlap(row, old) > budget["maximum_mined_overlap_iou"] for old in selected):
            continue
        removable = next((i for i in easy.get(row["video_path"], []) if i not in used), None)
        if removable is None or float(extra_scores[candidate]) <= float(base_scores[removable]):
            continue
        used.add(removable)
        selected.append(row)
        pairs.append({"base_index": removable, "extra_index": candidate,
            "removed_score": float(base_scores[removable]), "added_score": float(extra_scores[candidate]),
            "video_path": row["video_path"], "removed_window": list(key(base[removable])),
            "added_window": list(key(row)), "added_multiclass_target": row["target"],
            "nearest_goal_distance_ms": min((abs(point - (row["start_ms"] + row["end_ms"]) / 2)
                                               for point in goal_points(events[row["video_path"]])), default=None)})
        if len(pairs) == budget["hard_negatives"]:
            break
    if len(pairs) != budget["hard_negatives"]:
        raise ValueError(f"Only {len(pairs)} valid hard replacements; no silent reduction of the requested count")
    result = list(base)
    for pair in pairs:
        result[pair["base_index"]] = extra[pair["extra_index"]]
    before, after = describe(base, events, classes), describe(result, events, classes)
    if (before["positive_windows"] != after["positive_windows"]
            or before["nearest_goal_target_ids"] != after["nearest_goal_target_ids"]
            or Counter(r["video_path"] for r in base) != Counter(r["video_path"] for r in result)
            or len({key(row) for row in result}) != len(result)
            or after["random_background_windows"] < budget["minimum_random_background"]):
        raise ValueError("Mining changed positive support, per-video counts, uniqueness or the background reserve")
    return {"pairs": pairs, "before": before, "after": after,
        "replay_status": "Unverified: candidates are annotation-negative, not guaranteed replay-free or free of missing labels"}


def prepare():
    prepared, sound, parent = previous.prepare()
    if parent != runner.read_json(previous.WORK / "plan.json"):
        raise ValueError("H05 frozen protocol changed")
    verified = runner.read_json(previous.WORK / "verification.json")
    if (verified["identity"] != audio.baseline.extractors.identity(parent)
            or not verified["all_eight_event_reports_reproduced_exactly"] or verified["test_used"] is not False):
        raise ValueError("Complete and verify H05 before H06")
    budget = runner.read_json(BUDGET)
    h04 = previous.previous
    control_plan = runner.read_json(h04.WORK / "plan.json")
    for field in ("head_batch_size", "max_epochs", "patience", "learning_rate", "seed"):
        if budget[field] != control_plan["budget"][field]:
            raise ValueError(f"Keep the H04 binary control's training parameter {field}")
    inputs = prepared[0]
    parts = inputs["caches"][:2]
    base, extra = ([row for block in part[2] for row in block] for part in parts)
    if len(base) != 4096 or len(extra) != 4096 or len({key(row) for row in base + extra}) != 8192:
        raise ValueError("Expected the two existing disjoint 4096-window train samples")
    task = previous.previous.previous.matched.toml("task.toml")
    train_path = inputs["dataset"] / task["dataset"]["train_manifest"]
    events = {}
    index_path = ROOT / "experiments/manifests/soccernet-v1/videos.json"
    durations = {row["video_path"]: row["duration_ms"] for row in runner.read_json(index_path) if row["split"] == "train"}
    for item in runner.read_json(train_path)["data"]:
        video = item["inputs"][0]["path"]
        if video in durations:
            events[video], _ = normalise_events(item["events"], durations[video])
    for row in base + extra:
        if (row["split"] != "train" or row["end_ms"] - row["start_ms"] != 8000
                or not 0 <= row["start_ms"] < row["end_ms"] <= row["duration_ms"]
                or row["target"] != labels_for_window(events[row["video_path"]], inputs["classes"],
                                                                            row["start_ms"], row["end_ms"])):
            raise ValueError("Original multiclass train labels changed")
    labels = centered(base + extra, events)
    if not torch.equal(labels[:4096], prepared[2][0]):
        raise ValueError("Current base train labels changed")
    goal = inputs["classes"].index("Goal")
    available = Counter(row["video_path"] for row in extra if eligible(row, events, goal, budget["goal_exclusion_ms"]))
    removable = Counter(row["video_path"] for row in base if row["origin"] == "uniform_background_rejection"
                        and not any(row["target"]) and eligible(row, events, goal, budget["goal_exclusion_ms"]))
    mining_audit = {"eligible_extra_windows": sum(available.values()), "removable_base_windows": sum(removable.values()),
        "same_video_pair_upper_bound_before_scores_and_overlap": sum(min(count, available[video]) for video, count in removable.items())}
    if mining_audit["same_video_pair_upper_bound_before_scores_and_overlap"] < budget["hard_negatives"]:
        raise ValueError("Not enough same-video mining candidates even before confidence/overlap filters")
    # Historical central ResNet extra features are read only, including the committed PTS repair.
    for i in range(len(parts[1][2])):
        if not (parts[1][0] / "cache/resnet18" / parts[1][1] / f"{i:05d}.pt").is_file():
            raise FileNotFoundError("Restore the existing central ResNet train-extra cache")
    controls = {}
    verified_controls = runner.read_json(h04.WORK / "verification.json")["stages"]
    for name in MODELS:
        folder = h04.WORK / name / "binary-control"
        report = runner.read_json(folder / "comparison.json")
        if runner.digest(folder / "comparison.json") != verified_controls[f"{name}-binary-control"]["report_sha256"]:
            raise ValueError("Base control differs from its verified H04 report")
        controls[name] = {"folder": folder.relative_to(ROOT).as_posix(), "identity": report["identity"],
            "report_sha256": runner.digest(folder / "comparison.json"), "weights_sha256": runner.digest(folder / "best.pt"),
            "scores_sha256": runner.digest(folder / "assessment-scores.pt")}
        if controls[name]["weights_sha256"] != report["weights_sha256"] or controls[name]["scores_sha256"] != report["scores_sha256"]:
            raise ValueError("The exact base4096 binary control changed")
    mining_scores = previous.WORK / "cache/resnet-pooling/train.pt"
    input_manifest = previous.WORK / "resnet-pooling/input-scores.json"
    if runner.digest(input_manifest) != verified["stages"]["resnet-pooling-learned-constant"]["input_scores_sha256"]:
        raise ValueError("Verified mining input manifest changed")
    manifest = runner.read_json(input_manifest)
    if runner.digest(mining_scores) != manifest[mining_scores.relative_to(ROOT).as_posix()]:
        raise ValueError("Frozen H01 mining scores changed")
    snapshots = ROOT / "research/source-data/h06-label-check/provenance.json"
    for snapshot in runner.read_json(snapshots):
        if runner.digest(ROOT / snapshot["path"]) != snapshot["sha256"]:
            raise ValueError("Official label audit snapshot changed")
    paths = (Path(__file__), BUDGET, ROOT / "scripts/cache_sai_goal_data.py", ROOT / "scripts/run_sai_goal_data.py",
        previous.WORK / "plan.json", previous.WORK / "verification.json", mining_scores,
        h04.WORK / "plan.json", h04.WORK / "verification.json", train_path, index_path, snapshots,
        ROOT / "configs/resnet18-weights.json", ROOT / "configs/video-weights.json",
        ROOT / "configs/resnet18-input.toml", ROOT / "configs/video-extractors.toml", ROOT / "configs/video-preprocessing.toml",
        ROOT / "scripts/run_sai_goal_context_loss.py", ROOT / "scripts/run_sai_goal_vlad.py",
        ROOT / "src/video_event_highlights/features/native_batch.py", ROOT / "src/video_event_highlights/video/sequential.py",
        ROOT / "src/video_event_highlights/features/preprocessing_reuse.py",
        ROOT / "src/video_event_highlights/features/resnet.py", ROOT / "src/video_event_highlights/features/video_models.py",
        ROOT / "src/video_event_highlights/data/clips.py", ROOT / "src/video_event_highlights/data/protocol.py",
        ROOT / "tests/test_goal_data.py")
    plan = {"hypothesis": "H06", "models": list(MODELS), "arms": list(ARMS), "budget": budget,
        "sources": parent["sources"], "controls": controls, "environment": parent["environment"],
        "h01_identity": parent["h01_identity"], "matched_identity": parent["matched_identity"],
        "initial_state_sha256": control_plan["initial_state_sha256"],
        "samples": {"base4096": base, "extra4096": extra},
        "support": {"base4096": describe(base, events, inputs["classes"]),
                    "expanded8192": describe(base + extra, events, inputs["classes"])},
        "mining": "Frozen H01 ResNet pooling scores; remove easy background in the same video; "
                  "add annotation-negative candidates outside 20s from Goals, top confidence with IoU cap; "
                  "freeze exact 256 pairs after train-only scoring, before new head training",
        "mining_base_scores": mining_scores.relative_to(ROOT).as_posix(),
        "mining_candidate_audit": mining_audit,
        "base_score_identity": audio.baseline.extractors.identity([audio.baseline.extractors.identity(parent),
                                                                  "resnet-pooling", "train"]),
        "data_policy": "Source labels unchanged, multiclass targets retained; group-close timestamps only for diagnostic counts",
        "label_audit": label_audit(events, prepared), "test_used": False,
        "provenance": {path.relative_to(ROOT).as_posix(): runner.digest(path) for path in paths}}
    return prepared, sound, events, labels, plan
