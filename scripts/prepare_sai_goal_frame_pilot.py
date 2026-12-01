"""H07 short paired spatial pilot; metadata only, never final evaluation data."""

from pathlib import Path

import torch

import run_sai_goal_data as previous
from video_event_highlights.data.protocol import normalise_events

ROOT, runner, audio = previous.ROOT, previous.runner, previous.audio
WORK = ROOT / "runs/sai-goal-frame-pilot"
BUDGET = ROOT / "configs/goal-frame-pilot-budget.json"
MODELS = previous.MODELS
ARMS = ("crop", "full_frame")
SPLITS = ("train", "calibration", "assessment")


def select(rows, labels, events, classes, counts, split, budget):
    """Select by annotations/hash, never scores; retain original source row IDs."""
    pools = {"goal": [], "shots": [], "background": []}
    nearest = {}
    goal_index, shots_index = classes.index("Goal"), classes.index("Shots on target")
    identity = audio.baseline.extractors.identity
    for index, (row, label) in enumerate(zip(rows, labels.flatten().tolist(), strict=True)):
        center = (row["start_ms"] + row["end_ms"]) / 2
        points = previous.preparation.goal_points(events[row["video_path"]])
        distance = min((abs(point - center) for point in points), default=float("inf"))
        if bool(label) != (distance <= 2500):
            raise ValueError("Pilot centered labels changed")
        order = identity([budget["selection_seed"], split, *previous.preparation.key(row)])
        item = {"source_index": index, "window": row, "target": int(label)}
        if label:
            point = min(points, key=lambda p: (abs(p - center), p))
            if split == "calibration":
                pools["goal"].append((order, item))
            else:
                key = row["video_path"], point
                candidate = (distance, order, item)
                if key not in nearest or candidate[:2] < nearest[key][:2]:
                    nearest[key] = candidate
        elif not row["target"][goal_index] and distance > budget["negative_goal_exclusion_ms"]:
            if row["target"][shots_index]:
                pools["shots"].append((order, item))
            elif not any(row["target"]):
                pools["background"].append((order, item))
    if split != "calibration":
        pools["goal"] = [(order, item) for _, order, item in nearest.values()]
    result = []
    for (name, pool), count in zip(pools.items(), counts, strict=True):
        if len(pool) < count:
            raise ValueError(f"Insufficient H07 {split}/{name}: {len(pool)} < {count}")
        result.extend({**item, "stratum": name} for _, item in sorted(pool, key=lambda p: p[0])[:count])
    result.sort(key=lambda item: item["source_index"])
    if len({previous.preparation.key(item["window"]) for item in result}) != sum(counts):
        raise ValueError("Duplicate H07 pilot windows")
    return result


def support(records, events, classes):
    # Validation grid rows have no train-sampling origin. Annotate copies only.
    rows = [{**item["window"], "origin": item["window"].get("origin", "validation_grid")} for item in records]
    result = previous.preparation.describe(rows, events, classes)
    result["selected_strata"] = {name: sum(item["stratum"] == name for item in records)
                                 for name in ("goal", "shots", "background")}
    return result


def prepare():
    prepared, sound, events, _, parent = previous.preparation.prepare()
    if parent != runner.read_json(previous.WORK / "plan.json"):
        raise ValueError("H06 protocol changed")
    verified = runner.read_json(previous.WORK / "verification.json")
    if not (verified["all_twelve_event_reports_reproduced_exactly"]
            and verified["identity"] == audio.baseline.extractors.identity(parent) and verified["test_used"] is False):
        raise ValueError("Verify H06 before H07")
    for item in verified["stages"].values():
        folder = previous.WORK / item["name"] / item["arm"]
        if runner.digest(folder / "comparison.json") != item["report_sha256"]:
            raise ValueError("Verified H06 report changed")
    budget = runner.read_json(BUDGET)
    for field in ("seed", "head_batch_size", "max_epochs", "patience", "learning_rate"):
        if budget[field] != parent["budget"][field]:
            raise ValueError("Keep the paired head training settings")
    parts = previous.previous.context32.parts_for(prepared, "resnet18")
    all_rows = [[row for block in part[2] for row in block] for part in parts]
    inputs = prepared[0]
    task = previous.base.previous.matched.toml("task.toml")
    wanted = {row["video_path"]: row["duration_ms"] for rows in all_rows[1:] for row in rows}
    path = inputs["dataset"] / task["dataset"]["validation_manifest"]
    for item in runner.read_json(path)["data"]:
        video = item["inputs"][0]["path"]
        if video in wanted:
            events[video], _ = normalise_events(item["events"], wanted[video])
    samples = {split: select(rows, labels, events, inputs["classes"], budget["strata"][split], split, budget)
               for split, rows, labels in zip(SPLITS, all_rows, prepared[2], strict=True)}
    matches = [{item["window"]["match_id"] for item in samples[split]} for split in SPLITS]
    if any(a & b for i, a in enumerate(matches) for b in matches[i + 1:]):
        raise ValueError("H07 pilot match leakage")
    paths = [Path(__file__), BUDGET, ROOT / "scripts/run_sai_goal_frame_pilot.py",
        ROOT / "scripts/cache_sai_goal_frame_pilot.py", ROOT / "src/video_event_highlights/features/full_frame.py",
        ROOT / "tests/test_frame_pilot.py", previous.WORK / "plan.json", previous.WORK / "verification.json",
        ROOT / "scripts/cache_sai_goal_data.py", ROOT / "scripts/run_sai_goal_data.py",
        ROOT / "configs/resnet18-input.toml", ROOT / "configs/video-extractors.toml", ROOT / "configs/video-preprocessing.toml",
        ROOT / "configs/resnet18-weights.json", ROOT / "configs/video-weights.json",
        ROOT / "src/video_event_highlights/features/video_models.py", ROOT / "src/video_event_highlights/features/resnet.py",
        ROOT / "src/video_event_highlights/features/preprocessing_reuse.py", ROOT / "src/video_event_highlights/features/native_batch.py",
        ROOT / "src/video_event_highlights/data/clips.py", ROOT / "src/video_event_highlights/video/sequential.py"]
    plan = {"hypothesis": "H07", "phase": "short_window_pilot", "models": list(MODELS), "arms": list(ARMS),
        "budget": budget, "environment": parent["environment"], "samples": samples,
        "support": {split: support(rows, events, inputs["classes"]) for split, rows in samples.items()},
        "initial_state_sha256": parent["initial_state_sha256"],
        "context_seconds": 32, "extractors": "Frozen FP32; same frames decoded once and transformed twice",
        "spatial_change": "Central square crop versus aspect-preserving full frame fitted to the same square canvas; mean-color padding",
        "training": "Fresh paired heads, same initial state, ordinary BCE, calibration BCE including epoch 0",
        "evaluation": "Selected-window AP/BCE and calibration-selected threshold; not full-match event F1 or local tight AP",
        "screening_primary": "Assessment selected-window AP; report F1 at calibration threshold, BCE and per-match changes",
        "screening_guardrail": "Conflicting metrics are mixed evidence; no automatic adoption without full-development evaluation",
        "continuation": "A positive pilot requires a separately budgeted full-development run before adoption",
        "audio_retrained_or_fused": False, "h03_h04_h06_changes_combined": False,
        "old_pilot_reused": False, "old_pilot_limitation": "Only SlowFast, 8s central context, different head/seed/protocol",
        "test_used": False, "confirmation_panel_used": False,
        "provenance": {path.relative_to(ROOT).as_posix(): runner.digest(path) for path in paths}}
    return prepared, plan
