"""Audit SoccerNet metadata and freeze a nested ResNet train-size comparison."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import tomllib

from run_sai19 import ROOT, digest, frozen_json, read_json
from video_event_highlights.data.protocol import labels_for_window, normalise_events, sample_pilot
from video_event_highlights.inference.events import windows

WORK = ROOT / "runs/sai-quality-scale"
BASELINE = ROOT / "runs/sai19"
INDEX = ROOT / "experiments/manifests/soccernet-v1"


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def window_key(row):
    return row["video_path"], row["start_ms"], row["end_ms"]


def source_metadata():
    task = tomllib.loads((ROOT / "configs/task.toml").read_text(encoding="utf-8"))
    dataset = ROOT / task["dataset"]["root"]
    checks = read_json(INDEX / "checks.json")
    files = {split: dataset / task["dataset"][f"{key}_manifest"] for split, key in
             (("train", "train"), ("valid", "validation"), ("test", "test"))}
    hashes = {path.relative_to(ROOT).as_posix(): digest(path) for path in files.values()}
    if hashes != {key: checks["input_sha256"][key] for key in hashes}:
        raise ValueError("Annotation manifests differ from the verified index")
    index_file = INDEX / "videos.json"
    hashes[index_file.relative_to(ROOT).as_posix()] = digest(index_file)
    if digest(index_file) != checks["output_sha256"][index_file.name]:
        raise ValueError("Video index changed")
    index = read_json(index_file)
    rows = {row["video_path"]: row for row in index}
    if len(rows) != len(index):
        raise ValueError("Duplicate video paths")
    halves = defaultdict(list)
    for row in index:
        halves[row["match_id"]].append((row["split"], row["half"]))
    if any(len(entries) != 2 or len({split for split, _ in entries}) != 1
           or {half for _, half in entries} != {1, 2} for entries in halves.values()):
        raise ValueError("Missing, repeated or cross-split match half")
    events = {}
    endpoints = []
    for split, path in files.items():
        for item in read_json(path)["data"]:
            video = item["inputs"][0]["path"]
            if video in events or rows[video]["split"] != split:
                raise ValueError("Duplicate or incorrectly assigned annotations")
            events[video], changes = normalise_events(item["events"], rows[video]["duration_ms"])
            endpoints.extend({**change, "split": split, "video": video} for change in changes)
    if events.keys() != rows.keys():
        raise ValueError("Incomplete annotations")
    return task, dataset, rows, events, hashes, endpoints


def selected_events(events, classes):
    return {(event["label"], event["position_ms"]) for event in events
            if event["head"] == "action" and event["label"] in classes}


def coverage(windows_by_video, events, classes):
    found = Counter()
    for video, intervals in windows_by_video.items():
        for label, point in selected_events(events[video], classes):
            if any(start <= point < end for start, end in intervals):
                found[label] += 1
    return {name: found[name] for name in classes}


def measure(sample, rows, events, classes):
    grouped = defaultdict(list)
    for row in sample:
        video, start, end = window_key(row)
        if (row["match_id"] != rows[video]["match_id"] or row["split"] != rows[video]["split"]
                or not 0 <= start < end <= rows[video]["duration_ms"]
                or row["target"] != labels_for_window(events[video], classes, start, end)):
            raise ValueError(f"Inconsistent frozen window {video} [{start}, {end})")
        grouped[video].append((start, end))
    return {"windows": len(sample), "halves": len(grouped),
            "matches": len({rows[video]["match_id"] for video in grouped}),
            "origins": dict(Counter(row["origin"] for row in sample if "origin" in row)),
            "unique_events": coverage(grouped, events, classes)}


def extend_train(baseline, train_rows, events, classes, length, target):
    existing = {window_key(row) for row in baseline}
    base_origins = Counter(row["origin"] for row in baseline)
    if len(existing) != len(baseline) or target % len(baseline) != 0:
        raise ValueError("Extension requires a clean baseline and integer sampling multiple")
    needed = Counter({origin: count * (target // len(baseline) - 1)
                      for origin, count in base_origins.items()})
    extra = []
    # Independent deterministic draw. Keep the historical windows byte-for-byte intact.
    for row in sample_pilot(train_rows, events, classes, target, length, 43):
        origin = row["origin"]
        if needed[origin] > 0 and window_key(row) not in existing:
            extra.append(row)
            needed[origin] -= 1
    if any(needed.values()):
        raise ValueError(f"Not enough unique additional windows per stratum: {needed}")
    return sorted(extra, key=window_key)


def choose_panel(matches, purpose, per_league):
    leagues = defaultdict(list)
    for match in matches:
        leagues[match.split("/", 1)[0]].append(match)
    return sorted(match for group in leagues.values() for match in
                  sorted(group, key=lambda name: identity([purpose, 42, name]))[:per_league])


def main():
    task, dataset, rows, events, hashes, endpoints = source_metadata()
    budget = read_json(ROOT / "configs/budget.json")
    plan_path = BASELINE / "train-valid-plan.json"
    old_plan = read_json(plan_path)
    classes = task["task"]["classes"]
    if (identity(old_plan) != read_json(BASELINE / "train-valid-complete.json")["identity"]
            or old_plan["classes"] != classes):
        raise ValueError("Baseline identity or class order changed")
    baseline = [row for block in old_plan["splits"]["train"] for row in block]
    validation = [row for block in old_plan["splits"]["valid"] for row in block]
    matches = {split: {row["match_id"] for row in rows.values() if row["split"] == split}
               for split in ("train", "valid", "test")}
    old_valid = set(budget["valid_matches"])
    old_test = set(budget["test_matches"])
    if {row["match_id"] for row in validation} != old_valid or not old_test <= matches["test"]:
        raise ValueError("Historical match sets differ from budget")
    valid_panel = choose_panel(matches["valid"] - old_valid, "scale-development", 1)
    test_pool = sorted(matches["test"] - old_test)
    test_panel = choose_panel(test_pool, "scale-heldout", 2)
    train_rows = [row for row in rows.values() if row["split"] == "train"]
    length = task["window"]["duration_ms"]
    stride = task["window"]["inference_stride_ms"]
    extra = extend_train(baseline, train_rows, events, classes, length, 8192)
    for row in extra:
        source = rows[row["video_path"]]
        path = dataset / row["video_path"]
        stat = path.stat()
        if stat.st_size != source["bytes"]:
            raise ValueError(f"Video size changed: {path}")
        row.update(duration_ms=source["duration_ms"], source_mtime_ns=stat.st_mtime_ns)

    panels = {"train_pool": matches["train"], "original_validation": old_valid,
              "additional_validation": valid_panel, "heldout_panel": test_panel, "heldout_pool": test_pool}
    panel_summary = {}
    for name, match_ids in panels.items():
        wanted = set(match_ids)
        bounds = {video: [(0, row["duration_ms"])] for video, row in rows.items() if row["match_id"] in wanted}
        counts = coverage(bounds, events, classes)
        panel_summary[name] = {"matches": len(wanted), "halves": len(bounds), "unique_events": counts}
        if name != "train_pool":
            panel_summary[name]["full_windows"] = sum(len(windows(0, end, length, stride))
                                                     for [(_, end)] in bounds.values())
    valid_measure = measure(validation, rows, events, classes)
    if valid_measure["unique_events"] != panel_summary["original_validation"]["unique_events"]:
        raise ValueError("Validation windows do not cover all selected annotations")
    summary = {"split_matches": {split: len(ids) for split, ids in matches.items()},
               "endpoints_by_split": dict(Counter(change["split"] for change in endpoints)),
               "selected_endpoints": [change for change in endpoints if change["label"] in classes],
               "panels": panel_summary, "baseline": measure(baseline, rows, events, classes),
               "expanded": measure(baseline + extra, rows, events, classes)}
    frozen = {"schema_version": 1, "baseline_plan_sha256": digest(plan_path), "source_sha256": hashes,
              "classes": classes, "additional_train": extra, "additional_valid_matches": valid_panel,
              "heldout_test_matches": test_panel, "heldout_test_pool": test_pool,
              "historical_test_matches": sorted(old_test), "summary": summary}
    frozen_json(WORK / "scale-plan.json", frozen)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
