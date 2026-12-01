"""Reproducible metadata-only split and smoke-pilot manifests; no video decoding."""

import hashlib
import json
import math
import random
import sys
import tomllib
from pathlib import Path, PurePosixPath


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def labels_for_window(events: list[dict], classes: list[str], start: int, end: int) -> list[int]:
    """Use half-open time bounds and independent labels, including multi-label windows."""
    present = {e["label"] for e in events if e["head"] == "action" and start <= e["position_ms"] < end}
    return [int(name in present) for name in classes]


def normalise_events(events: list[dict], duration_ms: int) -> tuple[list[dict], list[dict]]:
    """Preserve raw annotations; move exact end-of-file points inward by one ms."""
    result, changes = [], []
    for event in events:
        point = event["position_ms"]
        if type(point) is not int or not 0 <= point <= duration_ms:
            raise ValueError("Invalid annotation time")
        copy = dict(event)
        if point == duration_ms:
            copy["position_ms"] = duration_ms - 1
            changes.append({"label": event["label"], "source_ms": point, "normalised_ms": point - 1})
        result.append(copy)
    return result, changes


def validate_splits(rows: list[dict], official: dict[str, set[str]]) -> None:
    owners: dict[str, str] = {}
    paths: set[str] = set()
    halves: dict[tuple[str, str], set[int]] = {}
    for row in rows:
        split, match, path = row["split"], row["match_id"], row["video_path"]
        if path in paths:
            raise ValueError(f"Duplicate video: {path}")
        paths.add(path)
        if match in owners and owners[match] != split:
            raise ValueError(f"Match overlaps splits: {match}")
        owners[match] = split
        if match not in official[split]:
            raise ValueError(f"Not in official {split}: {match}")
        halves.setdefault((split, match), set()).add(row["half"])
    if any(value != {1, 2} for value in halves.values()):
        raise ValueError("Each match must have exactly halves 1 and 2")
    for split, expected in official.items():
        actual = {match for match, owner in owners.items() if owner == split}
        if actual != expected:
            raise ValueError(f"Official match set mismatch: {split}")


def sample_pilot(rows: list[dict], events: dict[str, list[dict]], classes: list[str],
                 count: int, duration: int, seed: int) -> list[dict]:
    """Fixed 1:1 positive/background smoke sample, independent of input ordering."""
    if count < 2 * len(classes) or count % 2:
        raise ValueError("Pilot size must be even and cover every selected class")
    rng = random.Random(seed)
    rows = sorted(rows, key=lambda row: row["video_path"])
    pools = {name: [] for name in classes}
    for row in rows:
        for event in sorted(events[row["video_path"]], key=lambda e: (e["position_ms"], e["label"])):
            if event["head"] == "action" and event["label"] in pools:
                pools[event["label"]].append((row, event["position_ms"]))
    if any(not pool for pool in pools.values()):
        raise ValueError("Pilot source does not contain every selected class")
    selected, seen = [], set()
    for positive in (True, False):
        accepted = 0
        for _ in range(100000):
            if accepted == count // 2:
                break
            if positive:
                name = classes[accepted % len(classes)]
                row, point = rng.choice(pools[name])
                low = max(0, point - duration + 1)
                high = min(point, row["duration_ms"] - duration)
                if low > high:
                    continue
                start = rng.randint(low, high)
                origin = f"event_jitter:{name}"
            else:
                row = rng.choice(rows)
                if row["duration_ms"] < duration:
                    continue
                start = rng.randint(0, row["duration_ms"] - duration)
                origin = "uniform_background_rejection"
            end = start + duration
            target = labels_for_window(events[row["video_path"]], classes, start, end)
            key = (row["video_path"], start, end)
            if bool(any(target)) != positive or key in seen:
                continue
            seen.add(key)
            selected.append({"split": row["split"], "match_id": row["match_id"],
                             "video_path": row["video_path"], "start_ms": start,
                             "end_ms": end, "target": target, "origin": origin, "seed": seed})
            accepted += 1
        else:
            raise ValueError("Unable to sample enough distinct pilot windows")
    rng.shuffle(selected)
    return selected


def validate_pilot(pilot: list[dict], index: list[dict], events: dict[str, list[dict]],
                   classes: list[str], duration: int) -> None:
    lookup = {row["video_path"]: row for row in index}
    seen = set()
    for row in pilot:
        source = lookup[row["video_path"]]
        start, end = row["start_ms"], row["end_ms"]
        if row["split"] not in ("train", "valid") or row["split"] != source["split"]:
            raise ValueError("Invalid pilot split or test leakage")
        if row["match_id"] != source["match_id"]:
            raise ValueError("Pilot match does not match source")
        if not 0 <= start < end <= source["duration_ms"] or end - start != duration:
            raise ValueError("Invalid window bounds")
        if row["target"] != labels_for_window(events[row["video_path"]], classes, start, end):
            raise ValueError("Incorrect pilot target")
        key = (row["video_path"], start, end)
        if key in seen:
            raise ValueError("Duplicate pilot window")
        seen.add(key)
    for split in ("train", "valid"):
        subset = [row for row in pilot if row["split"] == split]
        if not subset or not any(not any(row["target"]) for row in subset):
            raise ValueError(f"No background in {split}")
        if not all(any(row["target"][k] for row in subset) for k in range(len(classes))):
            raise ValueError(f"Missing target class in {split}")


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def build_protocol(root: Path, output: Path) -> dict:
    task_path, config_path = root / "configs/task.toml", root / "configs/protocol.toml"
    task = tomllib.loads(task_path.read_text(encoding="utf-8"))
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    dataset = (root / task["dataset"]["root"]).resolve()
    classes, duration = task["task"]["classes"], task["window"]["duration_ms"]
    if len(set(classes)) != task["task"]["num_outputs"] or duration <= 0:
        raise ValueError("Invalid task classes/duration")
    if config["sampling"]["positive_fraction"] != 0.5:
        raise ValueError("This smoke sampler implements positive_fraction=0.5")
    if config["annotation_endpoint_policy"] != "exact_duration_to_duration_minus_1ms":
        raise ValueError("Unsupported annotation endpoint policy")
    if task["pilot"]["use_test"] or not task["pilot"]["use_official_train_validation_splits"]:
        raise ValueError("Pilot requires official train/valid only")
    header_path = root / ".cache/dataset-audit/soccer_headers.json"
    headers = json.loads(header_path.read_text(encoding="utf-8"))
    audit_path = root / "docs/checks/dataset-audit.windows.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    reference = root / ".cache/dataset-audit/reference"
    provenance = json.loads((reference / "provenance.json").read_text(encoding="utf-8"))
    if provenance["commit"] != config["evaluation"]["sdk_commit"]:
        raise ValueError("Official split revision does not match protocol")
    hashes = {"configs/task.toml": sha256(task_path), "configs/protocol.toml": sha256(config_path),
              "docs/checks/dataset-audit.windows.json": sha256(audit_path),
              ".cache/dataset-audit/reference/provenance.json": sha256(reference / "provenance.json"),
              ".cache/dataset-audit/soccer_headers.json": sha256(header_path)}
    index, events, official, endpoint_changes = [], {}, {}, []
    for split, setting, title in (("train", "train_manifest", "Train"),
                                  ("valid", "validation_manifest", "Valid"),
                                  ("test", "test_manifest", "Test")):
        source = dataset / task["dataset"][setting]
        hashes[source.relative_to(root).as_posix()] = sha256(source)
        if sha256(source) != audit["soccer"]["manifest_sha256"][split]:
            raise ValueError("Source manifest changed since header audit; rerun audit first")
        data = json.loads(source.read_text(encoding="utf-8"))
        ref = reference / f"SoccerNetGames{title}.json"
        hashes[ref.relative_to(root).as_posix()] = sha256(ref)
        tree = json.loads(ref.read_text(encoding="utf-8"))
        official[split] = {f"{league}/{season}/{match}" for league, seasons in tree.items()
                           for season, matches in seasons.items() for match in matches}
        for item in data["data"]:
            path = item["inputs"][0]["path"]
            relative = PurePosixPath(path)
            if relative.is_absolute() or ".." in relative.parts or "\\" in path:
                raise ValueError("Unsafe source video path")
            media = (dataset / path).resolve()
            if not media.is_relative_to(dataset) or not media.is_file():
                raise ValueError(f"Missing or unsafe video: {path}")
            header = headers[path]
            if not header["ok"] or not math.isfinite(header["duration_s"]) or header["duration_s"] <= 0:
                raise ValueError(f"Invalid cached header: {path}")
            duration_ms = math.floor(header["duration_s"] * 1000)
            half_names = {"1_224p.mkv": 1, "2_224p.mkv": 2}
            row = {"split": split, "match_id": str(relative.parent), "half": half_names[relative.name],
                   "video_path": path, "duration_ms": duration_ms, "bytes": media.stat().st_size}
            index.append(row)
            # Test annotations are not copied into training/validation manifests.
            if split != "test":
                events[path], changes = normalise_events(item["events"], duration_ms)
                endpoint_changes.extend({"split": split, "video_path": path, **change} for change in changes)
    index.sort(key=lambda row: (row["split"], row["video_path"]))
    validate_splits(index, official)
    pilot = []
    for split, key in (("train", "max_train_clips"), ("valid", "max_validation_clips")):
        pilot.extend(sample_pilot([row for row in index if row["split"] == split], events,
                                  classes, task["pilot"][key], duration, config["seed"]))
    validate_pilot(pilot, index, events, classes, duration)
    summary = {"schema_version": 1, "status": "metadata_checks_passed_not_training",
               "classes": classes, "seed": config["seed"], "input_sha256": hashes,
               "generator_sha256": sha256(Path(__file__)),
               "python_version": sys.version.split()[0],
               "duration_source": "cached_SAI7_ffprobe_headers_not_fresh_media_integrity_check",
               "endpoint_policy": "exact_duration_to_duration_minus_1ms",
               "endpoint_changes_train_valid": endpoint_changes,
               "splits": {}, "pilot": {}}
    for split in ("train", "valid", "test"):
        rows = [row for row in index if row["split"] == split]
        summary["splits"][split] = {"videos": len(rows), "matches": len({r["match_id"] for r in rows})}
    for split in ("train", "valid"):
        rows = [row for row in pilot if row["split"] == split]
        summary["pilot"][split] = {"windows": len(rows), "matches": len({r["match_id"] for r in rows}),
                                    "background": sum(not any(r["target"]) for r in rows),
                                    "class_counts": dict(zip(classes, [sum(r["target"][k] for r in rows)
                                                                       for k in range(len(classes))]))}
    output.mkdir(parents=True, exist_ok=True)
    for name, value in (("videos.json", index), ("pilot.train.json", [r for r in pilot if r["split"] == "train"]),
                        ("pilot.valid.json", [r for r in pilot if r["split"] == "valid"])):
        write_json(output / name, value)
    summary["output_sha256"] = {name: sha256(output / name)
                                for name in ("videos.json", "pilot.train.json", "pilot.valid.json")}
    write_json(output / "checks.json", summary)
    return summary
