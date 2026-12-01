"""Freeze matched replacements for two train-only data composition experiments."""

from collections import Counter, defaultdict
import json
import tomllib

from prepare_sai_quality_scale import window_key
from run_sai_quality_scale import BASELINE, ROOT, WORK, group_rows, identity, runner
from video_event_highlights.data.protocol import labels_for_window, normalise_events
from video_event_highlights.video.decoder import DecodeError
from video_event_highlights.video.sequential import SequentialWindows

OUT = ROOT / "runs/sai-quality-composition"
SWAPS = {"goal-negatives": 256, "diverse-shots": 80}


def event_points(events, label):
    return sorted({row["position_ms"] for row in events if row["head"] == "action" and row["label"] == label})


def within(points, row):
    return [point for point in points if row["start_ms"] <= point < row["end_ms"]]


def matched_replacements(arm, base, extra, classes, annotations, dataset, length, inputs):
    shot_label = "Shots on target"
    hard = arm == "goal-negatives"
    source_label = "Shots off target" if hard else shot_label
    shot_target = [int(name == shot_label) for name in classes]
    target = [0] * len(classes) if hard else shot_target
    origin = "uniform_background_rejection" if hard else f"event_jitter:{shot_label}"
    full = base + extra
    used = {window_key(row) for row in full}
    covered = Counter()
    for row in full:
        video = row["video_path"]
        covered.update((video, point) for point in within(annotations[video][shot_label], row))

    eligible = defaultdict(list)
    for index, row in enumerate(extra):
        if row["target"] == target and row["origin"] == origin:
            eligible[row["video_path"]].append(index)
    videos = sorted(eligible, key=lambda video: identity([44, arm, video]))
    for indices in eligible.values():
        indices.sort(key=lambda i: identity([44, arm, window_key(extra[i])]))
    used_anchors = set()
    rejected = set()
    added = {}
    records = {}
    anchors = {video: sorted(info[source_label], key=lambda point: identity([44, arm, video, point]))
               for video, info in annotations.items()}

    def replace(index, video):
        row = extra[index]
        info = annotations[video]
        previous = within(info[shot_label], row)
        if not hard and (len(previous) != 1 or covered[video, previous[0]] < 2):
            return False
        relative = length // 2 if hard else previous[0] - row["start_ms"]
        for anchor in anchors[video]:
            if (video, anchor) in used_anchors:
                continue
            if hard and any(abs(goal - anchor) <= 10000 for goal in info["Goal"]):
                continue
            if not hard and covered[video, anchor]:
                continue
            start, end = anchor - relative, anchor - relative + length
            key = video, start, end
            duration = row["duration_ms"]
            if (start < 0 or end > duration or key in used or key in rejected
                    or labels_for_window(info["events"], classes, start, end) != target):
                continue
            replacement = {**row, "start_ms": start, "end_ms": end, "seed": 44}
            if not hard and within(info[shot_label], replacement) != [anchor]:
                continue
            path = dataset / video
            if path.stat().st_mtime_ns != row["source_mtime_ns"]:
                raise ValueError(f"Source video changed: {path}")
            try:
                with SequentialWindows(path, [(start, end)], duration, inputs["frames"],
                                       inputs["decoder_max_timestamp_error_ms"], 1) as decoder:
                    (clip,) = decoder
                if any(clip.padded):
                    raise DecodeError("Unexpected padding")
            except DecodeError:
                rejected.add(key)
                continue
            added[index] = replacement
            records[index] = {"index": index, "video_path": video,
                              "old_start_ms": row["start_ms"], "new_start_ms": start,
                              "anchor_ms": anchor, "anchor_label": source_label}
            used.add(key)
            used_anchors.add((video, anchor))
            if not hard:
                covered[video, previous[0]] -= 1
                covered[video, anchor] += 1
            eligible[video].remove(index)
            return True
        return False

    def same_half_pairs():
        for _ in range(max(map(len, eligible.values()), default=0)):
            for video in videos:
                for index in eligible[video][:]:
                    if replace(index, video):
                        yield index
                        break

    count = SWAPS[arm]
    for _ in same_half_pairs():
        if len(added) == count:
            indices = sorted(added)
            return {"removed_additional_indices": indices, "added": [added[i] for i in indices],
                    "replacements": [records[i] for i in indices],
                    "summary": {"swaps": count, "matches": len({row["match_id"] for row in added.values()}),
                                "halves": len({row["video_path"] for row in added.values()}),
                                "new_unique_shots": 0 if hard else count,
                                "decode_rejected_candidates": len(rejected), "anchor_label": source_label}}
    raise ValueError(f"Only {len(added)} valid matched replacements for {arm}")


def main():
    parents = {"scale": "scale-plan.json", "run_plan": "run-plan.json", "pilot": "pilot.json",
               "additional_validation": "additional-validation.json",
               "additional_validation_plan": "additional-validation-plan.json", "repair": "train-repair.json"}
    hashes = {f"parent_{key}_sha256": runner.digest(WORK / file) for key, file in parents.items()}
    scale = runner.read_json(WORK / parents["scale"])
    pilot = runner.read_json(WORK / parents["pilot"])
    extra_report = runner.read_json(WORK / parents["additional_validation"])
    repair = runner.read_json(WORK / parents["repair"])
    old_path = BASELINE / "train-valid-plan.json"
    if (runner.digest(old_path) != scale["baseline_plan_sha256"]
            or pilot["identity"] != extra_report["identity"]
            or pilot["identity"] != identity(runner.read_json(WORK / parents["run_plan"]))
            or repair["run_identity"] != pilot["identity"] or pilot["train_repair_sha256"] != hashes["parent_repair_sha256"]):
        raise ValueError("Parent experiment provenance changed")
    task = tomllib.loads((ROOT / "configs/task.toml").read_text(encoding="utf-8"))
    inputs = tomllib.loads((ROOT / "configs/resnet18-input.toml").read_text(encoding="utf-8"))
    dataset = ROOT / task["dataset"]["root"]
    source = dataset / task["dataset"]["train_manifest"]
    if runner.digest(source) != scale["source_sha256"][source.relative_to(ROOT).as_posix()]:
        raise ValueError("Train labels changed")
    base = [row for block in runner.read_json(old_path)["splits"]["train"] for row in block]
    blocks = group_rows(scale["additional_train"])
    index = repair["block_index"]
    if blocks[index] != [repair["original"]]:
        raise ValueError("Parent training window repair changed")
    blocks[index] = [repair["replacement"]]
    extra = [row for block in blocks for row in block]
    if len(base) != 4096 or len(extra) != 4096 or len({window_key(row) for row in base + extra}) != 8192:
        raise ValueError("Parent training windows differ from the 8192-window control")
    durations = {row["video_path"]: row["duration_ms"] for row in base + extra if row["split"] == "train"}
    annotations = {}
    for item in runner.read_json(source)["data"]:
        video = item["inputs"][0]["path"]
        if video in durations:
            events, _ = normalise_events(item["events"], durations[video])
            annotations[video] = {"events": events, **{label: event_points(events, label) for label in
                                                      ("Goal", "Shots on target", "Shots off target")}}
    classes = scale["classes"]
    plan = {"schema_version": 1, **hashes, "classes": classes, "selection_seed": 44, "arms": {}}
    for arm in ("goal-negatives", "diverse-shots"):
        plan["arms"][arm] = matched_replacements(arm, base, extra, classes, annotations, dataset,
                                                 task["window"]["duration_ms"], inputs)
        print(arm, json.dumps(plan["arms"][arm]["summary"]), flush=True)
    runner.frozen_json(OUT / "composition-plan.json", plan)


if __name__ == "__main__":
    main()
