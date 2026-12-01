"""Full-frame H07 train rows and deduplicated full-half embedding banks."""

import numpy as np
import torch

import run_sai_goal_frame_pilot as pilot
from cache_sai_goal_data import make_extractor, windows_for
from video_event_highlights.features.full_frame import resnet_full_frame
from video_event_highlights.features.full_frame_reuse import FullFrameReuse
from video_event_highlights.features.native_batch import extract_native_batch
from video_event_highlights.video.decoder import DecodeError, frame_centres
from video_event_highlights.video.sequential import SequentialWindows

ROOT, runner, audio = pilot.ROOT, pilot.runner, pilot.audio
WORK = ROOT / "runs/sai-goal-frame-full"
DIMENSIONS = {"resnet18": 512, "slowfast_r50": 2304}


def row_keys(row, family, config):
    left, central, right = windows_for(row, family, config)
    if family == "resnet18":
        return ([None] * 8 if left is None else frame_centres(*left, 8)) + frame_centres(*central[0], 16) + (
            [None] * 8 if right is None else frame_centres(*right, 8))
    return [left, *central, right]


def layout(rows, family, config):
    if not rows or len({r["video_path"] for r in rows}) != 1:
        raise ValueError("An embedding bank must contain one video half")
    requests = [row_keys(row, family, config) for row in rows]
    keys = sorted({key for row in requests for key in row if key is not None})
    lookup = {key: i + 1 for i, key in enumerate(keys)}
    return keys, torch.tensor([[lookup.get(key, 0) for key in row] for row in requests], dtype=torch.long)


def configs(family):
    toml = pilot.base.previous.matched.toml
    return toml("resnet18-input.toml" if family == "resnet18" else "video-extractors.toml"), toml("video-preprocessing.toml")


def check_source(dataset, row):
    source = dataset / row["video_path"]
    if source.stat().st_mtime_ns != row["source_mtime_ns"]:
        raise ValueError(f"Full H07 source changed: {source}")
    return source


def group(model, family, source, intervals, duration, frames, config, profile, guard):
    result = []
    transform = None if family == "resnet18" else FullFrameReuse(config, family, profile["max_cache_bytes"])
    size = 1 if family == "resnet18" else profile[family]["native_batch_size"]
    with SequentialWindows(source, intervals, duration, frames) as decoder:
        clips = iter(decoder)
        for start in range(0, len(intervals), size):
            guard.check()
            batch = [next(clips) for _ in intervals[start:start + size]]
            if any(any(clip.padded) for clip in batch):
                raise DecodeError("Unexpected central padding")
            if family == "resnet18":
                result.append(model(resnet_full_frame(batch[0].frames, config)))
            else:
                result.append(extract_native_batch(model, [transform(clip) for clip in batch]))
    return torch.cat(result)


def extract_row(model, family, source, row, config, profile, guard):
    count, flank = (32, 8) if family == "resnet18" else (6, 1)
    features, mask = torch.zeros(count, DIMENSIONS[family]), torch.ones(count, dtype=torch.bool)
    left, central, right = windows_for(row, family, config)
    frames = 16 if family == "resnet18" else config[family]["frames"]
    features[flank:-flank] = group(model, family, source, central, row["duration_ms"], frames, config, profile, guard)
    mask[flank:-flank] = False
    warnings = []
    for start, interval in ((0, left), (count - flank, right)):
        if interval is None:
            continue
        try:
            value = group(model, family, source, [interval], row["duration_ms"],
                          8 if family == "resnet18" else frames, config, profile, guard)
        except DecodeError as error:
            if str(error) != "No frame within requested timestamp tolerance":
                raise
            warnings.append({"start_ms": interval[0], "end_ms": interval[1], "reason": str(error)})
        else:
            features[start:start + flank], mask[start:start + flank] = value, False
    return features, mask, warnings


def valid_features(values, mask, count, dim):
    if (values.shape != (count, dim) or values.dtype != torch.float32 or not torch.isfinite(values).all()
            or mask.shape != (count,) or mask.dtype != torch.bool or values[mask].count_nonzero()):
        raise ValueError("Invalid full H07 cached features")


def train_data(prepared, plan, family, guard, run_id):
    rows = plan["train_rows"]
    count, flank = (32, 8) if family == "resnet18" else (6, 1)
    features, masks = torch.empty(len(rows), count, DIMENSIONS[family]), torch.empty(len(rows), count, dtype=torch.bool)
    config, profile = configs(family)
    cache_id = audio.baseline.extractors.identity([run_id, family, "train"])
    model = None
    for index, row in enumerate(rows):
        guard.check(boundary=True)
        source = check_source(prepared[0]["dataset"], row)
        reuse = plan["pilot_train_reuse"][family].get(str(index))
        if reuse is not None:
            path = ROOT / reuse["path"]
            if runner.digest(path) != reuse["sha256"]:
                raise ValueError("Verified pilot train cache changed")
            saved = runner.load_tensor(path)
            if saved["identity"] != reuse["identity"] or saved["row_key"] != list(pilot.previous.preparation.key(row)):
                raise ValueError("Pilot train source mismatch")
            values, mask = saved["features"]["full_frame"], saved["padded"]
        else:
            path = WORK / "cache/train" / family / f"{index:05d}.pt"
            if not path.exists():
                if model is None:
                    model = make_extractor(family)
                try:
                    values, mask, warnings = extract_row(model, family, source, row, config, profile, guard)
                except DecodeError as error:
                    runner.atomic_json(WORK / "decode-failure.json", {"identity": run_id, "split": "train", "family": family,
                        "index": index, "row": row, "error": str(error), "policy": "Stop, no silent replacement"})
                    raise
                guard.cache_write(path, {"identity": cache_id, "index": index,
                    "row_key": list(pilot.previous.preparation.key(row)), "features": values,
                    "padded": mask, "unavailable_flanks": warnings})
            saved = runner.load_tensor(path)
            if (saved["identity"] != cache_id or saved["index"] != index
                    or saved["row_key"] != list(pilot.previous.preparation.key(row))):
                raise ValueError("Full H07 train cache changed identity")
            values, mask = saved["features"], saved["padded"]
        valid_features(values, mask, count, DIMENSIONS[family])
        if mask[flank:-flank].any():
            raise ValueError("Masked central train token")
        features[index], masks[index] = values, mask
        if (index + 1) % 64 == 0 or index + 1 == len(rows):
            print(f"H07 full {family} train {index + 1}/{len(rows)}", flush=True)
    del model
    torch.cuda.empty_cache()
    return features, masks, prepared[2][0]


def bank_chunk(model, family, source, keys, duration, config, profile, guard):
    intervals = [(key - .5, key + .5) for key in keys] if family == "resnet18" else keys
    frames = 1 if family == "resnet18" else config[family]["frames"]
    output = torch.zeros(len(keys), DIMENSIONS[family])
    usable = torch.ones(len(keys), dtype=torch.bool)
    failures = []
    try:
        if family == "resnet18":
            with SequentialWindows(source, intervals, duration, 1) as decoder:
                pending = []
                for i, clip in enumerate(decoder):
                    guard.check()
                    pending.append(clip.frames)
                    if len(pending) == 16 or i + 1 == len(keys):
                        value = model(resnet_full_frame(np.concatenate(pending), config))
                        output[i + 1 - len(pending):i + 1] = value
                        pending.clear()
        else:
            output[:] = group(model, family, source, intervals, duration, frames, config, profile, guard)
    except DecodeError as error:
        if str(error) != "No frame within requested timestamp tolerance":
            raise
        # Isolate individual missing token requests; never remove a reference event.
        for i, interval in enumerate(intervals):
            guard.check()
            try:
                output[i] = group(model, family, source, [interval], duration, frames, config, profile, guard)[0]
            except DecodeError as individual:
                if str(individual) != "No frame within requested timestamp tolerance":
                    raise
                output[i].zero_()
                usable[i] = False
                failures.append({"index": i, "key": keys[i], "error": str(individual)})
    return output, usable, failures


def half_data(prepared, plan, family, split, half_index, rows, guard, run_id):
    config, profile = configs(family)
    keys, indices = layout(rows, family, config)
    source = check_source(prepared[0]["dataset"], rows[0])
    bank = torch.zeros(1 + len(keys), DIMENSIONS[family])
    usable = torch.zeros(1 + len(keys), dtype=torch.bool)
    cache_id = audio.baseline.extractors.identity([run_id, family, split, rows[0]["video_path"]])
    size, model = plan["budget"]["bank_chunk_size"], None
    for offset in range(0, len(keys), size):
        guard.check(boundary=True)
        current = keys[offset:offset + size]
        path = WORK / "cache/banks" / family / split / f"half-{half_index:02d}" / f"{offset:06d}.pt"
        serialized = [list(key) if isinstance(key, tuple) else key for key in current]
        if not path.exists():
            if model is None:
                model = make_extractor(family)
            values, ok, failures = bank_chunk(model, family, source, current, rows[0]["duration_ms"], config, profile, guard)
            guard.cache_write(path, {"identity": cache_id, "offset": offset, "keys": serialized,
                                    "features": values, "usable": ok, "failures": failures})
        saved = runner.load_tensor(path)
        if saved["identity"] != cache_id or saved["offset"] != offset or saved["keys"] != serialized:
            raise ValueError("Full H07 bank changed identity or token order")
        valid_features(saved["features"], ~saved["usable"], len(current), DIMENSIONS[family])
        bank[offset + 1:offset + 1 + len(current)] = saved["features"]
        usable[offset + 1:offset + 1 + len(current)] = saved["usable"]
        if offset % (size * 8) == 0 or offset + size >= len(keys):
            print(f"H07 full {family} {split} half {half_index + 1}: bank {min(offset + size, len(keys))}/{len(keys)}", flush=True)
    del model
    torch.cuda.empty_cache()
    mask = ~usable[indices]
    flank = 8 if family == "resnet18" else 1
    if mask[:, flank:-flank].any():
        runner.atomic_json(WORK / "decode-failure.json", {"identity": run_id, "split": split, "family": family,
            "half_index": half_index, "video": rows[0]["video_path"],
            "policy": "Stop on unavailable central tokens; retain caches and all reference events"})
        raise DecodeError("Unavailable central tokens in full H07 validation; no windows removed")
    # Match the historical all-or-nothing flank mask, including PTS gaps.
    for section in (slice(0, flank), slice(-flank, None)):
        mask[:, section] = mask[:, section].any(1, keepdim=True)
    features = bank[indices]
    features[mask] = 0
    return features, mask


def calibration_data(prepared, plan, family, guard, run_id):
    features, masks = [], []
    for i, rows in enumerate(plan["validation_rows"]["calibration"].values()):
        x, mask = half_data(prepared, plan, family, "calibration", i, rows, guard, run_id)
        features.append(x)
        masks.append(mask)
    return torch.cat(features), torch.cat(masks), prepared[2][1]
