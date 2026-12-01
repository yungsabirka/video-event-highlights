"""Decode paired H07 rows once; checkpoint both spatial arms atomically."""

import time

import torch

import prepare_sai_goal_frame_pilot as preparation
from cache_sai_goal_data import make_extractor, windows_for
from video_event_highlights.data.clips import transform_frames
from video_event_highlights.features.full_frame import resnet_full_frame, video_full_frame
from video_event_highlights.features.native_batch import extract_native_batch
from video_event_highlights.features.preprocessing_reuse import SpatialFrameReuse
from video_event_highlights.video.decoder import DecodeError
from video_event_highlights.video.sequential import SequentialWindows

runner = preparation.runner


def group(model, family, source, intervals, duration, frames, config, profile, guard):
    crop, full = [], []
    timing = {"decode_seconds": 0., "crop_seconds": 0., "full_frame_seconds": 0.}
    size = 1 if family == "resnet18" else profile[family]["native_batch_size"]
    transform = None if family == "resnet18" else SpatialFrameReuse(config, family, profile["max_cache_bytes"])
    with SequentialWindows(source, intervals, duration, frames) as decoder:
        clips = iter(decoder)
        for start in range(0, len(intervals), size):
            guard.check()
            started = time.monotonic()
            batch = [next(clips) for _ in intervals[start:start + size]]
            if any(any(clip.padded) for clip in batch):
                raise DecodeError("Unexpected padding in an H07 full train interval")
            timing["decode_seconds"] += time.monotonic() - started
            started = time.monotonic()
            if family == "resnet18":
                crop.append(model(transform_frames(batch[0].frames, config)))
            else:
                crop.append(extract_native_batch(model, [transform(clip) for clip in batch]))
            timing["crop_seconds"] += time.monotonic() - started
            started = time.monotonic()
            if family == "resnet18":
                full.append(model(resnet_full_frame(batch[0].frames, config)))
            else:
                full.append(extract_native_batch(model, [video_full_frame(clip.frames, config, family) for clip in batch]))
            timing["full_frame_seconds"] += time.monotonic() - started
    return {"crop": torch.cat(crop), "full_frame": torch.cat(full)}, timing


def extract_pair(model, family, row, dataset, config, profile, guard):
    dimension = {"resnet18": 512, "x3d_s": 2048, "slowfast_r50": 2304}[family]
    count, flank = (32, 8) if family == "resnet18" else (6, 1)
    features = {arm: torch.zeros(count, dimension) for arm in preparation.ARMS}
    mask = torch.ones(count, dtype=torch.bool)
    source = dataset / row["video_path"]
    if source.stat().st_mtime_ns != row["source_mtime_ns"]:
        raise ValueError("H07 source video changed")
    left, center, right = windows_for(row, family, config)
    frames = config["frames"] if family == "resnet18" else config[family]["frames"]
    values, timing = group(model, family, source, center, row["duration_ms"], frames, config, profile, guard)
    for arm in preparation.ARMS:
        features[arm][flank:-flank] = values[arm]
    mask[flank:-flank] = False
    warnings = []
    for destination, interval in ((0, left), (count - flank, right)):
        if interval is None:
            continue
        try:
            values, elapsed = group(model, family, source, [interval], row["duration_ms"],
                8 if family == "resnet18" else frames, config, profile, guard)
        except DecodeError as error:
            if str(error) != "No frame within requested timestamp tolerance":
                raise
            warnings.append({"start_ms": interval[0], "end_ms": interval[1], "reason": str(error)})
        else:
            for arm in preparation.ARMS:
                features[arm][destination:destination + flank] = values[arm]
            mask[destination:destination + flank] = False
            for key in timing:
                timing[key] += elapsed[key]
    return features, mask, warnings, timing


def read_split(prepared, plan, family, split, guard, run_id):
    records = plan["samples"][split]
    count, dim = (32, 512) if family == "resnet18" else (6, 2048 if family == "x3d_s" else 2304)
    features = {arm: torch.empty(len(records), count, dim) for arm in preparation.ARMS}
    masks = torch.empty(len(records), count, dtype=torch.bool)
    labels = torch.tensor([[item["target"]] for item in records], dtype=torch.float32)
    toml = preparation.previous.base.previous.matched.toml
    config = toml("resnet18-input.toml" if family == "resnet18" else "video-extractors.toml")
    profile = toml("video-preprocessing.toml")
    cache_id = preparation.audio.baseline.extractors.identity([run_id, family, split])
    model = None
    for i, item in enumerate(records):
        guard.check(boundary=True)
        row = item["window"]
        if (prepared[0]["dataset"] / row["video_path"]).stat().st_mtime_ns != row["source_mtime_ns"]:
            raise ValueError("H07 source video changed; cached pairs cannot be silently reused")
        path = preparation.WORK / "cache" / family / split / f"{i:05d}.pt"
        if not path.exists():
            if model is None:
                model = make_extractor(family)
            try:
                values, mask, warnings, timing = extract_pair(model, family, row, prepared[0]["dataset"], config, profile, guard)
            except DecodeError as error:
                runner.atomic_json(preparation.WORK / "decode-failure.json", {"identity": run_id, "family": family,
                    "split": split, "index": i, "row": row, "error": str(error),
                    "policy": "Stop both arms; no replacement, sample deletion or central masking"})
                raise
            guard.cache_write(path, {"identity": cache_id, "index": i,
                "row_key": list(preparation.previous.preparation.key(row)), "features": values, "padded": mask,
                "unavailable_flanks": warnings, "timing": timing})
        saved = runner.load_tensor(path)
        if (saved["identity"] != cache_id or saved["index"] != i
                or saved["row_key"] != list(preparation.previous.preparation.key(row))
                or saved["padded"].dtype != torch.bool or saved["padded"].shape != (count,)
                or saved["padded"].all() or set(saved["features"]) != set(preparation.ARMS)):
            raise ValueError("Invalid H07 paired cache")
        flank = 8 if family == "resnet18" else 1
        if saved["padded"][flank:-flank].any():
            raise ValueError("Unexpected masked central H07 features")
        masks[i] = saved["padded"]
        for arm in preparation.ARMS:
            value = saved["features"][arm]
            if (value.shape != (count, dim) or value.dtype != torch.float32 or not torch.isfinite(value).all()
                    or value[saved["padded"]].count_nonzero()):
                raise ValueError("Invalid H07 embedding")
            features[arm][i] = value
        if (i + 1) % 16 == 0 or i + 1 == len(records):
            print(f"H07 {family} {split}: paired cache {i + 1}/{len(records)}", flush=True)
    del model
    torch.cuda.empty_cache()
    return {arm: (features[arm], masks, labels) for arm in preparation.ARMS}
