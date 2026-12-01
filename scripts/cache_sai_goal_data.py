"""H06 extra sparse-32s feature cache, with row checkpoints and unchanged recipes."""

import torch

import prepare_sai_goal_data as preparation
from run_sai_goal_extractors import read_features
from video_event_highlights.data.clips import transform_frames
from video_event_highlights.features.native_batch import extract_native_batch
from video_event_highlights.features.preprocessing_reuse import SpatialFrameReuse
from video_event_highlights.features.resnet import FrozenResNet18
from video_event_highlights.features.video_models import FrozenVideoExtractor, subclip_bounds
from video_event_highlights.video.decoder import DecodeError
from video_event_highlights.video.sequential import SequentialWindows

ROOT, runner = preparation.ROOT, preparation.runner


def windows_for(row, family, config):
    start, end, duration = row["start_ms"], row["end_ms"], row["duration_ms"]
    if family == "resnet18":
        central, width = [(start, end)], 4000
    else:
        central = subclip_bounds(start, end, config[family], config["subclips"])
        width = subclip_bounds(0, 8000, config[family], count=1)[0][1]
    left, right = (start - 12000, start - 12000 + width), (end + 12000 - width, end + 12000)
    return (left if left[0] >= 0 else None), central, (right if right[1] <= duration else None)


def make_extractor(family):
    if family == "resnet18":
        weights = runner.read_json(ROOT / "configs/resnet18-weights.json")
        return FrozenResNet18(ROOT / weights["path"], weights["sha256"]).cuda()
    weights = runner.read_json(ROOT / "configs/video-weights.json")[family]
    return FrozenVideoExtractor(family, ROOT / weights["path"], weights["sha256"]).cuda()


def native_group(model, source, intervals, duration, config, family, profile, guard):
    recipe = config[family]
    transform = SpatialFrameReuse(config, family, profile["max_cache_bytes"])
    embeddings = []
    with SequentialWindows(source, intervals, duration, recipe["frames"]) as decoder:
        clips = iter(decoder)
        for start in range(0, len(intervals), profile[family]["native_batch_size"]):
            guard.check()
            batch = [next(clips) for _ in intervals[start:start + profile[family]["native_batch_size"]]]
            if any(any(clip.padded) for clip in batch):
                raise DecodeError("Unexpected padding in a full native train interval")
            embeddings.append(extract_native_batch(model, [transform(clip) for clip in batch]))
    return torch.cat(embeddings)


def extract_row(model, family, row, dataset, config, profile, guard, central=None):
    dimension = {"resnet18": 512, "x3d_s": 2048, "slowfast_r50": 2304}[family]
    flank = 8 if family == "resnet18" else 1
    count = 32 if family == "resnet18" else 6
    features = torch.zeros(count, dimension)
    mask = torch.ones(count, dtype=torch.bool)
    source = dataset / row["video_path"]
    if source.stat().st_mtime_ns != row["source_mtime_ns"]:
        raise ValueError(f"Source video changed: {source}")
    left, middle, right = windows_for(row, family, config)
    if family == "resnet18":
        features[8:24], mask[8:24] = central
    else:
        features[1:5] = native_group(model, source, middle, row["duration_ms"], config, family, profile, guard)
        mask[1:5] = False
    unavailable = []
    for destination, interval in ((0, left), (count - flank, right)):
        if interval is None:
            continue
        try:
            if family == "resnet18":
                with SequentialWindows(source, [interval], row["duration_ms"], 8,
                                       config["decoder_max_timestamp_error_ms"], config["decoder_threads"]) as decoder:
                    (clip,) = decoder
                value = model(transform_frames(clip.frames, config))
            else:
                value = native_group(model, source, [interval], row["duration_ms"], config, family, profile, guard)
        except DecodeError as error:
            if str(error) != "No frame within requested timestamp tolerance":
                raise
            unavailable.append({"start_ms": interval[0], "end_ms": interval[1], "reason": str(error)})
        else:
            features[destination:destination + flank] = value
            mask[destination:destination + flank] = False
    return features, mask, unavailable


def read_extra(prepared, plan, family, labels, guard, run_id):
    root = preparation.WORK
    rows = plan["samples"]["extra4096"]
    count, dimension = (32, 512) if family == "resnet18" else (6, 2048 if family == "x3d_s" else 2304)
    features, masks = torch.empty(len(rows), count, dimension), torch.empty(len(rows), count, dtype=torch.bool)
    config_name = "resnet18-input.toml" if family == "resnet18" else "video-extractors.toml"
    config = preparation.previous.previous.previous.matched.toml(config_name)
    profile = preparation.previous.previous.previous.matched.toml("video-preprocessing.toml")
    central = None
    if family == "resnet18":
        central = read_features(prepared[0]["caches"][1], family, guard)[:2]
    cache_id = preparation.audio.baseline.extractors.identity([run_id, family, "extra32"])
    model = None
    for i, row in enumerate(rows):
        guard.check(boundary=True)
        path = root / "cache" / family / f"{i:05d}.pt"
        if not path.exists():
            if model is None:
                model = make_extractor(family)
            try:
                values, padded, warnings = extract_row(model, family, row, prepared[0]["dataset"], config,
                    profile, guard, None if central is None else (central[0][i], central[1][i]))
            except DecodeError as error:
                runner.atomic_json(root / "decode-failure.json", {"identity": run_id, "family": family,
                    "extra_index": i, "row": row, "error": str(error),
                    "policy": "Stop; retain completed cache rows. No silent sample replacement or central masking."})
                raise
            guard.cache_write(path, {"identity": cache_id, "index": i, "row_key": list(preparation.key(row)),
                                    "features": values, "padded": padded, "unavailable_flanks": warnings})
        saved = runner.load_tensor(path)
        if (saved["identity"] != cache_id or saved["index"] != i or saved["row_key"] != list(preparation.key(row))
                or saved["features"].shape != (count, dimension) or saved["features"].dtype != torch.float32
                or not torch.isfinite(saved["features"]).all() or saved["padded"].shape != (count,)
                or saved["padded"].dtype != torch.bool or saved["padded"].all()):
            raise ValueError(f"Invalid expanded train cache: {path}")
        features[i], masks[i] = saved["features"], saved["padded"]
        if (i + 1) % 32 == 0 or i + 1 == len(rows):
            print(f"H06 {family}: extra32 cache {i + 1}/{len(rows)}", flush=True)
    del model, central
    torch.cuda.empty_cache()
    return features, masks, labels[4096:]
