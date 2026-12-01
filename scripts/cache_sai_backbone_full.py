"""Crop ResNet frozen/adapt banks: decode once, cache both weight-specific outputs."""
import time

import numpy as np
import torch

import cache_sai_goal_frame_full as layout_source
import run_sai_backbone_quality_pilot as pilot
from video_event_highlights.data.clips import transform_frames
from video_event_highlights.video.decoder import DecodeError
from video_event_highlights.video.sequential import SequentialWindows

runner, ROOT = pilot.runner, pilot.ROOT
WORK = ROOT / "runs/sai-backbone-full"
ARMS = pilot.ARMS


def layout(rows, config):
    return layout_source.layout(rows, "resnet18", config)


def validate_chunk(saved, cache_id, offset, keys):
    if saved["identity"] != cache_id or saved["offset"] != offset or saved["keys"] != keys:
        raise ValueError("Paired bank weights/protocol/token order changed")
    if set(saved["features"]) != set(ARMS):
        raise ValueError("Paired bank requires both arms")
    for values in saved["features"].values():
        layout_source.valid_features(values, ~saved["usable"], len(keys), 512)


def bank_chunk(models, source, keys, duration, config, budget, guard):
    """Original crop/PTS recipe. Retry individually only to isolate known PTS gaps."""
    started = time.monotonic()
    output = {arm: torch.zeros(len(keys), 512) for arm in ARMS}
    usable = torch.ones(len(keys), dtype=torch.bool)
    failures = []
    intervals = [(key - .5, key + .5) for key in keys]

    def apply(frames, start):
        x = transform_frames(np.concatenate(frames), config)
        for arm in ARMS:
            with torch.inference_mode():
                values = models[arm][0](x, frame_batch_size=budget["frame_batch_size"])
            if values.shape != (len(frames), 512) or values.dtype != torch.float32 or not torch.isfinite(values).all():
                raise ValueError("Invalid paired backbone output")
            output[arm][start:start + len(frames)] = values.cpu()

    try:
        with SequentialWindows(source, intervals, duration, 1, config["decoder_max_timestamp_error_ms"], config["decoder_threads"]) as decoder:
            pending = []
            for i, clip in enumerate(decoder):
                guard.check()
                if any(clip.padded):
                    raise DecodeError("Unexpected padding in paired frame bank")
                pending.append(clip.frames)
                if len(pending) == budget["frame_batch_size"] or i + 1 == len(keys):
                    apply(pending, i + 1 - len(pending))
                    pending.clear()
    except DecodeError as error:
        if str(error) != "No frame within requested timestamp tolerance":
            raise
        # Replace every slot, including any partially written prefix of the failed chunk.
        for i, interval in enumerate(intervals):
            guard.check()
            try:
                with SequentialWindows(source, [interval], duration, 1, config["decoder_max_timestamp_error_ms"], config["decoder_threads"]) as decoder:
                    (clip,) = decoder
                if any(clip.padded):
                    raise DecodeError("Unexpected padding in paired frame bank")
            except DecodeError as individual:
                if str(individual) != "No frame within requested timestamp tolerance":
                    raise
                usable[i] = False
                for arm in ARMS:
                    output[arm][i].zero_()
                failures.append({"index": i, "key": keys[i], "error": str(individual)})
            else:
                apply([clip.frames], i)
    return output, usable, failures, time.monotonic() - started


def window_masks(usable, indices):
    mask = ~usable[indices]
    if mask[:, 8:24].any():
        raise DecodeError("Unavailable central tokens; no windows or reference events removed")
    # Preserve all-or-nothing distant flank masking from the pilot.
    mask[:, :8] = mask[:, :8].any(1, keepdim=True)
    mask[:, -8:] = mask[:, -8:].any(1, keepdim=True)
    return mask


def read_half(plan, dataset, models_factory, split, half_index, rows, guard, run_id):
    config = plan["input_config"]
    keys, indices = layout(rows, config)
    source = layout_source.check_source(dataset, rows[0])
    banks = {arm: torch.zeros(len(keys) + 1, 512) for arm in ARMS}
    usable = torch.zeros(len(keys) + 1, dtype=torch.bool)
    cache_id = pilot.identity([run_id, split, rows[0]["video_path"]])
    size = plan["budget"]["bank_chunk_size"]
    manifests = []
    for offset in range(0, len(keys), size):
        guard.check(boundary=True)
        current = keys[offset:offset + size]
        path = WORK / "cache/banks" / split / f"half-{half_index:02d}" / f"{offset:06d}.pt"
        if not path.exists():
            values, ok, failures, elapsed = bank_chunk(models_factory(), source, current, rows[0]["duration_ms"], config, plan["budget"], guard)
            guard.cache_write(path, {"identity": cache_id, "offset": offset, "keys": current,
                "features": values, "usable": ok, "failures": failures, "extraction_seconds": elapsed})
        saved = runner.load_tensor(path)
        validate_chunk(saved, cache_id, offset, current)
        for arm in ARMS:
            banks[arm][offset + 1:offset + 1 + len(current)] = saved["features"][arm]
        usable[offset + 1:offset + 1 + len(current)] = saved["usable"]
        manifests.append({"path": path.relative_to(ROOT).as_posix(), "sha256": runner.digest(path),
                          "unavailable_frames": int((~saved["usable"]).sum())})
        if offset % (size * 8) == 0 or offset + size >= len(keys):
            print(f"H08 ResNet full {split} half {half_index + 1}/{len(plan['validation_rows'][split])}: bank {min(offset + size, len(keys))}/{len(keys)}", flush=True)
    try:
        masks = window_masks(usable, indices)
    except DecodeError as error:
        runner.atomic_json(WORK / "decode-failure.json", {"identity": run_id, "split": split,
            "half_index": half_index, "video": rows[0]["video_path"], "error": str(error)})
        raise
    return banks, indices, masks, manifests


def predict_banks(models, banks, indices, masks, size, guard):
    output = {arm: [] for arm in ARMS}
    with torch.inference_mode():
        for start in range(0, len(indices), size):
            guard.check()
            selected = indices[start:start + size]
            padded = masks[start:start + size]
            for arm in ARMS:
                head = models[arm][1].eval()
                device = next(head.parameters()).device
                values = banks[arm][selected].clone()
                values[padded] = 0
                logits = head(values.to(device), padded.to(device)).cpu()
                if logits.shape != (len(selected), 1) or not torch.isfinite(logits).all():
                    raise ValueError("Invalid full-match paired logits")
                output[arm].append(logits)
    return {arm: torch.cat(chunks) for arm, chunks in output.items()}
