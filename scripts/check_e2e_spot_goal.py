"""Load the official SoccerNet E2E-Spot checkpoint and smoke-test one known goal."""

import argparse
from pathlib import Path
import sys
import time
from unittest.mock import patch
from zipfile import ZipFile

import torch

from run_sai19 import ROOT, atomic_json, digest, read_json
from video_event_highlights.video.decoder import decode_clip

CACHE = ROOT / ".cache/e2e-spot"
SOURCE_REV = "edec4201471beed631bed374bd0b95fcdc8a2f4f"
SOURCE = CACHE / f"spot-{SOURCE_REV}"
OUTPUT = ROOT / "runs/e2e-spot-reference/smoke.json"
ALIGNMENT = ROOT / "runs/sai-goal-centered/dataset-audit/720p/alignment.json"
FILES = {
    "source.zip": "40e017541d1b8767251db9cf38e1657cbf8ad17f27e201ae012775a92df2a36e",
    "config.json": "fbc11023b2fee287a42013453375709b6568830d1856961f3edeea69d35f3b47",
    "checkpoint_088.pt": "2d8376e96198c07f3e73c1712ffb1a4b2524feb4baa609479935c86d6eeb4ba3",
}


def load_model():
    for name, expected in FILES.items():
        if digest(CACHE / name) != expected:
            raise ValueError(f"Unexpected E2E-Spot file: {name}")
    with ZipFile(CACHE / "source.zip") as archive:
        for entry in archive.namelist():
            if entry.endswith(".py") and (CACHE / entry).read_bytes() != archive.read(entry):
                raise ValueError(f"Extracted author source differs from the pinned archive: {entry}")
    sys.path[:0] = [str(SOURCE), str(CACHE / "deps")]
    import timm
    from train_e2e import E2EModel

    if timm.__version__ != "0.5.4" or not Path(timm.__file__).resolve().is_relative_to(CACHE / "deps"):
        raise ValueError("Expected isolated timm 0.5.4")
    config = read_json(CACHE / "config.json")
    task = read_json(ROOT / "SoccerNet/videos-224p/train.json")
    classes = ["Background", *sorted(task["labels"]["action"]["labels"])]
    if len(classes) != config["num_classes"] + 1 or config["crop_dim"] is not None or "Goal" not in classes:
        raise ValueError("Incompatible SoccerNet class or input configuration")
    # The official checkpoint supplies every tensor. Avoid downloading initial ImageNet weights.
    create_model = timm.create_model
    with patch.object(timm, "create_model", side_effect=lambda name, pretrained: create_model(name, pretrained=False)):
        model = E2EModel.Impl(len(classes), config["feature_arch"], config["temporal_arch"],
                             config["clip_len"], config["modality"])
    model.load_state_dict(torch.load(CACHE / "checkpoint_088.pt", map_location="cpu", weights_only=True), strict=True)
    torch.backends.cudnn.benchmark = False
    return model.eval(), config, classes


def frames(path, duration, length):
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    first = 489600
    step = 480  # The author's SoccerNet extractor takes every 12th frame from the 25 fps source.
    clip = decode_clip(path, first - step // 2, first + step * length - step // 2, duration, length, 20, 1)
    if any(clip.padded) or any(abs(t - (first + i * step)) > 20 for i, t in enumerate(clip.actual_ms)):
        raise ValueError("Source frame timestamps differ from the author sampling grid")
    resized = np.stack([cv2.resize(frame, (398, 224)) if frame.shape[:2] != (224, 398) else frame
                        for frame in clip.frames])
    rgb = torch.from_numpy(resized).permute(0, 3, 1, 2).float() / 255
    mean = rgb.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = rgb.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return ((rgb - mean) / std).unsqueeze(0).contiguous(), clip.actual_ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Load the checkpoint on CPU without inference")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, config, classes = load_model()
    alignment = read_json(ALIGNMENT)
    sources = {"224p": ROOT / alignment["low"], "720p": ROOT / alignment["high"]}
    if not all(path.is_file() for path in sources.values()) or not any(
            row["time_ms"] == 520000 and row["pts_equal"] and row["best_visual_lag_ms"] == 0
            for row in alignment["anchors"]):
        raise ValueError("The aligned local goal clip is unavailable")
    print(f"Official checkpoint loaded strictly; Goal index {classes.index('Goal')}; both videos found", flush=True)
    if args.check:
        return
    if OUTPUT.exists():
        parser.error(f"Smoke report already exists: {OUTPUT}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the manual smoke test")
    model = model.cuda()
    target = 520000
    results = {}
    for name, path in sources.items():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        rgb, timestamps = frames(path, alignment["duration_ms"], config["clip_len"])
        with torch.inference_mode():
            logits = model(rgb.cuda())
            if logits.shape != (1, len(timestamps), len(classes)) or not torch.isfinite(logits).all():
                raise ValueError("Unexpected model output")
            goal = logits.softmax(-1)[0, :, classes.index("Goal")].cpu().tolist()
        best = max(range(len(goal)), key=goal.__getitem__)
        near = max((i for i, t in enumerate(timestamps) if abs(t - target) <= 2500), key=goal.__getitem__)
        results[name] = {"best_timestamp_ms": timestamps[best], "best_score": goal[best],
                         "best_within_tolerance_ms": timestamps[near], "score_within_tolerance": goal[near],
                         "seconds_decode_and_inference": time.perf_counter() - start,
                         "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                         "frames": [{"timestamp_ms": t, "goal_score": p} for t, p in zip(timestamps, goal, strict=True)]}
        print(f"{name}: peak at {timestamps[best] / 1000:.3f}s, score {goal[best]:.3f}", flush=True)
    atomic_json(OUTPUT, {"source_commit": SOURCE_REV, "inputs_sha256": FILES,
                        "model_commit": "10d07a4fb01f2eb76785e15552e5648bf0793509",
                        "target_ms": target, "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
                        "scope": "one 100-frame clip per source; RGB directly from decoder, no JPEG round trip",
                        "results": results})
    print(f"Stage complete: {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
