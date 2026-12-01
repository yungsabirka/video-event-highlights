"""Run the bounded decoding acceptance check, retaining metadata but no video frames."""

import hashlib
import platform
import time
from pathlib import Path

import av
import torch
import torchvision
from torch.utils.data import DataLoader

from .clips import SoccerNetClips
from .protocol import sha256, write_json


def validate_decoding(root: Path, output: Path) -> dict:
    started = time.perf_counter()
    report = {"ok": True, "scope": "96_pilot_windows_no_training_no_test",
              "versions": {"python": platform.python_version(), "av": av.__version__,
                           "torch": torch.__version__, "torchvision": torchvision.__version__},
              "input_config_sha256": sha256(root / "configs/resnet18-input.toml"),
              "manifest_checks_sha256": sha256(root / "experiments/manifests/soccernet-v1/checks.json"),
              "splits": {}, "errors": []}
    # Small CPU batches; restrict this CLI check, restoring the caller's thread count.
    old_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        for split in ("train", "valid"):
            dataset = SoccerNetClips(root, split)
            samples, max_error, decoded_count = [], 0.0, 0
            first_digest = None
            for i in range(len(dataset)):
                try:
                    item = dataset[i]
                    frames = item["frames"]
                    expected_shape = (dataset.config["frames"], 3, dataset.config["crop_size"], dataset.config["crop_size"])
                    if tuple(frames.shape) != expected_shape or not torch.isfinite(frames).all():
                        raise ValueError("Invalid model tensor")
                    if item["padded"].any():
                        raise ValueError("Full-length pilot window unexpectedly padded")
                    error = float((item["actual_ms"] - item["requested_ms"]).abs().max())
                    max_error = max(error, max_error)
                    decoded_count += item["decoded_frames"]
                    digest = hashlib.sha256(frames.numpy().tobytes()).hexdigest()
                    if i == 0:
                        first_digest = digest
                    samples.append({"index": i, "video_id": item["video_id"],
                                    "start_ms": item["start_ms"], "end_ms": item["end_ms"],
                                    "target": item["target"].tolist(), "max_timestamp_error_ms": error,
                                    "actual_ms": item["actual_ms"].tolist(), "tensor_sha256": digest})
                except Exception as error:
                    report["ok"] = False
                    report["errors"].append({"split": split, "index": i, "error": str(error)})
                if (i + 1) % 16 == 0:
                    print(f"{split}: checked {i+1}/{len(dataset)} windows", flush=True)
            repeated = dataset[0]
            repeat_digest = hashlib.sha256(repeated["frames"].numpy().tobytes()).hexdigest()
            if first_digest is None or first_digest != repeat_digest:
                raise ValueError("Repeated window is not deterministic")
            # Exercise the standard PyTorch batching contract as well as direct reads.
            batch = next(iter(DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)))
            if tuple(batch["frames"].shape) != (2, *expected_shape) or tuple(batch["target"].shape) != (2, 4):
                raise ValueError("Invalid DataLoader batch")
            report["splits"][split] = {"windows": len(samples), "frames": len(samples) * dataset.config["frames"],
                                        "max_timestamp_error_ms": max_error, "decoded_frames": decoded_count,
                                        "repeat_identical": True, "batch_size_two_ok": True, "samples": samples}
    except Exception as error:
        report["ok"] = False
        report["errors"].append({"error": str(error)})
    finally:
        torch.set_num_threads(old_threads)
    report["elapsed_seconds"] = time.perf_counter() - started
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    return report
