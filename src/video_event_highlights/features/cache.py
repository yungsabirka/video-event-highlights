"""Content-addressed per-window feature cache shared by pooling and Transformer."""

import hashlib
import json
import time
import tomllib
from pathlib import Path

import torch
import torchvision
import av
from torch.utils.data import Dataset

from .resnet import FrozenResNet18
from ..data.clips import SoccerNetClips
from ..data.protocol import sha256, write_json
from ..training.config import local_path
from ..training.state import seed_everything
from ..video.decoder import frame_centres


def fingerprint(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class FeatureCache(Dataset):
    """Validate metadata once; checksum and load only the requested window on access."""
    def __init__(self, folder: Path, expected_identity: dict, split: str):
        self.folder = folder
        index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
        if index["identity"] != expected_identity or index["key"] != fingerprint(expected_identity):
            raise ValueError("Incompatible feature cache identity")
        self.entries = [row for row in index["entries"] if row["split"] == split]
        if not self.entries or split not in ("train", "valid"):
            raise ValueError("Missing or unsupported cache split")
        self.key, self.identity = index["key"], expected_identity

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        entry = self.entries[index]
        path = (self.folder / entry["file"]).resolve()
        if not path.is_relative_to(self.folder.resolve()) or sha256(path) != entry["sha256"]:
            raise ValueError("Feature shard checksum/path mismatch")
        item = torch.load(path, map_location="cpu", weights_only=True)
        if item["key"] != self.key or item["window"] != entry["window"]:
            raise ValueError("Feature shard metadata mismatch")
        t, d = self.identity["shape"]
        if tuple(item["features"].shape) != (t, d) or item["features"].dtype != torch.float32 or not torch.isfinite(item["features"]).all():
            raise ValueError("Invalid feature tensor")
        for name in ("requested_ms", "actual_ms", "padded"):
            if item[name].shape != (t,):
                raise ValueError("Invalid timestamp/mask shape")
        expected_times = torch.tensor(frame_centres(entry["window"]["start_ms"], entry["window"]["end_ms"], t), dtype=torch.float64)
        if not torch.equal(item["requested_ms"], expected_times) or not torch.isfinite(item["actual_ms"]).all():
            raise ValueError("Invalid cached timestamps")
        if (item["actual_ms"].diff() < 0).any() or (item["actual_ms"] - item["requested_ms"]).abs().max() > self.identity["max_timestamp_error_ms"]:
            raise ValueError("Cached timestamps exceed decoder tolerance")
        if not torch.equal(item["target"], torch.tensor(entry["window"]["target"], dtype=torch.float32)):
            raise ValueError("Feature target mismatch")
        return item


def build_features(root: Path, config_path: Path, output: Path) -> dict:
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if config["schema_version"] != 1 or config["dtype"] != "float32" or config["feature_dim"] != 512:
        raise ValueError("Unsupported cache schema/dtype/dimension")
    if config["device"] not in ("cpu", "cuda") or config["frame_batch_size"] <= 0:
        raise ValueError("Unsupported extraction device/batch")
    if config["device"] == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; no silent CPU fallback")
    manifest = local_path(root, config["manifest_dir"])
    input_path = local_path(root, config["input_config"])
    inputs = tomllib.loads(input_path.read_text(encoding="utf-8"))
    if inputs["weights_recipe"] != "ResNet18_Weights.IMAGENET1K_V1" or inputs["random_augmentation"]:
        raise ValueError("Cache requires the deterministic pretrained recipe")
    weights_path = local_path(root, config["weights_config"])
    weights = json.loads(weights_path.read_text(encoding="utf-8"))
    seed_everything(config["seed"])
    torch.set_num_threads(config["cpu_threads"])
    datasets = {split: SoccerNetClips(root, split, manifest, input_path) for split in ("train", "valid")}
    identity = {"schema_version": 1, "architecture": "resnet18_fc_identity", "shape": [inputs["frames"], 512],
                "weights_sha256": weights["sha256"], "input_config_sha256": sha256(input_path),
                "extraction_config_sha256": sha256(config_path),
                "manifest_sha256": {p.name: sha256(p) for p in sorted(manifest.glob("*.json"))},
                "code_sha256": {name: sha256(root / "src/video_event_highlights" / name)
                                for name in ("features/cache.py", "features/resnet.py", "data/clips.py", "video/decoder.py")},
                "versions": {"torch": str(torch.__version__), "torchvision": str(torchvision.__version__), "av": av.__version__},
                "dtype": "float32", "device": config["device"], "deterministic": True,
                "max_timestamp_error_ms": inputs["decoder_max_timestamp_error_ms"]}
    key = fingerprint(identity)
    folder = local_path(root, config["cache_root"]) / key
    model = FrozenResNet18(local_path(root, weights["path"]), weights["sha256"]).to(config["device"])
    folder.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    reused = (folder / "index.json").exists()
    if not reused:
        entries = []
        for split, dataset in datasets.items():
            for i in range(len(dataset)):
                item = dataset[i]
                features = model(item["frames"], config["frame_batch_size"])
                window = dataset.windows[i]
                shard = {"key": key, "window": window, "features": features,
                         **{name: item[name] for name in ("target", "requested_ms", "actual_ms", "padded")}}
                name = f"{split}-{i:05d}.pt"
                temporary = folder / (name + ".tmp")
                torch.save(shard, temporary)
                temporary.replace(folder / name)
                entries.append({"split": split, "file": name, "window": window, "sha256": sha256(folder / name)})
                if (i+1) % 16 == 0:
                    print(f"{split}: cached {i+1}/{len(dataset)} windows", flush=True)
        temporary_index = folder / "index.json.tmp"
        write_json(temporary_index, {"key": key, "identity": identity, "entries": entries})
        temporary_index.replace(folder / "index.json")
    report = {"ok": True, "key": key, "cache_path": folder.relative_to(root).as_posix(),
              "reused": reused, "shape": identity["shape"], "splits": {}, "device": config["device"],
              "weights_sha256": weights["sha256"], "frozen": not any(p.requires_grad for p in model.parameters()),
              "eval_mode": not any(m.training for m in model.modules()), "test_used": False}
    for split, dataset in datasets.items():
        cached = FeatureCache(folder, identity, split)
        if len(cached) != len(dataset):
            raise ValueError("Feature cache does not cover the dataset")
        for i in range(len(cached)):
            if cached[i]["window"] != dataset.windows[i]:
                raise ValueError("Cached window order differs from manifest")
        # Recompute one window per split, not just a second read of the same saved bytes.
        reference = model(dataset[0]["frames"], config["frame_batch_size"])
        repeated = cached[0]["features"]
        if not torch.equal(reference, repeated):
            raise ValueError("Repeated feature extraction differs")
        report["splits"][split] = {"windows": len(cached), "recomputed_first_identical": True}
    report["elapsed_seconds"] = time.perf_counter() - started
    report["bytes"] = sum(p.stat().st_size for p in folder.iterdir())
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    return report
