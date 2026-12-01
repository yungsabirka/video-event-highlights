"""Lazy SoccerNet pilot adapter with independent annotations and fixed model inputs."""

import json
import tomllib
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from .protocol import normalise_events, sha256, validate_pilot, validate_splits
from ..video.decoder import decode_clip


@dataclass(frozen=True)
class VideoRecord:
    video_id: str
    source_group: str
    path: str
    split: str
    fps: float
    duration_ms: int


def transform_frames(frames, config: dict) -> torch.Tensor:
    """RGB uint8 THWC -> normalised float32 TCHW, same in train and valid."""
    if config["layout"] != "TCHW" or config["colour"] != "RGB" or config["interpolation"] != "bilinear":
        raise ValueError("Unsupported input layout/colour/interpolation")
    x = torch.from_numpy(frames).permute(0, 3, 1, 2)
    x = TF.resize(x, [config["resize_short_side"]], interpolation=InterpolationMode.BILINEAR,
                  antialias=config["antialias"])
    x = TF.center_crop(x, [config["crop_size"], config["crop_size"]])
    x = TF.convert_image_dtype(x, torch.float32)
    return TF.normalize(x, config["mean"], config["std"]).contiguous()


class SoccerNetClips(Dataset):
    """One window per access; files are opened/closed inside __getitem__, never shared.

    Train and valid use identical deterministic preprocessing for frozen caches.
    Training order can be shuffled by DataLoader with its own seeded generator.
    Decode errors are logged and raised; no implicit sample replacement or skipping.
    """

    def __init__(self, root: Path, split: str, manifest_dir: Path | None = None,
                 input_config: Path | None = None, error_log: Path | None = None):
        if split not in ("train", "valid"):
            raise ValueError("This pilot adapter accepts only train or valid, never test")
        self.root, self.split = root.resolve(), split
        self.manifest_dir = manifest_dir or self.root / "experiments/manifests/soccernet-v1"
        self.error_log = error_log or self.root / ".cache/data-pilot/decode-errors.jsonl"
        self.task = tomllib.loads((self.root / "configs/task.toml").read_text(encoding="utf-8"))
        protocol = tomllib.loads((self.root / "configs/protocol.toml").read_text(encoding="utf-8"))
        self.config_path = input_config or self.root / "configs/resnet18-input.toml"
        self.config = tomllib.loads(self.config_path.read_text(encoding="utf-8"))
        if self.config["frames"] != protocol["sampling"]["resnet_frames"]:
            raise ValueError("Frame count differs from protocol")
        if self.config["random_augmentation"] or self.config["short_video_policy"] != "repeat_last_frame":
            raise ValueError("Unsupported augmentation/short-video policy")
        checks = json.loads((self.manifest_dir / "checks.json").read_text(encoding="utf-8"))
        for name in ("videos.json", "pilot.train.json", "pilot.valid.json"):
            if sha256(self.manifest_dir / name) != checks["output_sha256"][name]:
                raise ValueError(f"Manifest checksum mismatch: {name}")
        for name in ("configs/task.toml", "configs/protocol.toml"):
            if sha256(self.root / name) != checks["input_sha256"][name]:
                raise ValueError(f"Configuration changed since manifest generation: {name}")
        self.dataset_root = (self.root / self.task["dataset"]["root"]).resolve()
        self.classes = self.task["task"]["classes"]
        index = json.loads((self.manifest_dir / "videos.json").read_text(encoding="utf-8"))
        # Reject leakage even if checks.json was regenerated for modified manifests.
        official = {}
        for part in ("train", "valid", "test"):
            official[part] = {row["match_id"] for row in index if row["split"] == part}
        validate_splits(index, official)
        self.annotations, self.videos = {}, {}
        lookup = {row["video_path"]: row for row in index}
        for part, setting in (("train", "train_manifest"), ("valid", "validation_manifest")):
            source = self.dataset_root / self.task["dataset"][setting]
            if sha256(source) != checks["input_sha256"][source.relative_to(self.root).as_posix()]:
                raise ValueError("Source annotations changed since manifest generation")
            data = json.loads(source.read_text(encoding="utf-8"))
            for item in data["data"]:
                path = item["inputs"][0]["path"]
                row = lookup[path]
                if row["split"] != part:
                    raise ValueError("Source and manifest splits disagree")
                media = (self.dataset_root / path).resolve()
                if not media.is_relative_to(self.dataset_root) or not media.is_file():
                    raise ValueError("Missing or unsafe media path")
                if media.stat().st_size != row["bytes"]:
                    raise ValueError("Video size changed since manifest generation")
                self.videos[path] = VideoRecord(path, row["match_id"], path, part,
                                                item["inputs"][0]["fps"], row["duration_ms"])
                annotations, _ = normalise_events(item["events"], row["duration_ms"])
                self.annotations[path] = [event for event in annotations if event["label"] in self.classes]
        pilot = []
        for part in ("train", "valid"):
            pilot.extend(json.loads((self.manifest_dir / f"pilot.{part}.json").read_text(encoding="utf-8")))
        validate_pilot(pilot, index, self.annotations, self.classes, self.task["window"]["duration_ms"])
        self.windows = [row for row in pilot if row["split"] == split]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        row = self.windows[index]
        source = self.videos[row["video_path"]]
        try:
            clip = decode_clip(self.dataset_root / source.path, row["start_ms"], row["end_ms"],
                               source.duration_ms, self.config["frames"],
                               self.config["decoder_max_timestamp_error_ms"], self.config["decoder_threads"])
            return {"frames": transform_frames(clip.frames, self.config),
                    "target": torch.tensor(row["target"], dtype=torch.float32),
                    "video_id": source.video_id, "source_group": source.source_group,
                    "split": source.split, "start_ms": row["start_ms"], "end_ms": row["end_ms"],
                    "requested_ms": torch.tensor(clip.requested_ms, dtype=torch.float64),
                    "actual_ms": torch.tensor(clip.actual_ms, dtype=torch.float64),
                    "padded": torch.tensor(clip.padded, dtype=torch.bool),
                    "decoded_frames": clip.decoded_frames}
        except Exception as error:
            self.error_log.parent.mkdir(parents=True, exist_ok=True)
            with self.error_log.open("a", encoding="utf-8") as log:
                log.write(json.dumps({"split": self.split, "index": index,
                                      "video_path": source.path, "start_ms": row["start_ms"],
                                      "end_ms": row["end_ms"], "error": str(error)}, ensure_ascii=False) + "\n")
            raise
