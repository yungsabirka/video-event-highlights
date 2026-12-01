"""Fetch the pinned official ResNet-18 weights and verify the complete SHA-256."""

import json
import urllib.request
from pathlib import Path

from video_event_highlights.data.protocol import sha256
from video_event_highlights.training.config import local_path


def main():
    root = Path(__file__).resolve().parents[1]
    info = json.loads((root / "configs/resnet18-weights.json").read_text())
    path = local_path(root, info["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(".download")
        urllib.request.urlretrieve(info["url"], temporary)
        if sha256(temporary) != info["sha256"]:
            raise ValueError("Downloaded weight checksum mismatch")
        temporary.replace(path)
    if sha256(path) != info["sha256"]:
        raise ValueError("Cached weight checksum mismatch")
    print(f"Verified {info['recipe']}: {info['sha256']}")


if __name__ == "__main__":
    main()
