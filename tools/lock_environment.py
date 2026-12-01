"""Capture exact installed versions without including this editable package."""

import json
import importlib.metadata
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    frozen = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze", "--all", "--exclude-editable"],
        text=True,
    ).splitlines()
    packages = {line.split("==")[0].split(" @ ")[0].lower() for line in frozen if not line.startswith("#")}
    required = {"torch", "torchvision", "pytorchvideo", "av", "opencv-python-headless"}
    if not required.issubset(packages):
        raise RuntimeError(f"Install and verify the complete stack first: missing {required - packages}")
    direct = {}
    for filename in ("pytorch-install.json", "torchvision-install.json", "video-install.json"):
        path = ROOT / ".cache" / filename
        if not path.exists():
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        for item in report["install"]:
            name = item["metadata"]["name"].lower()
            if name not in ("torch", "torchvision"):
                continue
            info = item["download_info"]
            url = info["url"]
            if name == "torch" and url.startswith("file:"):
                downloaded = json.loads((ROOT / ".cache/downloads/torch-download.json").read_text())
                url, digest = downloaded["url"], downloaded["sha256"]
            else:
                digest = info["archive_info"]["hashes"]["sha256"]
            direct[name] = {"url": url, "sha256": digest}
    if set(direct) != {"torch", "torchvision"}:
        raise RuntimeError("Missing official wheel provenance in installation reports")
    lines = [line for line in frozen if not line.startswith("#")]
    lines = [
        f"{name}=={importlib.metadata.version(name)}" if name in direct else line
        for line in lines
        for name in [line.split("==")[0].split(" @ ")[0].lower()]
    ]
    output = ROOT / "requirements/windows-py312.lock.txt"
    output.write_text(
        "# Verified Windows x64 / CPython 3.12 environment; regenerate after smoke checks.\n"
        "# Official PyTorch wheel provenance: configs/pytorch-wheels.windows.json\n"
        "--extra-index-url https://download.pytorch.org/whl/cu126\n"
        + "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    (ROOT / "configs/pytorch-wheels.windows.json").write_text(
        json.dumps(direct, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved {len(lines)} pinned dependencies to {output}")


if __name__ == "__main__":
    main()
