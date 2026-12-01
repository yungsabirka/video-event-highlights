"""Install the checksum-pinned portable Windows tools inside this project."""

import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    config = json.loads((ROOT / "configs/ffmpeg.windows.json").read_text())
    archive = ROOT / ".cache/downloads/ffmpeg-essentials.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        partial = archive.with_suffix(".zip.partial")
        print(f"Downloading {config['url']}", flush=True)
        with urllib.request.urlopen(config["url"], timeout=120) as source:
            with partial.open("wb") as target:
                shutil.copyfileobj(source, target)
        partial.replace(archive)
    with archive.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != config["sha256"]:
        raise RuntimeError(
            "FFmpeg archive checksum differs from the pinned build. "
            "Do not execute it; verify the source and update the pin explicitly."
        )
    destination = ROOT / ".tools/ffmpeg"
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        for filename in ("ffmpeg.exe", "ffprobe.exe", "LICENSE", "README.txt"):
            matches = [name for name in bundle.namelist() if Path(name).name == filename]
            if len(matches) != 1:
                raise RuntimeError(f"Expected exactly one {filename} in the archive")
            target = destination / (f"bin/{filename}" if filename.endswith(".exe") else filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(matches[0]) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
    print(f"Verified SHA256: {digest}")
    print(f"Installed portable tools to {destination}; global PATH unchanged.")


if __name__ == "__main__":
    main()
