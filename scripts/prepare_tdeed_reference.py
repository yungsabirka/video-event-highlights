"""H10: pinned downloads and strict CPU checkpoint loading; no video/GPU work."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tdeed-reference.json"
WORK = ROOT / "runs/sai-tdeed-reference"
CACHE = ROOT / ".cache/tdeed-reference"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    try:
        for attempt in range(8):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.1 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def session_lock():
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "preparation.lock").open("a+b") as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def verify_file(path, metadata):
    if Path(path).stat().st_size != metadata["bytes"]:
        raise ValueError(f"Unexpected byte count: {path}")
    if metadata.get("sha256") and digest(path) != metadata["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")


class DownloadForm(HTMLParser):
    """Read only Google's explicit download confirmation form."""
    def __init__(self):
        super().__init__()
        self.action = None
        self.fields = {}
        self.active = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "form" and attrs.get("id") == "download-form":
            self.action = attrs.get("action")
            self.active = True
        if tag == "input" and self.active and attrs.get("name"):
            self.fields[attrs["name"]] = attrs.get("value", "")

    def handle_endtag(self, tag):
        if tag == "form":
            self.active = False

    def url(self, file_id):
        parsed = urlparse(self.action or "")
        if parsed.scheme != "https" or parsed.hostname != "drive.usercontent.google.com":
            raise ValueError("No supported Google Drive download form; use --checkpoint PATH")
        if self.fields.get("id") != file_id:
            raise ValueError("Google Drive confirmation refers to a different file")
        return self.action + "?" + urlencode(self.fields)


def download(url, path, metadata, *, drive_id=None):
    path = Path(path)
    if path.exists():
        verify_file(path, metadata)
        print(f"Verified existing {path.name}", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    try:
        for confirmation in range(2):
            request = Request(url, headers={"User-Agent": "video-event-highlights-H10/1.0"})
            with urlopen(request, timeout=60) as response:
                if "text/html" in response.headers.get("Content-Type", ""):
                    html = response.read(1024 * 1024).decode("utf-8", errors="replace")
                    if not drive_id or confirmation:
                        raise ValueError("Received HTML instead of the artifact; use --checkpoint PATH")
                    parser = DownloadForm()
                    parser.feed(html)
                    url = parser.url(drive_id)
                    continue
                received = 0
                next_progress = 16 * 1024 * 1024
                with temporary.open("wb") as stream:
                    while chunk := response.read(1024 * 1024):
                        received += len(chunk)
                        if received > metadata["bytes"]:
                            raise ValueError("Download exceeded the catalogued artifact size")
                        stream.write(chunk)
                        if received >= next_progress:
                            print(f"{path.name}: {received / 2**20:.0f}/{metadata['bytes'] / 2**20:.1f} MiB", flush=True)
                            next_progress += 16 * 1024 * 1024
                verify_file(temporary, metadata)
                temporary.replace(path)
                return
        raise ValueError("Download confirmation did not return an artifact")
    finally:
        temporary.unlink(missing_ok=True)


def extract_timm(wheel, destination):
    """Extract the pinned pure-Python package only, rejecting archive traversal."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(wheel) as archive:
        for member in archive.infolist():
            name = member.filename
            if "\\" in name or name.startswith("/") or ".." in Path(name).parts:
                raise ValueError("Unsafe wheel member")
            if not name.startswith("timm/") or member.is_dir():
                continue
            target = destination / name
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError("Wheel member escaped destination")
            target.parent.mkdir(parents=True, exist_ok=True)
            data = archive.read(member)
            if target.exists() and target.read_bytes() != data:
                raise ValueError(f"Existing isolated dependency changed: {target}")
            target.write_bytes(data)


def checkpoint_state(value, torch_module):
    # Official train_tdeed.py saves model.state_dict() directly. No key rewriting.
    if not isinstance(value, dict) or not value:
        raise ValueError("Expected the official non-empty raw state_dict")
    if not all(isinstance(k, str) and torch_module.is_tensor(v) for k, v in value.items()):
        raise ValueError("Checkpoint is not a raw tensor state_dict; no unsafe fallback is allowed")
    return value


def cpu_check(config, variant, source, dependencies, checkpoint):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if "timm" in sys.modules or "model" in sys.modules:
        raise RuntimeError("Run this preparer in a fresh Python process")
    sys.path[:0] = [str(dependencies), str(source)]
    import torch
    import torchvision
    import timm
    from unittest.mock import patch
    from model.model import TDEEDModel

    if timm.__version__ != "1.0.3" or not Path(timm.__file__).resolve().is_relative_to(dependencies.resolve()):
        raise RuntimeError("Wrong timm dependency was imported")
    import model.model as vendor
    if Path(vendor.__file__).resolve() != (source / "model/model.py").resolve():
        raise RuntimeError("Wrong T-DEED module was imported")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    settings = json.loads((source / variant["config"]).read_text(encoding="utf-8"))
    settings["crop_dim"] = None
    settings["batch_size"] = 1
    original_create = timm.create_model

    def create_without_imagenet(name, *args, **kwargs):
        if name != variant["timm_arch"] or kwargs.get("pretrained") is not True:
            raise ValueError("Unexpected model construction request")
        kwargs["pretrained"] = False
        return original_create(name, *args, **kwargs)

    def no_download(*args, **kwargs):
        raise RuntimeError("An unexpected ImageNet weight download was requested")

    started = time.monotonic()
    with patch.object(timm, "create_model", create_without_imagenet), patch.object(torch.hub, "load_state_dict_from_url", no_download):
        model = TDEEDModel.Impl(SimpleNamespace(**settings)).cpu().eval()
    state = checkpoint_state(torch.load(checkpoint, map_location="cpu", weights_only=True), torch)
    result = model.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError("Checkpoint did not match the model exactly")
    labels = (source / "data/soccernet/class.txt").read_text(encoding="utf-8").splitlines()
    if len(labels) != 17 or labels[2] != "Goal":
        raise ValueError("Unexpected SN-AS class order")
    if torch.cuda.is_initialized() or any(p.device.type != "cpu" for p in model.parameters()):
        raise RuntimeError("CPU-only preparation invariant failed")
    return {
        "strict_load": True, "state_keys": len(state), "missing_keys": [], "unexpected_keys": [],
        "parameters": sum(p.numel() for p in model.parameters()),
        "state_shapes": {k: list(v.shape) for k, v in state.items() if k.startswith(("_pred_fine.", "_pred_displ.", "temp_enc"))},
        "goal_index": 3, "class_names": ["Background", *labels],
        "torch": torch.__version__, "torchvision": torchvision.__version__, "timm": timm.__version__,
        "python": sys.version, "cpu_threads": 1, "cuda_initialized": False,
        "forward_executed": False, "training_executed": False,
        "cpu_load_seconds": time.monotonic() - started,
        "adaptations": ["Disable redundant ImageNet download before strict full-state load", "crop_dim -1 to None", "Use Impl directly on CPU; do not run stock train/inference entrypoints"],
    }


def prepare(args):
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    variant = config["variants"][args.model]
    revision = config["source"]["commit"]
    source = CACHE / revision / "source"
    dependencies = CACHE / revision / "deps"
    receipt = WORK / f"{args.model}-checkpoint.json"
    report_path = WORK / f"{args.model}-cpu-check.json"
    protocol_path = WORK / f"{args.model}-preparation.json"
    protocol = {
        "phase": "H10_download_and_cpu_load_only", "model": args.model,
        "config_sha256": digest(CONFIG), "script_sha256": digest(Path(__file__)),
        "commit": revision, "checkpoint_file_id": variant["file_id"],
        "checkpoint_catalogue_bytes": variant["bytes"], "official_checkpoint_sha256_available": False,
        "gpu_work_authorized_by_this_command": False, "test_used": False,
        "confirmation_panel_used": False,
    }
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Preparation protocol changed; preserve and review previous artifacts first")
    atomic_json(protocol_path, protocol)
    if not args.download:
        print(f"Preparation recorded: {protocol_path}\nNo downloads or model imports. Add --download for CPU validation.")
        return
    if shutil.disk_usage(ROOT).free < 1024**3:
        raise RuntimeError("At least 1 GiB free disk space is required for preparation")
    for name, item in config["runtime_files"].items():
        download(item["url"], source / name, item)
    wheel = config["timm_wheel"]
    wheel_path = CACHE / wheel["filename"]
    download(wheel["url"], wheel_path, wheel)
    extract_timm(wheel_path, dependencies)
    checkpoint = Path(args.checkpoint).resolve() if args.checkpoint else CACHE / args.model / "checkpoint_best.pt"
    metadata = {"bytes": variant["bytes"]}
    if receipt.exists():
        old = json.loads(receipt.read_text(encoding="utf-8"))
        if old["file_id"] != variant["file_id"]:
            raise ValueError("Checkpoint identity changed")
        metadata["sha256"] = old["sha256"]
    if args.checkpoint:
        verify_file(checkpoint, metadata)
    else:
        url = "https://drive.usercontent.google.com/download?" + urlencode({"id": variant["file_id"], "export": "download", "confirm": "t"})
        download(url, checkpoint, metadata, drive_id=variant["file_id"])
    if not zipfile.is_zipfile(checkpoint):
        raise ValueError("Checkpoint is not a PyTorch ZIP archive")
    atomic_json(receipt, {
        "file_id": variant["file_id"], "url": variant["url"], "bytes": checkpoint.stat().st_size,
        "sha256": digest(checkpoint), "sha256_origin": "Locally measured; authors did not publish a checksum in the inspected catalogue",
    })
    print("Strict CPU checkpoint load; no inference or training...", flush=True)
    report = cpu_check(config, variant, source, dependencies, checkpoint)
    report.update({"protocol": protocol, "checkpoint_sha256": digest(checkpoint), "checkpoint": str(checkpoint), "checkpoint_receipt_sha256": digest(receipt)})
    atomic_json(report_path, report)
    print(f"H10 CPU preparation complete: {report_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("big", "small"), default="big")
    parser.add_argument("--download", action="store_true", help="Download pinned artifacts and strictly load the checkpoint on CPU")
    parser.add_argument("--checkpoint", help="Existing official checkpoint path, if browser download was needed")
    args = parser.parse_args()
    if args.checkpoint and not args.download:
        parser.error("--checkpoint requires --download")
    with session_lock():
        prepare(args)


if __name__ == "__main__":
    main()
