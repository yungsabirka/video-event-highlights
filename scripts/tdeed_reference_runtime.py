"""Verified, isolated T-DEED runtime shared by manual H10 experiments."""
import importlib.metadata
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

import prepare_tdeed_reference as preparation

ROOT = preparation.ROOT


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verified_preparation():
    """Read-only provenance check; never imports the external model or touches CUDA."""
    config = read_json(preparation.CONFIG)
    work = preparation.WORK
    report_path = work / "big-cpu-check.json"
    report = read_json(report_path)
    protocol_path = work / "big-preparation.json"
    protocol = read_json(protocol_path)
    receipt_path = work / "big-checkpoint.json"
    receipt = read_json(receipt_path)
    if protocol != report["protocol"]:
        raise ValueError("CPU report and preparation protocol differ")
    if protocol["config_sha256"] != preparation.digest(preparation.CONFIG) or protocol["script_sha256"] != preparation.digest(ROOT / "scripts/prepare_tdeed_reference.py"):
        raise ValueError("Pinned CPU preparation code/config changed")
    if protocol["commit"] != config["source"]["commit"] or protocol["checkpoint_file_id"] != config["variants"]["big"]["file_id"]:
        raise ValueError("Wrong T-DEED revision or checkpoint variant")
    if not report["strict_load"] or report["missing_keys"] or report["unexpected_keys"]:
        raise ValueError("CPU strict weight loading did not succeed")
    if report["cuda_initialized"] or report["forward_executed"] or report["training_executed"]:
        raise ValueError("Unexpected work in the CPU preparation report")
    if report["parameters"] != 64268571 or report["state_keys"] != 675 or report["goal_index"] != 3:
        raise ValueError("Unexpected model structure or class mapping")
    if len(report["class_names"]) != 18 or report["class_names"][3] != "Goal":
        raise ValueError("Invalid source class names")
    if report["state_shapes"]["_pred_fine._fc_out.weight"] != [18, 768] or report["state_shapes"]["temp_enc"] != [100, 768]:
        raise ValueError("Invalid classifier or temporal encoding")
    if preparation.digest(receipt_path) != report["checkpoint_receipt_sha256"] or receipt["sha256"] != report["checkpoint_sha256"]:
        raise ValueError("Checkpoint receipt changed")
    if receipt["file_id"] != config["variants"]["big"]["file_id"]:
        raise ValueError("Wrong checkpoint catalogue identity")
    checkpoint = Path(report["checkpoint"])
    preparation.verify_file(checkpoint, {"bytes": config["variants"]["big"]["bytes"], "sha256": receipt["sha256"]})
    revision = config["source"]["commit"]
    source = preparation.CACHE / revision / "source"
    dependencies = preparation.CACHE / revision / "deps"
    for name, metadata in config["runtime_files"].items():
        preparation.verify_file(source / name, metadata)
    wheel = preparation.CACHE / config["timm_wheel"]["filename"]
    preparation.verify_file(wheel, config["timm_wheel"])
    count = 0
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            if name.startswith("timm/") and not name.endswith("/"):
                if (dependencies / name).read_bytes() != archive.read(name):
                    raise ValueError(f"Isolated timm file changed: {name}")
                count += 1
    labels = (source / "data/soccernet/class.txt").read_text(encoding="utf-8").splitlines()
    if ["Background", *labels] != report["class_names"]:
        raise ValueError("Class metadata changed")
    for package in ("torch", "torchvision"):
        if importlib.metadata.version(package) != report[package]:
            raise ValueError(f"CPU preparation environment changed: {package}")
    evidence = {
        "cpu_report_sha256": preparation.digest(report_path),
        "cpu_protocol_sha256": preparation.digest(protocol_path),
        "checkpoint_sha256": receipt["sha256"], "checkpoint_bytes": receipt["bytes"],
        "config_sha256": preparation.digest(preparation.CONFIG),
        "runtime_source_files_verified": len(config["runtime_files"]),
        "isolated_timm_files_verified": count,
        "strict_load_report_verified": True, "cuda_started_by_verifier": False,
    }
    return config, report, checkpoint, source, dependencies, evidence


def build_cpu_model(verified):
    """Load the exact full checkpoint; leave all parameters frozen on CPU."""
    config, report, checkpoint, source, dependencies, _ = verified
    if "timm" in sys.modules or "model" in sys.modules:
        raise RuntimeError("Use a fresh Python process for the isolated T-DEED runtime")
    sys.path[:0] = [str(dependencies), str(source)]
    import torch
    import timm
    from model.model import TDEEDModel
    import model.model as module

    if timm.__version__ != "1.0.3" or not Path(timm.__file__).resolve().is_relative_to(dependencies.resolve()):
        raise ValueError("Wrong isolated timm import")
    if Path(module.__file__).resolve() != (source / "model/model.py").resolve():
        raise ValueError("Wrong T-DEED module import")
    settings = read_json(source / config["variants"]["big"]["config"])
    settings.update(crop_dim=None, batch_size=1)
    original = timm.create_model

    def create(name, *args, **kwargs):
        if name != "regnety_008" or kwargs.get("pretrained") is not True:
            raise ValueError("Unexpected external backbone construction")
        kwargs["pretrained"] = False
        return original(name, *args, **kwargs)

    def no_network(*args, **kwargs):
        raise RuntimeError("Unexpected ImageNet weight download")

    with patch.object(timm, "create_model", create), patch.object(torch.hub, "load_state_dict_from_url", no_network):
        model = TDEEDModel.Impl(SimpleNamespace(**settings)).cpu().eval().requires_grad_(False)
    state = preparation.checkpoint_state(torch.load(checkpoint, map_location="cpu", weights_only=True), torch)
    if len(state) != report["state_keys"]:
        raise ValueError("Checkpoint state count changed")
    model.load_state_dict(state, strict=True)
    return model
