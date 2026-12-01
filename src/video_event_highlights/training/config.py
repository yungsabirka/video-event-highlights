"""Resolve a run and its data/model specifications before any run is started."""

import json
import hashlib
import tomllib
from pathlib import Path

from ..data.protocol import sha256


def local_path(root: Path, value: str) -> Path:
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Run paths must stay inside the project")
    return path


def load_run_config(root: Path, filename: Path) -> tuple[dict, dict]:
    root = root.resolve()
    config = tomllib.loads(filename.read_text(encoding="utf-8"))
    if config["schema_version"] != 1 or config["purpose"] != "infrastructure_smoke_not_model_comparison":
        raise ValueError("Only the infrastructure smoke workflow is implemented")
    if config["device"] != "cpu" or config["model"]["kind"] != "diagnostic_rgb_mean_linear":
        raise ValueError("Unsupported smoke device/model")
    if config["model"]["weights"] != "random_seeded" or config["model"]["input_features"] != 3:
        raise ValueError("Smoke model requires random weights and three RGB means")
    if config["training"]["optimizer"] != "SGD" or config["training"]["loss"] != "BCEWithLogitsLoss":
        raise ValueError("Unsupported smoke optimizer/loss")
    if not 1 <= config["training"]["steps"] <= 10:
        raise ValueError("Smoke steps must be between 1 and 10")
    if not 1 <= config["data"]["train_samples"] <= 4 or not 1 <= config["data"]["validation_samples"] <= 4:
        raise ValueError("Smoke sample count must be between 1 and 4 per split")
    if config["tracking"]["backend"] != "local_sqlite" or config["metrics"]["quality_claims"]:
        raise ValueError("Only local diagnostic tracking is implemented")
    hashes = {filename.relative_to(root).as_posix(): sha256(filename)}
    specifications = {}
    for name in ("task_config", "protocol_config", "input_config"):
        path = local_path(root, config["data"][name])
        specifications[name] = tomllib.loads(path.read_text(encoding="utf-8"))
        hashes[path.relative_to(root).as_posix()] = sha256(path)
    task, protocol = specifications["task_config"], specifications["protocol_config"]
    if config["seed"] != protocol["seed"] or config["model"]["num_outputs"] != task["task"]["num_outputs"]:
        raise ValueError("Seed/output count differs from data protocol")
    # The current adapter reads these two shared locations, so reject ambiguous overrides.
    if config["data"]["task_config"] != "configs/task.toml" or config["data"]["protocol_config"] != "configs/protocol.toml":
        raise ValueError("Task/protocol overrides are not implemented by the pilot adapter")
    manifest = local_path(root, config["data"]["manifest_dir"])
    for name in ("checks.json", "videos.json", "pilot.train.json", "pilot.valid.json"):
        path = manifest / name
        hashes[path.relative_to(root).as_posix()] = sha256(path)
    for key in ("directory", "work_directory"):
        path = local_path(root, config["tracking"][key])
        if not path.is_relative_to(root / "runs"):
            raise ValueError("Tracking and work directories must be inside ignored runs/")
    execution_hash = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode("utf-8")).hexdigest()
    return config, {"run": config, "specifications": specifications, "input_sha256": hashes,
                    "run_config_sha256": sha256(filename), "execution_sha256": execution_hash}
