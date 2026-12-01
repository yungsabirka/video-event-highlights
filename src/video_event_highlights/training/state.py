"""Seed control and weights-only checkpoints for model, optimizer and RNG state."""

import os
import random
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = True) -> None:
    if type(seed) is not int or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    # Set before CUDA work. CPU smoke does not establish cross-device determinism.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic


def rng_state() -> dict:
    name, state, position, gaussian, cached = np.random.get_state()
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
            "numpy": {"name": name, "state": torch.from_numpy(state.astype(np.int64)),
                      "position": position, "gaussian": gaussian, "cached": cached}}


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"].cpu())
    value = state["numpy"]
    np.random.set_state((value["name"], value["state"].cpu().numpy().astype(np.uint32),
                         value["position"], value["gaussian"], value["cached"]))
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path: Path, model, optimizer, step: int, config_hash: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({"schema_version": 1, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "rng": rng_state(),
                "step": step, "config_sha256": config_hash}, temporary)
    temporary.replace(path)


def load_checkpoint(path: Path, model, optimizer, expected_config_hash: str) -> int:
    # Only tensors and primitive state are permitted; no arbitrary pickle classes.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["schema_version"] != 1 or checkpoint["config_sha256"] != expected_config_hash:
        raise ValueError("Checkpoint schema or configuration mismatch")
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    restore_rng(checkpoint["rng"])
    return checkpoint["step"]
