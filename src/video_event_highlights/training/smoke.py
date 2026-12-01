"""A tiny RGB-mean diagnostic head validates run tracking, not research model quality."""

import hashlib
import importlib.metadata
import shutil
import uuid
from pathlib import Path

import torch
from torch import nn

from .config import load_run_config, local_path
from .state import load_checkpoint, save_checkpoint, seed_everything
from .tracking import LocalRun
from ..data.clips import SoccerNetClips
from ..data.protocol import sha256, write_json


def make_model(config):
    return nn.Sequential(nn.Dropout(config["dropout"]),
                         nn.Linear(config["input_features"], config["num_outputs"]))


def make_optimizer(model, config):
    return torch.optim.SGD(model.parameters(), lr=config["learning_rate"], momentum=config["momentum"])


def optimise(model, optimizer, features, target) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = nn.functional.binary_cross_entropy_with_logits(model(features), target)
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def source_snapshot(root: Path, destination: Path) -> dict:
    files = sorted((root / "src").rglob("*.py"))
    hashes = {}
    for path in files:
        name = path.relative_to(root)
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        hashes[name.as_posix()] = sha256(path)
    head = root / ".git/HEAD"
    git = {"head": head.read_text(encoding="utf-8").strip() if head.exists() else None, "commit": None}
    if git["head"] and git["head"].startswith("ref: "):
        ref = root / ".git" / git["head"][5:]
        if ref.is_file():
            git["commit"] = ref.read_text().strip()
    elif git["head"]:
        git["commit"] = git["head"]
    return {"source_sha256": hashes, "git": git,
            "note": "Exact source snapshot is authoritative, including uncommitted changes"}


def run_smoke(root: Path, config_path: Path, report_path: Path | None = None) -> dict:
    config, resolved = load_run_config(root, config_path)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(config["cpu_threads"])
    seed_everything(config["seed"], config["deterministic"])
    directory = local_path(root, config["tracking"]["directory"])
    work = local_path(root, config["tracking"]["work_directory"]) / uuid.uuid4().hex
    work.mkdir(parents=True)
    try:
        with LocalRun(directory, config["tracking"]["experiment"], config["name"]) as run:
            config_hash = resolved["execution_sha256"]
            for key, value in {"seed": config["seed"], "model": config["model"]["kind"],
                               "weights": config["model"]["weights"], "device": config["device"],
                               "steps": config["training"]["steps"], "learning_rate": config["training"]["learning_rate"],
                               "run_config_sha256": resolved["run_config_sha256"],
                               "execution_sha256": config_hash}.items():
                run.param(key, value)
            write_json(work / "resolved.json", resolved)
            provenance = source_snapshot(root, work / "source")
            provenance["packages"] = sorted([{"name": d.metadata["Name"], "version": d.version}
                                              for d in importlib.metadata.distributions()], key=lambda d: d["name"].lower())
            write_json(work / "provenance.json", provenance)
            # Record input TOMLs and selected manifests themselves, not only their hashes.
            for name in resolved["input_sha256"]:
                destination = work / "inputs" / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(root / name, destination)
            batches, identities = {}, {}
            for split, key in (("train", "train_samples"), ("valid", "validation_samples")):
                dataset = SoccerNetClips(root, split,
                                         manifest_dir=local_path(root, config["data"]["manifest_dir"]),
                                         input_config=local_path(root, config["data"]["input_config"]))
                items = [dataset[i] for i in range(config["data"][key])]
                features = torch.stack([item["frames"].mean(dim=(0, 2, 3)) for item in items])
                targets = torch.stack([item["target"] for item in items])
                batches[split] = features, targets
                identities[split] = [{"video_id": item["video_id"], "start_ms": item["start_ms"],
                                      "end_ms": item["end_ms"], "target": item["target"].tolist()}
                                     for item in items]
            write_json(work / "selected_windows.json", identities)
            features, targets = batches["train"]
            data_digest = hashlib.sha256(b"".join(t.numpy().tobytes() for pair in batches.values() for t in pair)).hexdigest()
            model = make_model(config["model"])
            optimizer = make_optimizer(model, config["training"])
            losses = []
            for step in range(config["training"]["steps"]):
                loss = optimise(model, optimizer, features, targets)
                losses.append(loss)
                run.metric("diagnostic_bce", loss, step)
            model.eval()
            with torch.no_grad():
                validation_loss = float(nn.functional.binary_cross_entropy_with_logits(model(batches["valid"][0]), batches["valid"][1]))
                reference_output = model(features).clone()
            run.metric("diagnostic_validation_bce", validation_loss)
            checkpoint = work / "checkpoint.pt"
            save_checkpoint(checkpoint, model, optimizer, len(losses), config_hash)
            expected_next_loss = optimise(model, optimizer, features, targets)
            expected_state = {name: value.clone() for name, value in model.state_dict().items()}
            restored = make_model(config["model"])
            restored_optimizer = make_optimizer(restored, config["training"])
            restored_step = load_checkpoint(checkpoint, restored, restored_optimizer, config_hash)
            restored.eval()
            with torch.no_grad():
                inference_equal = torch.equal(restored(features), reference_output)
            resumed_loss = optimise(restored, restored_optimizer, features, targets)
            resumed_equal = resumed_loss == expected_next_loss and all(torch.equal(value, restored.state_dict()[name]) for name, value in expected_state.items())
            if not inference_equal or not resumed_equal or restored_step != len(losses):
                raise RuntimeError("Checkpoint inference or optimizer/RNG resume mismatch")
            report = {"ok": True, "purpose": config["purpose"], "run_id": run.run_id,
                      "run_config_sha256": resolved["run_config_sha256"], "execution_sha256": config_hash,
                      "input_tensor_sha256": data_digest,
                      "losses": losses, "diagnostic_validation_bce": validation_loss,
                      "checkpoint_inference_equal": inference_equal,
                      "checkpoint_optimizer_rng_resume_equal": resumed_equal,
                      "checkpoint_step": restored_step, "test_used": False,
                      "research_models_trained": False, "tracking_backend": "local_sqlite"}
            write_json(work / "result.json", report)
            run.metric("checkpoint_roundtrip_ok", 1)
            run.artifacts(work)
        # Verify metrics and checkpoint were persisted, using the local store API.
        persisted = run.client.get_run(run.run_id)
        if persisted.info.status != "FINISHED" or "diagnostic_bce" not in persisted.data.metrics:
            raise RuntimeError("MLflow run was not persisted correctly")
        files = run.client.list_artifacts(run.run_id)
        if "checkpoint.pt" not in {entry.path for entry in files}:
            raise RuntimeError("Checkpoint artifact is missing")
        retrieved = work / "retrieved"
        retrieved.mkdir()
        downloaded = Path(run.client.download_artifacts(run.run_id, "checkpoint.pt", str(retrieved)))
        if sha256(downloaded) != sha256(checkpoint):
            raise RuntimeError("Persisted checkpoint differs from the saved file")
        load_checkpoint(downloaded, restored, restored_optimizer, config_hash)
        restored.eval()
        with torch.no_grad():
            if not torch.equal(restored(features), reference_output):
                raise RuntimeError("Persisted checkpoint inference mismatch")
        report["mlflow_artifact_reload_equal"] = True
        write_json(work / "result.json", report)
        run.client.log_artifact(run.run_id, str(work / "result.json"))
        if report_path:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            write_json(report_path, report)
        return report
    finally:
        torch.set_num_threads(old_threads)
