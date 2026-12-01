"""Shared cached-feature pilots with validation-selected pooling/Transformer heads."""

import json
import time
import tomllib
import uuid
import importlib.metadata
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..data.protocol import sha256, write_json
from ..features.cache import FeatureCache, fingerprint
from ..models.pooling import PoolingHead, temporal_mean
from ..models.temporal_transformer import TemporalTransformer
from ..evaluation.windows import window_metrics
from .config import local_path
from .state import seed_everything, save_checkpoint, load_checkpoint
from .tracking import LocalRun
from .smoke import source_snapshot


def load_pooled(cache):
    vectors, targets = [], []
    for i in range(len(cache)):
        item = cache[i]
        vectors.append(temporal_mean(item["features"].unsqueeze(0), item["padded"].unsqueeze(0))[0])
        targets.append(item["target"])
    return torch.stack(vectors), torch.stack(targets)


def evaluate(model, x, y, padded=None):
    model.eval()
    with torch.no_grad():
        logits = model(x, padded) if padded is not None else model(x)
        return float(nn.functional.binary_cross_entropy_with_logits(logits, y)), logits.sigmoid().cpu()


def train_pilot(root: Path, filename: Path, output: Path):
    config = tomllib.loads(filename.read_text(encoding="utf-8"))
    temporal = config.get("architecture", "pooling") == "temporal_transformer"
    if config.get("architecture", "pooling") not in ("pooling", "temporal_transformer"):
        raise ValueError("Unsupported head architecture")
    if config["purpose"] != "technical_pilot_not_final_quality" or (not temporal and config["pooling"] != "mean") or config["optimizer"] != "Adam" or config["loss"] != "BCEWithLogitsLoss":
        raise ValueError("Unsupported pilot recipe")
    if not 1 <= config["epochs"] <= 100 or config["device"] not in ("cpu", "cuda"):
        raise ValueError("Invalid pilot budget/device")
    device = torch.device(config["device"])
    seed_everything(config["seed"])
    torch.set_num_threads(config["cpu_threads"])
    folder = local_path(root, config["cache_directory"])
    index = json.loads((folder / "index.json").read_text())
    if index["key"] != config["cache_key"] or fingerprint(index["identity"]) != config["cache_key"]:
        raise ValueError("Configured cache fingerprint mismatch")
    # Verify cache against the current extraction recipe and implementation.
    identity = index["identity"]
    for name, digest in identity["code_sha256"].items():
        if sha256(root / "src/video_event_highlights" / name) != digest:
            raise ValueError("Feature implementation changed; regenerate cache")
    if sha256(root / "configs/resnet18-input.toml") != identity["input_config_sha256"]:
        raise ValueError("Feature transforms changed")
    manifest = root / "experiments/manifests/soccernet-v1"
    for name, digest in identity["manifest_sha256"].items():
        if sha256(manifest / name) != digest:
            raise ValueError("Feature manifest changed")
    checks = json.loads((manifest / "checks.json").read_text())
    for name in ("configs/task.toml", "configs/protocol.toml"):
        if sha256(root / name) != checks["input_sha256"][name]:
            raise ValueError("Task/protocol changed since cache creation")
    train_cache, valid_cache = [FeatureCache(folder, identity, split) for split in ("train", "valid")]
    if len(train_cache) != 64 or len(valid_cache) != 32:
        raise ValueError("This acceptance run requires the agreed 64/32 pilot")
    classes = tomllib.loads((root / "configs/task.toml").read_text())["task"]["classes"]
    def load(cache):
        if not temporal:
            xx, yy = load_pooled(cache)
            return xx, yy, torch.zeros(len(xx), 1, dtype=torch.bool)
        items = [cache[i] for i in range(len(cache))]
        return tuple(torch.stack([item[name] for item in items]) for name in ("features", "target", "padded"))
    x, y, mask = load(train_cache)
    vx, vy, vmask = load(valid_cache)
    kind = "transformer" if temporal else "pooling"
    def make_model():
        return (TemporalTransformer(**config["model"]) if temporal else PoolingHead(config["input_dim"], config["num_outputs"])).to(device)
    def predict(model, features, padded):
        return model(features, padded) if temporal else model(features)
    def assess(model, features, targets, padded):
        return evaluate(model, features, targets, padded if temporal else None)
    comparison = None
    if temporal:
        comparison = json.loads(local_path(root, config["pooling_reference"]).read_text())
        if comparison["cache_key"] != config["cache_key"] or comparison["seed"] != config["seed"]:
            raise ValueError("Pooling comparison must use the same cache and seed")
        reference_work = local_path(root, comparison["work_directory"])
        reference = json.loads((reference_work / "resolved.json").read_text())
        reference_windows = json.loads((reference_work / "windows.json").read_text())
        if reference["provenance"]["cache_index_sha256"] != sha256(folder / "index.json"):
            raise ValueError("Pooling comparison must use the exact same cache index")
        for split, cache in (("train", train_cache), ("valid", valid_cache)):
            if reference_windows[split] != [e["window"] for e in cache.entries]:
                raise ValueError("Pooling comparison windows differ")
        if config["threshold"] != reference["config"]["threshold"]:
            raise ValueError("Pooling comparison threshold differs")
        if (config["model"]["input_dim"] != identity["shape"][1]
                or config["model"]["max_frames"] != identity["shape"][0]
                or config["model"]["outputs"] != len(classes)):
            raise ValueError("Transformer configuration differs from cached inputs/task")
    work = root / f"runs/{kind}" / uuid.uuid4().hex
    work.mkdir(parents=True)
    execution = {"config_sha256": sha256(filename), "cache_index_sha256": sha256(folder / "index.json"),
                 "packages": {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "numpy", "scikit-learn", "mlflow")},
                 "source": source_snapshot(root, work / "source")}
    execution_hash = fingerprint(execution)
    write_json(work / "resolved.json", {"config": config, "provenance": execution, "execution_sha256": execution_hash})
    write_json(work / "windows.json", {"train": [e["window"] for e in train_cache.entries],
                                      "valid": [e["window"] for e in valid_cache.entries]})
    x, y, vx, vy, mask, vmask = [t.to(device) for t in (x, y, vx, vy, mask, vmask)]
    if device.type == "cuda":
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with LocalRun(root / "runs/mlflow", f"{kind}-pilot", f"resnet18-{kind}-64-32") as run:
        run.client.set_tag(run.run_id, "scope", "technical_pilot_not_final_quality")
        for key in ("seed", "epochs", "batch_size", "learning_rate", "cache_key", "device"):
            run.param(key, config[key])
        # Independent tiny-train overfit check; its weights are never used by the pilot.
        overfit = make_model()
        overfit_optimizer = torch.optim.Adam(overfit.parameters(), lr=config["overfit_learning_rate"])
        n = config["overfit_samples"]
        overfit_initial, _ = assess(overfit, x[:n], y[:n], mask[:n])
        for step in range(config["overfit_steps"]):
            overfit.train(); overfit_optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(predict(overfit, x[:n], mask[:n]), y[:n])
            loss.backward(); overfit_optimizer.step()
            if float(loss.detach()) < config["overfit_target_loss"]:
                break
        overfit_final, _ = assess(overfit, x[:n], y[:n], mask[:n])
        if overfit_final >= config["overfit_target_loss"]:
            raise RuntimeError("Tiny-train overfit diagnostic failed")
        seed_everything(config["seed"])
        model = make_model()
        optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
        loader = DataLoader(TensorDataset(x.cpu(), y.cpu(), mask.cpu()), batch_size=config["batch_size"], shuffle=True,
                            generator=torch.Generator().manual_seed(config["seed"]), num_workers=0)
        initial_train, _ = assess(model, x, y, mask)
        best_loss, initial_scores = assess(model, vx, vy, vmask)
        best_scores = initial_scores.clone()
        best_epoch, stale, history = 0, 0, []
        checkpoint = work / "best.pt"
        save_checkpoint(checkpoint, model, optimizer, 0, execution_hash)
        for epoch in range(1, config["epochs"]+1):
            model.train()
            for bx, by, bm in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.binary_cross_entropy_with_logits(predict(model, bx.to(device), bm.to(device)), by.to(device))
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                loss.backward(); optimizer.step()
            train_loss, _ = assess(model, x, y, mask)
            valid_loss, valid_scores = assess(model, vx, vy, vmask)
            if not torch.isfinite(torch.tensor([train_loss, valid_loss])).all():
                raise RuntimeError("Nonfinite evaluation loss")
            history.append({"epoch": epoch, "train_bce": train_loss, "valid_bce": valid_loss})
            run.metric("train_bce", train_loss, epoch); run.metric("valid_bce", valid_loss, epoch)
            if valid_loss < best_loss:
                best_scores = valid_scores.clone()
                best_loss, best_epoch, stale = valid_loss, epoch, 0
                save_checkpoint(checkpoint, model, optimizer, epoch, execution_hash)
            else:
                stale += 1
            if epoch % 10 == 0:
                print(f"epoch {epoch}: train={train_loss:.4f} valid={valid_loss:.4f}", flush=True)
            if stale >= config["patience"]:
                break
        restored = make_model()
        restored_optimizer = torch.optim.Adam(restored.parameters(), lr=config["learning_rate"])
        restored_epoch = load_checkpoint(checkpoint, restored, restored_optimizer, execution_hash)
        checkpoint_loss, scores = assess(restored, vx, vy, vmask)
        if not torch.equal(scores, best_scores) or restored_epoch != best_epoch or abs(checkpoint_loss-best_loss) > 1e-7:
            raise RuntimeError("Best checkpoint reload differs")
        frequency = y.mean(0).cpu().expand(len(vy), -1)
        metrics = window_metrics(vy.cpu(), scores, classes, config["threshold"])
        baseline = window_metrics(vy.cpu(), frequency, classes, config["threshold"])
        if device.type == "cuda": torch.cuda.synchronize()
        report = {"ok": True, "run_id": run.run_id, "work_directory": work.relative_to(root).as_posix(),
                  "architecture": kind, "model_config": config.get("model"),
                  "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                  "cache_index_sha256": sha256(folder / "index.json"),
                  "pooling_comparison": {"same_cache": True, "validation": comparison["validation"], "best_valid_bce": comparison["best_valid_bce"]} if comparison else None,
                  "purpose": config["purpose"], "cache_key": config["cache_key"], "train_windows": 64,
                  "valid_windows": 32, "test_used": False, "best_epoch": best_epoch,
                  "epochs_completed": len(history), "initial_train_bce": initial_train,
                  "last_train_bce": history[-1]["train_bce"], "best_valid_bce": best_loss,
                  "overfit": {"samples": n, "steps": step+1, "initial_bce": overfit_initial, "final_bce": overfit_final},
                  "validation": metrics, "frequency_baseline": baseline, "checkpoint_reload_ok": True,
                  "elapsed_seconds_including_tracking_and_overfit": time.perf_counter()-started,
                  "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if device.type=="cuda" else None,
                  "memory_scope": "cached_sequences_and_heads_not_ResNet_or_decoding",
                  "seed": config["seed"], "device": str(device)}
        write_json(work / "history.json", history)
        write_json(work / "predictions.json", {"classes": classes, "scores": scores.tolist(), "targets": vy.cpu().tolist()})
        write_json(work / "result.json", report)
        run.metric("valid_window_map", metrics["window_map"])
        run.metric("valid_macro_f1", metrics["macro_f1"])
        for name, values in metrics["per_class"].items():
            label = name.lower().replace(" ", "_")
            for metric in ("ap", "f1", "tp", "fp", "fn"):
                if values[metric] is not None:
                    run.metric(f"valid_{label}_{metric}", values[metric])
        run.artifacts(work)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    return report
