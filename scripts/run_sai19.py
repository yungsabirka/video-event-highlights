"""Resumable SAI-19 train/validation runner. Invoke explicitly on the local PC."""

import argparse
from contextlib import contextmanager
import hashlib
import importlib.metadata
import io
import json
import math
import msvcrt
import os
from pathlib import Path
import shutil
import signal
import time
import tomllib

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "runs/sai19"
PAUSE = WORK / "pause.request"
FAMILIES = {"resnet18": (16, 512), "x3d_s": (4, 2048), "slowfast_r50": (4, 2304)}


class StopRun(Exception):
    pass


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_bytes(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    for attempt in range(9):
        try:
            temporary.replace(path)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (32, 33) or attempt == 8:
                raise
            time.sleep(min(0.1 * 2**attempt, 1.0))


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode())


class Budget:
    """Reserve time durably before work. An interrupted reservation stays charged."""

    def __init__(self, config, session_minutes, *, work=WORK, budget_file=ROOT / "configs/budget.json"):
        self.work = work
        self.path = work / "budget-ledger.json"
        self.config_hash = digest(budget_file)
        self.cap = config["runtime_cap_seconds"]
        self.cache_cap = config["cache_cap_bytes"]
        self.prior = read_json(self.path)["charged_seconds"] if self.path.exists() else 0.0
        if self.path.exists() and read_json(self.path)["budget_sha256"] != self.config_hash:
            raise ValueError("Approved budget changed")
        self.started = time.monotonic()
        self.session_limit = session_minutes * 60 if session_minutes else math.inf
        self.reserved = 0.0
        self.cache_used = sum(p.stat().st_size for p in (work / "cache").rglob("*") if p.is_file())

    def write(self, seconds):
        atomic_json(self.path, {"budget_sha256": self.config_hash, "charged_seconds": seconds})

    def check(self, boundary=False):
        elapsed = time.monotonic() - self.started
        if self.prior + elapsed >= self.cap:
            raise StopRun(f"{self.cap / 3600:g}-hour budget reached")
        if self.cache_used > self.cache_cap:
            raise StopRun(f"Existing cache exceeds {self.cache_cap / 2**30:g} GiB")
        if boundary and ((self.work / PAUSE.name).exists() or elapsed >= self.session_limit):
            raise StopRun("Paused at a saved boundary")
        if elapsed >= self.reserved:
            self.reserved = min(elapsed + 60, self.cap - self.prior)
            self.write(self.prior + self.reserved)

    def close(self):
        if self.reserved:
            self.write(self.prior + time.monotonic() - self.started)

    def cache_write(self, path, value):
        data = tensor_bytes(value)
        temporary = path.with_suffix(path.suffix + ".tmp")
        used = self.cache_used - (temporary.stat().st_size if temporary.exists() else 0)
        if used + len(data) > self.cache_cap:
            raise StopRun(f"{self.cache_cap / 2**30:g} GiB cache budget reached")
        if shutil.disk_usage(self.work).free < len(data) + 128 * 2**20:
            raise StopRun("Insufficient free disk space")
        self.check()
        atomic_bytes(path, data)
        self.cache_used = used + len(data)


def tensor_bytes(value):
    buffer = io.BytesIO()
    torch.save(value, buffer)
    return buffer.getvalue()


def load_tensor(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def make_plan(budget, include_test):
    from video_event_highlights.data.protocol import labels_for_window, normalise_events, sample_pilot
    from video_event_highlights.inference.events import windows

    task = tomllib.loads((ROOT / "configs/task.toml").read_text(encoding="utf-8"))
    dataset = ROOT / task["dataset"]["root"]
    classes = task["task"]["classes"]
    length = task["window"]["duration_ms"]
    stride = task["window"]["inference_stride_ms"]
    manifest = ROOT / "experiments/manifests/soccernet-v1"
    checks = read_json(manifest / "checks.json")
    index_path = manifest / "videos.json"
    if digest(index_path) != checks["output_sha256"]["videos.json"]:
        raise ValueError("Video index differs from the verified manifest")
    index = read_json(index_path)
    splits = [("test", "test_manifest")] if include_test else [
        ("train", "train_manifest"), ("valid", "validation_manifest")]
    result = {}
    for split, manifest_key in splits:
        source = dataset / task["dataset"][manifest_key]
        if digest(source) != checks["input_sha256"][source.relative_to(ROOT).as_posix()]:
            raise ValueError(f"Annotation manifest changed: {source}")
        rows = [row for row in index if row["split"] == split]
        if split != "train":
            matches = set(budget[f"{split}_matches"])
            rows = [row for row in rows if row["match_id"] in matches]
            if {row["match_id"] for row in rows} != matches or len(rows) != 2 * len(matches):
                raise ValueError(f"Approved match halves missing for {split}")
        wanted = {row["video_path"]: row for row in rows}
        events = {}
        for item in read_json(source)["data"]:
            path = item["inputs"][0]["path"]
            if path in wanted:
                events[path], _ = normalise_events(item["events"], wanted[path]["duration_ms"])
        if events.keys() != wanted.keys():
            raise ValueError(f"Missing annotations for {split}")
        if split == "train":
            selected = sample_pilot(rows, events, classes, budget["train_windows"], length, budget["seed"][0])
        else:
            selected = []
            for row in rows:
                for start, end in windows(0, row["duration_ms"], length, stride):
                    selected.append({**row, "start_ms": start, "end_ms": end,
                                     "target": labels_for_window(events[row["video_path"]], classes, start, end)})
        if len(selected) != budget[f"{split}_windows"]:
            raise ValueError(f"Window count differs from approved budget for {split}")
        selected.sort(key=lambda row: (row["video_path"], row["start_ms"], row["end_ms"]))
        chunks = []
        for row in selected:
            source_row = wanted[row["video_path"]]
            path = (dataset / row["video_path"]).resolve()
            stat = path.stat()
            if not path.is_relative_to(dataset.resolve()) or stat.st_size != source_row["bytes"]:
                raise ValueError(f"Missing or changed source video: {path}")
            row.update(duration_ms=source_row["duration_ms"], source_mtime_ns=stat.st_mtime_ns)
            if (not chunks or len(chunks[-1]) == 32 or
                    chunks[-1][-1]["video_path"] != row["video_path"] or
                    row["start_ms"] > chunks[-1][-1]["end_ms"]):
                chunks.append([])
            chunks[-1].append(row)
        result[split] = chunks
    return dataset, classes, result


def frozen_json(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Frozen run inputs changed: {path}")
    else:
        atomic_json(path, value)


def extract_chunk(family, model, dataset, chunk, check, inputs, video_config, profile):
    from video_event_highlights.features.native_batch import extract_native_batch
    from video_event_highlights.features.preprocessing_reuse import SpatialFrameReuse
    from video_event_highlights.features.video_models import subclip_bounds
    from video_event_highlights.inference.reuse import ResNetFrameReuse
    from video_event_highlights.video.sequential import SequentialWindows

    path = dataset / chunk[0]["video_path"]
    duration = chunk[0]["duration_ms"]
    if path.stat().st_mtime_ns != chunk[0]["source_mtime_ns"]:
        raise ValueError(f"Source modified during run: {path}")
    if family == "resnet18":
        reuse = ResNetFrameReuse(model, inputs, 8)
        intervals = [(row["start_ms"], row["end_ms"]) for row in chunk]
        features, masks = [], []
        with SequentialWindows(path, intervals, duration, inputs["frames"],
                               inputs["decoder_max_timestamp_error_ms"], inputs["decoder_threads"]) as decoder:
            for clip in decoder:
                check()
                features.append(reuse(clip))
                masks.append(torch.tensor(clip.padded, dtype=torch.bool))
        return torch.stack(features), torch.stack(masks)

    recipe = video_config[family]
    reuse = SpatialFrameReuse(video_config, family, profile["max_cache_bytes"])
    batch_size = profile[family]["native_batch_size"]
    jobs = sorted((start, end, i, j) for i, row in enumerate(chunk)
                  for j, (start, end) in enumerate(subclip_bounds(
                      row["start_ms"], row["end_ms"], recipe, video_config["subclips"])))
    intervals = [(a, b) for a, b, _, _ in jobs]
    features = torch.empty((len(chunk), *FAMILIES[family]), dtype=torch.float32)
    with SequentialWindows(path, intervals, duration, recipe["frames"]) as decoder:
        clips = iter(decoder)
        for offset in range(0, len(jobs), batch_size):
            check()
            batch = jobs[offset:offset + batch_size]
            embeddings = extract_native_batch(model, [reuse(next(clips)) for _ in batch])
            for (_, _, i, j), embedding in zip(batch, embeddings):
                features[i, j] = embedding
    return features, torch.zeros(features.shape[:2], dtype=torch.bool)


def cache_split(family, dataset, split, chunks, guard, identity, *, work=WORK):
    from video_event_highlights.features.resnet import FrozenResNet18
    from video_event_highlights.features.video_models import FrozenVideoExtractor

    inputs = tomllib.loads((ROOT / "configs/resnet18-input.toml").read_text(encoding="utf-8"))
    video_config = tomllib.loads((ROOT / "configs/video-extractors.toml").read_text(encoding="utf-8"))
    profile = tomllib.loads((ROOT / "configs/video-preprocessing.toml").read_text(encoding="utf-8"))
    parts, masks, targets = [], [], []
    model = None
    for i, chunk in enumerate(chunks):
        guard.check(boundary=True)
        path = work / "cache" / family / split / f"{i:05d}.pt"
        if not path.exists():
            if model is None:
                if family == "resnet18":
                    weights = read_json(ROOT / "configs/resnet18-weights.json")
                    model = FrozenResNet18(ROOT / weights["path"], weights["sha256"]).cuda()
                else:
                    weights = read_json(ROOT / "configs/video-weights.json")[family]
                    model = FrozenVideoExtractor(family, ROOT / weights["path"], weights["sha256"]).cuda()
            features, padded = extract_chunk(family, model, dataset, chunk, guard.check, inputs, video_config, profile)
            if not torch.isfinite(features).all():
                raise ValueError(f"Nonfinite features: {path}")
            guard.cache_write(path, {"identity": identity, "index": i, "features": features, "padded": padded})
            print(f"{family} {split} cache {i+1}/{len(chunks)}", flush=True)
        payload = load_tensor(path)
        x, mask = payload["features"], payload["padded"]
        if (payload["identity"] != identity or payload["index"] != i
                or tuple(x.shape) != (len(chunk), *FAMILIES[family]) or x.dtype != torch.float32
                or mask.shape != x.shape[:2] or mask.dtype != torch.bool or not torch.isfinite(x).all()):
            raise ValueError(f"Invalid committed cache block: {path}")
        parts.append(x)
        masks.append(mask)
        targets.extend(row["target"] for row in chunk)
    return torch.cat(parts), torch.cat(masks), torch.tensor(targets, dtype=torch.float32)


def make_head(family, architecture):
    from video_event_highlights.models.pooling import PoolingHead, temporal_mean
    from video_event_highlights.models.temporal_transformer import TemporalTransformer

    if architecture == "transformer":
        config = tomllib.loads((ROOT / "configs/runs/transformer-pilot.toml").read_text(encoding="utf-8"))
        model = TemporalTransformer(**config["model"]).cuda()
        return model, model
    model = PoolingHead(FAMILIES[family][1]).cuda()

    def forward(x, mask):
        return model(temporal_mean(x, mask))

    return model, forward


def evaluate(model, forward, data, batch_size, guard):
    model.eval()
    x, mask, y = data
    logits = []
    with torch.inference_mode():
        for start in range(0, len(y), batch_size):
            guard.check()
            end = start + batch_size
            logits.append(forward(x[start:end].cuda(), mask[start:end].cuda()).cpu())
    values = torch.cat(logits)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(values, y)
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite validation/test loss")
    return float(loss), values.sigmoid()


def train_head(family, architecture, train, valid, budget, guard, identity, classes, *, work=WORK):
    from video_event_highlights.evaluation.windows import window_metrics
    from video_event_highlights.training.state import restore_rng, rng_state, seed_everything

    name = f"{family}-{architecture}"
    folder = work / "heads" / name
    checkpoint = folder / "last.pt"
    seed = budget["seed"][0]
    seed_everything(seed)
    model, forward = make_head(family, architecture)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    state = {"epoch": 0, "best_loss": math.inf, "best_epoch": 0, "stale": 0, "history": []}
    if checkpoint.exists():
        state = load_tensor(checkpoint)
        if state["identity"] != identity:
            raise ValueError(f"Checkpoint provenance changed: {name}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"])
    batch_size = budget["head_batch_size"]
    x, mask, y = train
    while state["epoch"] < budget["max_epochs"] and state["stale"] < budget["patience"]:
        guard.check(boundary=True)
        epoch = state["epoch"] + 1
        order = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed + epoch))
        model.train()
        for indices in order.split(batch_size):
            guard.check()
            optimizer.zero_grad(set_to_none=True)
            logits = forward(x[indices].cuda(), mask[indices].cuda())
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y[indices].cuda())
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite training loss: {name} epoch {epoch}")
            loss.backward()
            optimizer.step()
        val_loss, _ = evaluate(model, forward, valid, batch_size, guard)
        if val_loss < state["best_loss"]:
            state.update(best_loss=val_loss, best_epoch=epoch, stale=0,
                         best={key: value.detach().cpu().clone() for key, value in model.state_dict().items()})
        else:
            state["stale"] += 1
        state["history"].append({"epoch": epoch, "valid_bce": val_loss})
        state.update(epoch=epoch, identity=identity, model=model.state_dict(),
                     optimizer=optimizer.state_dict(), rng=rng_state())
        atomic_bytes(checkpoint, tensor_bytes(state))
        atomic_bytes(folder / "best.pt", tensor_bytes({"model": state["best"], "epoch": state["best_epoch"],
                                                         "identity": identity}))
        print(f"{name} epoch {epoch}: validation BCE {val_loss:.6f}", flush=True)
    guard.check(boundary=True)
    model.load_state_dict(state["best"])
    # Repair the exported best checkpoint if a previous stop interrupted its publication.
    atomic_bytes(folder / "best.pt", tensor_bytes({"model": state["best"], "epoch": state["best_epoch"],
                                                     "identity": identity}))
    loss, scores = evaluate(model, forward, valid, batch_size, guard)
    atomic_bytes(folder / "valid-scores.pt", tensor_bytes(scores))
    atomic_json(folder / "validation.json", {"identity": identity, "epoch": state["best_epoch"],
                "loss": loss, "history": state["history"], "metrics": window_metrics(valid[2], scores, classes)})


def run(args):
    global torch
    budget = read_json(ROOT / "configs/budget.json")
    if budget["status"] != "approved" or budget["fine_tuning_included"]:
        raise ValueError("Expected approved frozen comparison")
    guard = Budget(budget, args.session_minutes)
    try:
        guard.check(boundary=True)
        import torch
        from video_event_highlights.training.state import seed_everything
        from video_event_highlights.evaluation.windows import window_metrics

        seed_everything(budget["seed"][0])
        torch.set_num_threads(2)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required by the approved profile")
        provenance = {str(path.relative_to(ROOT)): digest(path) for path in [
            Path(__file__).resolve(), *sorted((ROOT / "src/video_event_highlights").rglob("*.py")),
            ROOT / "experiments/manifests/soccernet-v1/checks.json",
            ROOT / "experiments/manifests/soccernet-v1/videos.json",
            *(ROOT / "configs" / name for name in ("budget.json", "task.toml", "protocol.toml",
               "video-extractors.toml", "video-preprocessing.toml", "video-weights.json",
               "resnet18-weights.json", "resnet18-input.toml", "runs/transformer-pilot.toml"))]}
        provenance["torch"] = str(torch.__version__)
        provenance["gpu"] = torch.cuda.get_device_name()
        provenance["packages"] = {name: importlib.metadata.version(name) for name in
                                  ("torchvision", "av", "numpy", "scikit-learn", "pytorchvideo")}
        # An explicitly reviewed I/O-only patch may retain the frozen cache identity.
        plan_path = WORK / "train-valid-plan.json"
        if plan_path.exists():
            launcher_key = str(Path(__file__).resolve().relative_to(ROOT))
            saved_hash = read_json(plan_path)["provenance"][launcher_key]
            compatible = read_json(ROOT / "configs/sai19-compatible-launchers.json")
            if compatible.get(provenance[launcher_key]) == saved_hash:
                provenance[launcher_key] = saved_hash
        names = [(family, architecture) for family in FAMILIES
                 for architecture in (("pooling", "transformer") if family == "resnet18" else ("pooling",))]
        if args.test:
            complete = read_json(WORK / "train-valid-complete.json")
            prior = read_json(WORK / "train-valid-plan.json")
            prior_identity = hashlib.sha256(json.dumps(prior, sort_keys=True).encode()).hexdigest()
            if prior["provenance"] != provenance or prior_identity != complete["identity"]:
                raise ValueError("Training recipe changed since checkpoint selection")
            frozen = {}
            for family, architecture in names:
                folder = WORK / "heads" / f"{family}-{architecture}"
                if read_json(folder / "validation.json")["identity"] != complete["identity"]:
                    raise ValueError("Complete train/validation for all heads before test")
                if load_tensor(folder / "best.pt")["identity"] != complete["identity"]:
                    raise ValueError("Best checkpoint belongs to a different run")
                frozen[folder.name] = digest(folder / "best.pt")
        else:
            if (WORK / "test-plan.json").exists():
                raise ValueError("Test recipe is frozen. Continue with --test")
        dataset, classes, splits = make_plan(budget, args.test)
        plan = {"splits": splits, "classes": classes, "provenance": provenance}
        if args.test:
            plan["frozen_checkpoints"] = frozen
        identity = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
        frozen_json(WORK / ("test-plan.json" if args.test else "train-valid-plan.json"), plan)
        atomic_json(WORK / "session-status.json", {"status": "running", "test": args.test})
        for family in FAMILIES:
            guard.check(boundary=True)
            pending = []
            for _, architecture in (item for item in names if item[0] == family):
                folder = WORK / "heads" / f"{family}-{architecture}"
                result_path = folder / ("test.json" if args.test else "validation.json")
                if not result_path.exists():
                    pending.append((architecture, folder))
                elif read_json(result_path)["identity"] != identity:
                    raise ValueError(f"Existing result belongs to a different run: {result_path}")
            if not pending:
                continue
            if args.test:
                data = cache_split(family, dataset, "test", splits["test"], guard, identity)
            else:
                train = cache_split(family, dataset, "train", splits["train"], guard, identity)
                valid = cache_split(family, dataset, "valid", splits["valid"], guard, identity)
            for architecture, folder in pending:
                guard.check(boundary=True)
                if args.test:
                    model, forward = make_head(family, architecture)
                    model.load_state_dict(load_tensor(folder / "best.pt")["model"])
                    loss, scores = evaluate(model, forward, data, budget["head_batch_size"], guard)
                    atomic_bytes(folder / "test-scores.pt", tensor_bytes(scores))
                    atomic_json(folder / "test.json", {"identity": identity, "loss": loss,
                                "metrics": window_metrics(data[2], scores, classes)})
                else:
                    train_head(family, architecture, train, valid, budget, guard, identity, classes)
        atomic_json(WORK / ("test-complete.json" if args.test else "train-valid-complete.json"),
                    {"identity": identity, "heads": [f"{f}-{a}" for f, a in names]})
        print("Phase complete", flush=True)
        atomic_json(WORK / "session-status.json", {"status": "completed", "test": args.test})
    except StopRun as error:
        atomic_json(WORK / "session-status.json", {"status": "stopped", "reason": str(error), "test": args.test})
        print(str(error), flush=True)
    except Exception as error:
        atomic_json(WORK / "session-status.json", {"status": "failed", "reason": str(error), "test": args.test})
        raise
    finally:
        guard.close()


@contextmanager
def locked_session(work, resume):
    pause = work / PAUSE.name
    with (work / "session.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"\0")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise SystemExit(f"Another session holds the workspace lock: {work}") from error
        if resume:
            pause.unlink(missing_ok=True)

        def pause_handler(_signal, _frame):
            pause.touch()
            print("Pause requested. Waiting for a saved boundary.", flush=True)

        previous = signal.signal(signal.SIGINT, pause_handler)
        try:
            yield
        finally:
            signal.signal(signal.SIGINT, previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--pause", action="store_true")
    action.add_argument("--resume", action="store_true")
    parser.add_argument("--test", action="store_true", help="Explicitly freeze completed heads and evaluate test")
    parser.add_argument("--session-minutes", type=float, help="Request a pause after this active session duration")
    args = parser.parse_args()
    if args.session_minutes is not None and (not math.isfinite(args.session_minutes) or args.session_minutes <= 0):
        parser.error("--session-minutes must be positive and finite")
    WORK.mkdir(parents=True, exist_ok=True)
    if args.pause:
        PAUSE.touch()
        print("Pause requested. Wait for the running process to exit.")
        return
    with locked_session(WORK, args.resume):
        run(args)


if __name__ == "__main__":
    main()
