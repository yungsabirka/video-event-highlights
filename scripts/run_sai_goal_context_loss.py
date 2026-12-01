"""H04: matched fresh heads with ordinary or distance-weighted training BCE."""

import argparse
from contextlib import ExitStack
import hashlib
import importlib.metadata
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

import run_sai_goal_offset as previous
from video_event_highlights.data.protocol import normalise_events
from video_event_highlights.training.contextual import context_weights, weighted_bce
from video_event_highlights.training.state import restore_rng, rng_state, seed_everything

ROOT, runner, audio, context32 = previous.ROOT, previous.runner, previous.audio, previous.context32
WORK = ROOT / "runs/sai-goal-context-loss"
BUDGET = ROOT / "configs/goal-context-loss-budget.json"
MODELS = previous.MODELS
ARMS = ("binary-control", "context-weighted")


def make_head(name):
    return (audio.video_control.GoalWithContext(2304) if name == "slowfast"
            else previous.matched.MatchedHead(name, 32))


def state_digest(model):
    result = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        result.update(f"{name}:{value.dtype}:{tuple(value.shape)}".encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def distances_for_rows(rows, truth):
    distances = []
    for row in rows:
        center = (row["start_ms"] + row["end_ms"]) / 2
        distances.append([min((abs(center - point) for point in truth.get(row["video_path"], [])),
                              default=math.inf)])
    return torch.tensor(distances, dtype=torch.float32)


def prepare():
    prepared, sound, _, parent = previous.prepare()
    if parent != runner.read_json(previous.WORK / "plan.json"):
        raise ValueError("H03 protocol changed")
    verification = runner.read_json(previous.WORK / "verification.json")
    if (verification["identity"] != audio.baseline.extractors.identity(parent)
            or not verification["all_four_paired_reports_reproduced_exactly"] or verification["test_used"] is not False):
        raise ValueError("Complete and verify H03 before H04")
    budget = runner.read_json(BUDGET)
    if budget["positive_radius_ms"] != 2500:
        raise ValueError("Keep the existing centered-label definition")
    inputs = prepared[0]
    rows = [row for block in prepared[1][0][2] for row in block]
    durations = {row["video_path"]: row["duration_ms"] for row in rows}
    task = previous.matched.toml("task.toml")
    path = inputs["dataset"] / task["dataset"]["train_manifest"]
    truth = {}
    for item in runner.read_json(path)["data"]:
        video = item["inputs"][0]["path"]
        if video in durations:
            events, _ = normalise_events(item["events"], durations[video])
            truth[video] = sorted({event["position_ms"] for event in events
                                   if event["head"] == "action" and event["label"] == "Goal"})
    if truth.keys() != durations.keys():
        raise ValueError("Missing train annotations")
    labels = prepared[2][0]
    distances = distances_for_rows(rows, truth)
    weights = context_weights(distances, labels, budget["positive_radius_ms"], budget["outer_radius_ms"])
    weight_summary = {"train_windows": len(labels), "positive_windows": int(labels.sum()),
        "downweighted_negative_windows": int(((weights < 1) & (labels == 0)).sum()),
        "full_weight_negative_windows": int(((weights == 1) & (labels == 0)).sum()),
        "weight_sum": float(weights.sum()), "negative_weight_sum": float(weights[labels == 0].sum()),
        "minimum_weight": float(weights.min()),
        "weights_identity": audio.baseline.extractors.identity(weights.tolist())}
    initial, parameters = {}, {}
    for name in MODELS:
        seed_everything(budget["seed"])
        model = make_head(name)
        initial[name] = state_digest(model)
        parameters[name] = sum(parameter.numel() for parameter in model.parameters())
    paths = (Path(__file__), BUDGET, ROOT / "src/video_event_highlights/training/contextual.py",
        previous.WORK / "plan.json", previous.WORK / "verification.json", ROOT / "scripts/run_sai_goal_offset.py",
        ROOT / "scripts/run_sai_goal_vlad.py", ROOT / "scripts/run_sai_goal_context32.py",
        ROOT / "scripts/run_sai_goal_matched.py", ROOT / "scripts/run_sai_goal_audio.py",
        ROOT / "scripts/run_sai_goal_long_context.py", ROOT / "scripts/run_sai_goal_before_after.py",
        ROOT / "src/video_event_highlights/models/temporal_transformer.py",
        ROOT / "src/video_event_highlights/models/pooling.py", ROOT / "src/video_event_highlights/training/state.py",
        ROOT / "scripts/run_sai19.py", path)
    plan = {"hypothesis": "H04", "models": list(MODELS), "arms": list(ARMS), "context_seconds": 32,
        "method": "Same hard labels; negative weights ramp from 0 at 2.5s to 1 at 8s from nearest Goal; positive weights 1",
        "loss": "sum(weight * BCEWithLogits) / sum(weight) within each train minibatch; control weights all 1",
        "initialization": "Fresh classification heads with identical seed/state in each pair; backbones remain frozen",
        "selection": "Same unweighted hard-label calibration BCE for both arms, including random epoch 0",
        "scope": "Symmetric negative-distance weighting inspired by CALF; not its asymmetric segmentation/spotting system",
        "source_paper": "https://arxiv.org/abs/1912.01326", "budget": budget,
        "initial_state_sha256": initial, "parameters": parameters, "weight_summary": weight_summary,
        "counts": prepared[3], "sources": parent["sources"], "environment": parent["environment"],
        "h01_identity": parent["h01_identity"], "matched_identity": parent["matched_identity"],
        "h03_offsets_applied": False, "test_used": False,
        "provenance": {path.relative_to(ROOT).as_posix(): runner.digest(path) for path in paths}}
    return prepared, sound, weights, plan


@torch.inference_mode()
def predict(model, data, size, guard):
    model.eval()
    logits = []
    device = next(model.parameters()).device
    for start in range(0, len(data[0]), size):
        guard.check()
        logits.append(model(data[0][start:start + size].to(device), data[1][start:start + size].to(device)).cpu())
    values = torch.cat(logits)
    loss = float(F.binary_cross_entropy_with_logits(values, data[2]))
    if not math.isfinite(loss):
        raise ValueError("Nonfinite hard-label calibration BCE")
    return loss, values.sigmoid()


def fit(model, optimizer, train, calibration, weights, guard, folder, stage_id, budget):
    path = folder / "last.pt"
    if path.exists():
        state = runner.load_tensor(path)
        if state["identity"] != stage_id:
            raise ValueError("H04 checkpoint provenance changed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"])
    else:
        initial = predict(model, calibration, budget["head_batch_size"], guard)[0]
        state = {"identity": stage_id, "epoch": 0, "best_epoch": 0, "history": [],
            "best_loss": initial, "initial_validation_bce": initial,
            "initial_state_sha256": state_digest(model),
            "best": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng_state()}
        runner.atomic_bytes(path, runner.tensor_bytes(state))
    device = next(model.parameters()).device
    while state["epoch"] < budget["max_epochs"] and state["epoch"] - state["best_epoch"] < budget["patience"]:
        guard.check(boundary=True)
        epoch = state["epoch"] + 1
        order = torch.randperm(len(train[0]), generator=torch.Generator().manual_seed(budget["seed"] + epoch))
        model.train()
        total_loss = 0.
        for indices in order.split(budget["head_batch_size"]):
            guard.check()
            optimizer.zero_grad(set_to_none=True)
            logits = model(train[0][indices].to(device), train[1][indices].to(device))
            loss = weighted_bce(logits, train[2][indices].to(device), weights[indices].to(device))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite H04 training loss")
            loss.backward()
            optimizer.step()
            total_loss += loss.detach().item() * len(indices)
        validation = predict(model, calibration, budget["head_batch_size"], guard)[0]
        state["history"].append({"train_minibatch_loss_mean": total_loss / len(train[0]),
                                 "calibration_bce": validation})
        if validation < state["best_loss"]:
            state.update(best_loss=validation, best_epoch=epoch,
                best={key: value.detach().cpu().clone() for key, value in model.state_dict().items()})
        state.update(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(), rng=rng_state())
        runner.atomic_bytes(path, runner.tensor_bytes(state))
        print(f"H04 epoch {epoch}: calibration BCE {validation:.6f}", flush=True)
    guard.check(boundary=True)
    model.load_state_dict(state["best"])
    return state["best_epoch"]


def run_stage(prepared, sound, train_weights, plan, name, arm, guard, stage_id, folder):
    budget = plan["budget"]
    seed_everything(budget["seed"])
    model = make_head(name)
    if state_digest(model) != plan["initial_state_sha256"][name]:
        raise ValueError("Pair initialization changed")
    model = model.cuda()
    best = folder / "best.pt"
    if not best.exists():
        train = previous.cache_source.load_data(prepared, name, 0, guard, plan)
        calibration = previous.cache_source.load_data(prepared, name, 1, guard, plan)
        weights = train_weights if arm == "context-weighted" else torch.ones_like(train_weights)
        optimizer = torch.optim.Adam(model.parameters(), lr=budget["learning_rate"])
        epoch = fit(model, optimizer, train, calibration, weights, guard, folder, stage_id, budget)
        runner.atomic_bytes(best, runner.tensor_bytes({"identity": stage_id, "epoch": epoch, "model": model.state_dict()}))
        del train, calibration, optimizer
    checkpoint = runner.load_tensor(best)
    if checkpoint["identity"] != stage_id:
        raise ValueError("H04 best checkpoint identity changed")
    model.load_state_dict(checkpoint["model"], strict=True)
    scores_path = folder / "assessment-scores.pt"
    guard.check(boundary=True)
    if not scores_path.exists():
        data = previous.cache_source.load_data(prepared, name, 2, guard, plan)
        scores = predict(model, data, budget["head_batch_size"], guard)[1]
        runner.atomic_bytes(scores_path, runner.tensor_bytes({"identity": stage_id, "scores": scores}))
        del data
    saved = runner.load_tensor(scores_path)
    values = saved["scores"]
    if (saved["identity"] != stage_id or values.shape != sound["scores"].shape
            or not torch.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all()):
        raise ValueError("Invalid H04 assessment scores")
    guard.check(boundary=True)
    result = audio.compare(prepared[0], values.double().numpy(), sound["scores"].numpy(), sound["usable"].numpy()[:, None])
    return {"identity": stage_id, "name": name, "arm": arm, "best_epoch": checkpoint["epoch"],
        "parameters": plan["parameters"][name], "initial_state_sha256": plan["initial_state_sha256"][name],
        "weights_sha256": runner.digest(best), "scores_sha256": runner.digest(scores_path), "results": result}


def stage(prepared, sound, weights, plan, name, arm, guard, run_id):
    folder = WORK / name / arm
    folder.mkdir(parents=True, exist_ok=True)
    stage_id = audio.baseline.extractors.identity([run_id, name, arm])
    path = folder / "comparison.json"
    if path.exists():
        saved = runner.read_json(path)
        if (saved["identity"] != stage_id or saved["weights_sha256"] != runner.digest(folder / "best.pt")
                or saved["scores_sha256"] != runner.digest(folder / "assessment-scores.pt")):
            raise ValueError("Completed H04 stage changed")
        print(f"Already completed H04 {name} / {arm}", flush=True)
        return
    runtime_path = folder / "runtime.json"
    runtime = runner.read_json(runtime_path) if runtime_path.exists() else {
        "identity": stage_id, "active_seconds": 0., "peak_cuda_allocated_bytes": 0, "attempts": 0}
    if runtime["identity"] != stage_id:
        raise ValueError("H04 runtime identity changed")
    print(f"Starting H04 {name} / {arm}", flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    try:
        result = run_stage(prepared, sound, weights, plan, name, arm, guard, stage_id, folder)
    finally:
        runtime["active_seconds"] += time.monotonic() - started
        runtime["attempts"] += 1
        runtime["peak_cuda_allocated_bytes"] = max(runtime["peak_cuda_allocated_bytes"], torch.cuda.max_memory_allocated())
        runner.atomic_json(runtime_path, runtime)
    runner.atomic_json(path, {**result, "runtime": runtime})
    print(f"Stage complete: {path}", flush=True)


def summary(plan, run_id):
    reports = {}
    for name in MODELS:
        for arm in ARMS:
            path = WORK / name / arm / "comparison.json"
            if path.exists():
                saved = runner.read_json(path)
                if saved["identity"] != audio.baseline.extractors.identity([run_id, name, arm]):
                    raise ValueError("Incompatible H04 summary report")
                reports[f"{name}-{arm}"] = {"report": path.relative_to(ROOT).as_posix(),
                    "sha256": runner.digest(path), "results": saved["results"], "runtime": saved["runtime"]}
    original = runner.read_json(context32.WORK / "summary.json")
    historical = {name: original["completed"][f"{name}-32s"]["results"] for name in MODELS}
    runner.atomic_json(WORK / "summary.json", {"identity": run_id, "completed": reports,
        "original_h01_32s": historical, "all_stages_complete": len(reports) == 8, "test_used": False})


def check(plan):
    for name in MODELS:
        seed_everything(plan["budget"]["seed"])
        left = make_head(name).eval()
        seed_everything(plan["budget"]["seed"])
        right = make_head(name).eval()
        if not state_digest(left) == state_digest(right) == plan["initial_state_sha256"][name]:
            raise AssertionError("Paired states differ")
        dim = 2304 if name == "slowfast" else 2048 if name == "x3d" else 512
        x = torch.randn(2, 32 if name.startswith("resnet") else 6, dim)
        mask = torch.zeros(x.shape[:2], dtype=torch.bool)
        torch.testing.assert_close(left(x, mask), right(x, mask), atol=0, rtol=0)
        left(x, mask).sum().backward()
        print(f"{name}: identical initial logits, state hashes and CPU backward", flush=True)
    print(f"H04 train weights: {plan['weight_summary']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true")
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--resume", action="store_true")
    parser.add_argument("--session-minutes", type=float)
    args = parser.parse_args()
    if not (args.check or args.prepare) and (args.session_minutes is None or not math.isfinite(args.session_minutes)
                                           or args.session_minutes <= 0):
        parser.error("Specify positive --session-minutes")
    runner.torch = torch
    torch.set_num_threads(1 if args.check or args.prepare else 2)
    prepared, sound, weights, plan = prepare()
    if args.check:
        check(plan)
        return
    WORK.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        with runner.locked_session(WORK, False):
            runner.frozen_json(WORK / "plan.json", plan)
        print(f"H04 protocol frozen: {WORK / 'plan.json'}")
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the manual H04 experiment")
    environment = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "packages": {name: importlib.metadata.version(name) for name in plan["environment"]["packages"]}}
    if environment != plan["environment"]:
        raise ValueError("Environment differs from the controls")
    with ExitStack() as locks:
        for folder, resume in ((ROOT / "runs/sai-goal-test", False), (previous.matched.WORK, False),
                               (context32.WORK, False), (previous.cache_source.WORK, False),
                               (previous.WORK, False), (WORK, args.resume)):
            locks.enter_context(runner.locked_session(folder, resume))
        runner.frozen_json(WORK / "plan.json", plan)
        run_id = audio.baseline.extractors.identity(plan)
        guard = runner.Budget(plan["budget"], args.session_minutes, work=WORK, budget_file=BUDGET)
        try:
            for name in (args.model,) if args.model else MODELS:
                for arm in ARMS:
                    guard.check(boundary=True)
                    stage(prepared, sound, weights, plan, name, arm, guard, run_id)
                    summary(plan, run_id)
            print(f"Selected H04 models complete: {WORK / 'summary.json'}", flush=True)
        except runner.StopRun as error:
            print(str(error), flush=True)
        finally:
            guard.close()


if __name__ == "__main__":
    main()
