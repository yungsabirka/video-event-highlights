"""H03: separate offset regressors on frozen features, with unchanged class scores."""

import argparse
from contextlib import ExitStack
import importlib.metadata
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import evaluate_goal_offsets as evaluation
import run_sai_goal_vlad as cache_source
from video_event_highlights.data.protocol import normalise_events
from video_event_highlights.models.temporal_offset import TemporalOffset
from video_event_highlights.training.state import restore_rng, rng_state, seed_everything

context32, matched, audio = cache_source.context32, cache_source.matched, cache_source.audio
ROOT, runner = cache_source.ROOT, cache_source.runner
WORK = ROOT / "runs/sai-goal-offset"
BUDGET = ROOT / "configs/goal-offset-budget.json"
MODELS = context32.MODELS
FAMILIES = ("resnet18", "x3d_s", "slowfast_r50")
REPRESENTATIVES = dict(zip(FAMILIES, ("resnet-pooling", "x3d", "slowfast"), strict=True))
DIMENSIONS = dict(zip(FAMILIES, (512, 2048, 2304), strict=True))


def make_head(family, budget):
    return TemporalOffset(DIMENSIONS[family], 32 if family == "resnet18" else 6,
                          budget["projected_dim"], budget["hidden_dim"], budget["radius_ms"])


def targets_for_rows(rows, truth, labels, radius_ms=2500):
    if labels.shape != (len(rows), 1):
        raise ValueError("Label order/shape differs from windows")
    targets = torch.zeros_like(labels)
    for i, row in enumerate(rows):
        center = (row["start_ms"] + row["end_ms"]) / 2
        nearby = [point for point in truth.get(row["video_path"], [])
                  if row["start_ms"] <= point < row["end_ms"] and abs(point - center) <= radius_ms]
        if bool(nearby) != bool(labels[i, 0]):
            raise ValueError(f"Centered offset target differs from source label at row {i}")
        if nearby:
            targets[i, 0] = min(nearby, key=lambda point: (abs(point - center), point)) - center
    return targets


def prepare():
    prepared, sound, parent = cache_source.prepare()
    if parent != runner.read_json(cache_source.WORK / "plan.json"):
        raise ValueError("H02 protocol changed")
    previous = runner.read_json(cache_source.WORK / "verification.json")
    if (previous["identity"] != audio.baseline.extractors.identity(parent)
            or not previous["all_six_reports_reproduced_exactly"] or previous["test_used"] is not False):
        raise ValueError("Complete and verify H02 before H03")
    budget = runner.read_json(BUDGET)
    if budget["radius_ms"] != 2500:
        raise ValueError("H03 is fixed to the existing centered-label radius")
    inputs = prepared[0]
    rows = [[row for block in part[2] for row in block] for part in prepared[1]]
    row_identity = lambda values: audio.baseline.extractors.identity([
        [row[key] for key in ("video_path", "start_ms", "end_ms", "duration_ms")] for row in values])
    for family in FAMILIES:
        for reference, part in zip(rows, context32.parts_for(prepared, family), strict=True):
            if row_identity(reference) != row_identity([row for block in part[2] for row in block]):
                raise ValueError(f"Feature/target ordering differs for {family}")
    task = matched.toml("task.toml")
    train_path = inputs["dataset"] / task["dataset"]["train_manifest"]
    durations = {row["video_path"]: row["duration_ms"] for row in rows[0]}
    truth = {}
    for item in runner.read_json(train_path)["data"]:
        video = item["inputs"][0]["path"]
        if video in durations:
            events, _ = normalise_events(item["events"], durations[video])
            truth[video] = sorted({event["position_ms"] for event in events
                                   if event["head"] == "action" and event["label"] == "Goal"})
    if truth.keys() != durations.keys():
        raise ValueError("Missing train annotations")
    targets = [targets_for_rows(part, annotations, labels, budget["radius_ms"])
               for part, annotations, labels in zip(rows, (truth, inputs["truth"]["Goal"], inputs["extra_truth"]["Goal"]),
                                                     prepared[2], strict=True)]
    support = []
    for part, target, label in zip(rows, targets, prepared[2], strict=True):
        positive = label[:, 0].bool()
        keys = {(row["video_path"], (row["start_ms"] + row["end_ms"]) / 2 + float(value))
                for row, value, valid in zip(part, target[:, 0], positive, strict=True) if valid}
        support.append({"positive_windows": int(positive.sum()), "unique_labeled_goals": len(keys),
            "center_mae_ms": float(target[positive].abs().mean()),
            "targets_identity": audio.baseline.extractors.identity([row_identity(part), target.tolist(), label.tolist()])})
    sources = {}
    for name in MODELS:
        folder, report = cache_source.source_for(name)
        if runner.digest(folder / "assessment-scores.pt") != report["scores_sha256"]:
            raise ValueError("Frozen classifier scores changed")
        sources[name] = {"folder": folder.relative_to(ROOT).as_posix(), "identity": report["identity"],
            "report_sha256": runner.digest(folder / "comparison.json"), "scores_sha256": report["scores_sha256"],
            "weights_sha256": report["weights_sha256"]}
    paths = (Path(__file__), BUDGET, ROOT / "scripts/evaluate_goal_offsets.py",
        ROOT / "src/video_event_highlights/models/temporal_offset.py", train_path,
        ROOT / "scripts/run_sai_goal_vlad.py", cache_source.WORK / "plan.json",
        cache_source.WORK / "verification.json", context32.WORK / "plan.json", context32.WORK / "summary.json",
        ROOT / "scripts/run_sai_goal_context32.py", ROOT / "scripts/run_sai_goal_audio.py",
        ROOT / "scripts/evaluate_quality_threshold_transfer.py", ROOT / "scripts/evaluate_e2e_spot_validation.py",
        ROOT / "scripts/evaluate_sai19_validation_postprocessing.py", ROOT / "scripts/run_sai19.py",
        ROOT / "src/video_event_highlights/evaluation/spotting.py", ROOT / "src/video_event_highlights/inference/events.py",
        ROOT / "src/video_event_highlights/training/state.py")
    parameters = {family: sum(p.numel() for p in make_head(family, budget).parameters()) for family in FAMILIES}
    plan = {"hypothesis": "H03", "models": list(MODELS), "families": list(FAMILIES),
        "method": "Independent bounded offset MLP on ordered cached tokens; classification probabilities frozen",
        "control": "Same probabilities, smoothing, NMS and LOMO policy with zero offset",
        "targets": "Nearest Goal minus window center, supervised only within the existing positive radius",
        "selection": "Calibration positive-window MAE only; zero-offset epoch 0 remains eligible",
        "training": "SmoothL1 of offsets normalized by radius; no negative-window regression or classifier updates",
        "application": "Shift each window timestamp before hard NMS; keep sound-only timestamps unchanged",
        "resnet_sharing": "Pooling and Transformer share the same offset regressor because cached inputs coincide",
        "support": support, "counts": prepared[3], "budget": budget, "parameters": parameters,
        "sources": sources, "environment": parent["environment"], "h01_identity": parent["h01_identity"],
        "matched_identity": parent["matched_identity"], "test_used": False,
        "provenance": {path.relative_to(ROOT).as_posix(): runner.digest(path) for path in paths}}
    return prepared, sound, targets, plan


@torch.inference_mode()
def predict(model, data, size, guard):
    model.eval()
    result = []
    device = next(model.parameters()).device
    for start in range(0, len(data[0]), size):
        guard.check()
        result.append(model(data[0][start:start + size].to(device), data[1][start:start + size].to(device)).cpu())
    values = torch.cat(result)
    if not torch.isfinite(values).all() or (values.abs() > model.radius_ms + .001).any():
        raise ValueError("Invalid offset predictions")
    return values


def fit(model, optimizer, train, calibration, guard, folder, stage_id, budget):
    path = folder / "last.pt"
    if path.exists():
        state = runner.load_tensor(path)
        if state["identity"] != stage_id:
            raise ValueError("Offset checkpoint provenance changed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"])
    else:
        initial = float((predict(model, calibration, budget["head_batch_size"], guard) - calibration[2]).abs().mean())
        state = {"identity": stage_id, "epoch": 0, "best_epoch": 0, "history": [],
            "best_mae_ms": initial, "initial_mae_ms": initial,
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
            prediction = model(train[0][indices].to(device), train[1][indices].to(device))
            loss = F.smooth_l1_loss(prediction / model.radius_ms, train[2][indices].to(device) / model.radius_ms)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite offset regression loss")
            loss.backward()
            optimizer.step()
            total_loss += loss.detach().item() * len(indices)
        mae = float((predict(model, calibration, budget["head_batch_size"], guard) - calibration[2]).abs().mean())
        state["history"].append({"train_loss": total_loss / len(train[0]), "calibration_mae_ms": mae})
        if mae < state["best_mae_ms"]:
            state.update(best_mae_ms=mae, best_epoch=epoch,
                best={key: value.detach().cpu().clone() for key, value in model.state_dict().items()})
        state.update(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(), rng=rng_state())
        runner.atomic_bytes(path, runner.tensor_bytes(state))
        print(f"Offset epoch {epoch}: calibration MAE {mae:.2f} ms", flush=True)
    guard.check(boundary=True)
    model.load_state_dict(state["best"])
    return state["best_epoch"]


def train_family(prepared, targets, plan, family, guard, run_id):
    folder = WORK / family
    folder.mkdir(parents=True, exist_ok=True)
    stage_id = audio.baseline.extractors.identity([run_id, family])
    finished = folder / "complete.json"
    if finished.exists():
        report = runner.read_json(finished)
        if (report["identity"] != stage_id or runner.digest(folder / "best.pt") != report["weights_sha256"]
                or runner.digest(folder / "assessment-offsets.pt") != report["offsets_sha256"]):
            raise ValueError("Completed offset family changed")
        print(f"Already completed offset family: {family}", flush=True)
        return
    print(f"Starting offset family {family}", flush=True)
    runtime_path = folder / "runtime.json"
    runtime = runner.read_json(runtime_path) if runtime_path.exists() else {
        "identity": stage_id, "active_seconds": 0., "peak_cuda_allocated_bytes": 0, "attempts": 0}
    if runtime["identity"] != stage_id:
        raise ValueError("Offset runtime provenance changed")
    started = time.monotonic()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        budget = plan["budget"]
        seed_everything(budget["seed"])
        model = make_head(family, budget).cuda()
        name = REPRESENTATIVES[family]
        best = folder / "best.pt"
        if not best.exists():
            data = []
            for i in (0, 1):
                features, masks, labels = cache_source.load_data(prepared, name, i, guard, plan)
                positive = labels[:, 0].bool()
                if int(positive.sum()) != plan["support"][i]["positive_windows"]:
                    raise ValueError("Offset supervision changed")
                data.append((features[positive], masks[positive], targets[i][positive]))
                del features, masks, labels
            optimizer = torch.optim.Adam(model.parameters(), lr=budget["learning_rate"])
            epoch = fit(model, optimizer, *data, guard, folder, stage_id, budget)
            runner.atomic_bytes(best, runner.tensor_bytes({"identity": stage_id, "epoch": epoch, "model": model.state_dict()}))
            del data, optimizer
        checkpoint = runner.load_tensor(best)
        if checkpoint["identity"] != stage_id:
            raise ValueError("Best offset checkpoint provenance changed")
        model.load_state_dict(checkpoint["model"], strict=True)
        offsets_path = folder / "assessment-offsets.pt"
        guard.check(boundary=True)
        if not offsets_path.exists():
            data = cache_source.load_data(prepared, name, 2, guard, plan)
            values = predict(model, data, budget["head_batch_size"], guard)
            runner.atomic_bytes(offsets_path, runner.tensor_bytes({"identity": stage_id, "offsets_ms": values}))
            del data
        saved = runner.load_tensor(offsets_path)
        values = saved["offsets_ms"]
        if (saved["identity"] != stage_id or values.shape != targets[2].shape or not torch.isfinite(values).all()
                or (values.abs() > budget["radius_ms"] + .001).any()):
            raise ValueError("Assessment offsets changed")
        positive = prepared[2][2][:, 0].bool()
        diagnostic = {"positive_window_mae_ms": float((values[positive] - targets[2][positive]).abs().mean()),
                      "center_positive_window_mae_ms": plan["support"][2]["center_mae_ms"]}
        result = {"identity": stage_id, "family": family, "best_epoch": checkpoint["epoch"],
            "weights_sha256": runner.digest(best), "offsets_sha256": runner.digest(offsets_path),
            "parameters": plan["parameters"][family], "assessment_diagnostic": diagnostic}
    finally:
        runtime["active_seconds"] += time.monotonic() - started
        runtime["attempts"] += 1
        runtime["peak_cuda_allocated_bytes"] = max(runtime["peak_cuda_allocated_bytes"], torch.cuda.max_memory_allocated())
        runner.atomic_json(runtime_path, runtime)
    runner.atomic_json(finished, {**result, "runtime": runtime})
    print(f"Offset family complete: {finished}", flush=True)


def compare_model(prepared, sound, plan, name, guard, run_id):
    folder = WORK / "comparisons" / name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "comparison.json"
    stage_id = audio.baseline.extractors.identity([run_id, name])
    family_folder = WORK / context32.family_for(name)
    family = runner.read_json(family_folder / "complete.json")
    offsets_path = family_folder / "assessment-offsets.pt"
    if runner.digest(offsets_path) != family["offsets_sha256"]:
        raise ValueError("Assessment offsets hash changed")
    if path.exists():
        report = runner.read_json(path)
        if report["identity"] != stage_id or report["offsets_sha256"] != family["offsets_sha256"]:
            raise ValueError("Completed offset comparison changed")
        print(f"Already completed comparison: {name}", flush=True)
        return
    guard.check(boundary=True)
    source, source_report = cache_source.source_for(name)
    if runner.digest(source / "assessment-scores.pt") != plan["sources"][name]["scores_sha256"]:
        raise ValueError("Classifier probabilities changed during H03")
    video = runner.load_tensor(source / "assessment-scores.pt")["scores"].double().numpy()
    offsets = runner.load_tensor(offsets_path)["offsets_ms"].double().numpy()
    arguments = (prepared[0], video, sound["scores"].numpy(), sound["usable"].numpy()[:, None])
    started = time.monotonic()
    control = evaluation.compare(*arguments, np.zeros_like(offsets))
    if control["results"] != source_report["results"]:
        raise ValueError("Zero-offset control does not reproduce H01")
    guard.check(boundary=True)
    shifted = evaluation.compare(*arguments, offsets)
    runner.atomic_json(path, {"identity": stage_id, "name": name, "source": plan["sources"][name],
        "offsets_sha256": family["offsets_sha256"], "best_epoch": family["best_epoch"],
        "center": control, "offset": shifted, "common_event_errors": evaluation.common_event_errors(control, shifted),
        "evaluation_seconds": time.monotonic() - started, "test_used": False})
    print(f"Comparison complete: {path}", flush=True)


def summary(plan, run_id):
    reports = {}
    for name in MODELS:
        path = WORK / "comparisons" / name / "comparison.json"
        if path.exists():
            saved = runner.read_json(path)
            if saved["identity"] != audio.baseline.extractors.identity([run_id, name]):
                raise ValueError("Incompatible H03 summary report")
            reports[name] = {"path": path.relative_to(ROOT).as_posix(), "sha256": runner.digest(path),
                            "center": saved["center"], "offset": saved["offset"],
                            "common_event_errors": saved["common_event_errors"]}
    runner.atomic_json(WORK / "summary.json", {"identity": run_id, "completed": reports,
        "all_stages_complete": len(reports) == len(MODELS), "test_used": False})


def check(prepared, sound, targets, plan):
    for family in FAMILIES:
        model = make_head(family, plan["budget"])
        tokens = 32 if family == "resnet18" else 6
        x, mask = torch.randn(2, tokens, DIMENSIONS[family]), torch.zeros(2, tokens, dtype=torch.bool)
        if torch.count_nonzero(model(x, mask)):
            raise AssertionError("Initial offset must be zero")
        (model(x, mask) / 2500 - .2).square().mean().backward()
        print(f"{family}: zero offset and CPU backward verified; parameters {plan['parameters'][family]}")
    group = prepared[0]["extra_grouped"]
    for name in MODELS:
        source, source_report = cache_source.source_for(name)
        scores = runner.load_tensor(source / "assessment-scores.pt")["scores"].double().numpy()
        if evaluation.candidates(group, scores, np.zeros_like(scores)) != audio.candidates(group, scores):
            raise AssertionError("Zero offsets changed frozen candidates")
        control = evaluation.compare(prepared[0], scores, sound["scores"].numpy(),
                                     sound["usable"].numpy()[:, None], np.zeros_like(scores))
        if control["results"] != source_report["results"]:
            raise AssertionError("Zero-offset report differs from H01")
        print(f"{name}: complete real zero-offset control reproduced exactly on CPU", flush=True)
    print(f"H03 CPU check passed; regression support {plan['support']}")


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
    prepared, sound, targets, plan = prepare()
    if args.check:
        check(prepared, sound, targets, plan)
        return
    WORK.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        with runner.locked_session(WORK, False):
            runner.frozen_json(WORK / "plan.json", plan)
        print(f"H03 protocol frozen: {WORK / 'plan.json'}")
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the manual H03 experiment")
    environment = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "packages": {name: importlib.metadata.version(name) for name in plan["environment"]["packages"]}}
    if environment != plan["environment"]:
        raise ValueError("Environment differs from the controls")
    with ExitStack() as locks:
        for folder, resume in ((ROOT / "runs/sai-goal-test", False), (matched.WORK, False),
                               (context32.WORK, False), (cache_source.WORK, False), (WORK, args.resume)):
            locks.enter_context(runner.locked_session(folder, resume))
        runner.frozen_json(WORK / "plan.json", plan)
        run_id = audio.baseline.extractors.identity(plan)
        guard = runner.Budget(plan["budget"], args.session_minutes, work=WORK, budget_file=BUDGET)
        try:
            selected = (args.model,) if args.model else MODELS
            for name in selected:
                guard.check(boundary=True)
                train_family(prepared, targets, plan, context32.family_for(name), guard, run_id)
                compare_model(prepared, sound, plan, name, guard, run_id)
                summary(plan, run_id)
            print(f"Selected H03 models complete: {WORK / 'summary.json'}", flush=True)
        except runner.StopRun as error:
            print(str(error), flush=True)
        finally:
            guard.close()


if __name__ == "__main__":
    main()
