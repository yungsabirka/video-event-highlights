"""H07 manual short paired crop/full-frame pilot; selected-window metrics only."""

import argparse
from contextlib import ExitStack
import importlib.metadata
import math
import time

import torch
from torch.nn import functional as F

import cache_sai_goal_frame_pilot as cache
import prepare_sai_goal_frame_pilot as preparation
from video_event_highlights.evaluation.windows import window_metrics
from video_event_highlights.training.state import restore_rng, rng_state, seed_everything

ROOT, WORK, BUDGET = preparation.ROOT, preparation.WORK, preparation.BUDGET
runner, audio, previous = preparation.runner, preparation.audio, preparation.previous
base = previous.base
MODELS, ARMS = preparation.MODELS, preparation.ARMS


def fit(model, optimizer, train, calibration, guard, folder, stage_id, budget):
    path = folder / "last.pt"
    if path.exists():
        state = runner.load_tensor(path)
        if state["identity"] != stage_id:
            raise ValueError("H07 checkpoint identity changed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"])
    else:
        initial = base.predict(model, calibration, budget["head_batch_size"], guard)[0]
        state = {"identity": stage_id, "epoch": 0, "best_epoch": 0, "history": [],
            "initial_validation_bce": initial, "best_loss": initial, "initial_state_sha256": base.state_digest(model),
            "best": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng_state()}
        runner.atomic_bytes(path, runner.tensor_bytes(state))
    device = next(model.parameters()).device
    while state["epoch"] < budget["max_epochs"] and state["epoch"] - state["best_epoch"] < budget["patience"]:
        guard.check(boundary=True)
        epoch = state["epoch"] + 1
        order = torch.randperm(len(train[0]), generator=torch.Generator().manual_seed(budget["seed"] + epoch))
        total = 0.
        model.train()
        for indices in order.split(budget["head_batch_size"]):
            guard.check()
            optimizer.zero_grad(set_to_none=True)
            logits = model(train[0][indices].to(device), train[1][indices].to(device))
            target = train[2][indices].to(device)
            loss = base.weighted_bce(logits, target, torch.ones_like(target))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite H07 BCE")
            loss.backward()
            optimizer.step()
            total += loss.detach().item() * len(indices)
        validation = base.predict(model, calibration, budget["head_batch_size"], guard)[0]
        state["history"].append({"train_minibatch_loss_mean": total / len(train[0]), "calibration_bce": validation})
        if validation < state["best_loss"]:
            state.update(best_epoch=epoch, best_loss=validation,
                best={key: value.detach().cpu().clone() for key, value in model.state_dict().items()})
        state.update(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(), rng=rng_state())
        runner.atomic_bytes(path, runner.tensor_bytes(state))
        print(f"H07 epoch {epoch}: calibration BCE {validation:.6f}", flush=True)
    guard.check(boundary=True)
    model.load_state_dict(state["best"])
    return state["best_epoch"]


def threshold_for(labels, scores):
    if scores.shape != labels.shape or not torch.isfinite(scores).all():
        raise ValueError("Invalid H07 calibration scores")
    thresholds = sorted({0., *scores.flatten().tolist(), math.nextafter(float(scores.max()), math.inf)})
    def key(threshold):
        selected, positive = scores >= threshold, labels.bool()
        tp = int((selected & positive).sum())
        fp, fn = int((selected & ~positive).sum()), int((~selected & positive).sum())
        return 2 * tp / (2 * tp + fp + fn) if tp else 0., -fp, tp, threshold
    return max(thresholds, key=key)


def evaluate(calibration_labels, calibration_scores, labels, scores, records):
    for target, values in ((calibration_labels, calibration_scores), (labels, scores)):
        if values.shape != target.shape or not torch.isfinite(values).all() or not ((0 <= values) & (values <= 1)).all():
            raise ValueError("Invalid H07 pilot probabilities")
    threshold = threshold_for(calibration_labels, calibration_scores)
    matches = {}
    for match in sorted({item["window"]["match_id"] for item in records}):
        indices = [i for i, item in enumerate(records) if item["window"]["match_id"] == match]
        matches[match] = window_metrics(labels[indices], scores[indices], ["Goal"], threshold)
    return {"selected_window_metrics_only": True,
        "assessment_bce": float(F.binary_cross_entropy(scores.double().clamp(1e-12, 1 - 1e-12), labels.double())),
        "calibration_selected_threshold": threshold,
        "calibration": window_metrics(calibration_labels, calibration_scores, ["Goal"], threshold),
        "assessment": window_metrics(labels, scores, ["Goal"], threshold),
        "assessment_fixed_0_5": window_metrics(labels, scores, ["Goal"], .5), "per_match": matches}


def run_stage(prepared, plan, name, arm, guard, stage_id, folder, run_id):
    family = previous.previous.context32.family_for(name)
    best = folder / "best.pt"
    if not best.exists():
        train = cache.read_split(prepared, plan, family, "train", guard, run_id)[arm]
        calibration = cache.read_split(prepared, plan, family, "calibration", guard, run_id)[arm]
        seed_everything(plan["budget"]["seed"])
        model = base.make_head(name)
        if base.state_digest(model) != plan["initial_state_sha256"][name]:
            raise ValueError("H07 paired initialization changed")
        model = model.cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=plan["budget"]["learning_rate"])
        epoch = fit(model, optimizer, train, calibration, guard, folder, stage_id, plan["budget"])
        runner.atomic_bytes(best, runner.tensor_bytes({"identity": stage_id, "epoch": epoch, "model": model.state_dict()}))
        del train, calibration, optimizer, model
    checkpoint = runner.load_tensor(best)
    if checkpoint["identity"] != stage_id:
        raise ValueError("H07 best checkpoint changed identity")
    path = folder / "scores.pt"
    if not path.exists():
        model = base.make_head(name).cuda().eval()
        model.load_state_dict(checkpoint["model"], strict=True)
        saved = {"identity": stage_id}
        for split in ("calibration", "assessment"):
            data = cache.read_split(prepared, plan, family, split, guard, run_id)[arm]
            saved[split] = base.predict(model, data, plan["budget"]["head_batch_size"], guard)[1]
            del data
        runner.atomic_bytes(path, runner.tensor_bytes(saved))
        del model
    saved = runner.load_tensor(path)
    if saved["identity"] != stage_id:
        raise ValueError("H07 saved score identity changed")
    labels = {split: torch.tensor([[item["target"]] for item in plan["samples"][split]], dtype=torch.float32)
              for split in ("calibration", "assessment")}
    result = evaluate(labels["calibration"], saved["calibration"], labels["assessment"], saved["assessment"],
                      plan["samples"]["assessment"])
    return {"identity": stage_id, "name": name, "arm": arm, "best_epoch": checkpoint["epoch"],
        "weights_sha256": runner.digest(best), "scores_sha256": runner.digest(path), "results": result}


def stage(prepared, plan, name, arm, guard, run_id):
    folder = WORK / name / arm
    folder.mkdir(parents=True, exist_ok=True)
    stage_id = audio.baseline.extractors.identity([run_id, name, arm])
    path = folder / "comparison.json"
    if path.exists():
        saved = runner.read_json(path)
        if (saved["identity"] != stage_id or saved["weights_sha256"] != runner.digest(folder / "best.pt")
                or saved["scores_sha256"] != runner.digest(folder / "scores.pt")):
            raise ValueError("Completed H07 stage changed")
        print(f"Already completed H07 {name} / {arm}", flush=True)
        return
    runtime_path = folder / "runtime.json"
    runtime = runner.read_json(runtime_path) if runtime_path.exists() else {
        "identity": stage_id, "active_seconds": 0., "attempts": 0, "peak_cuda_allocated_bytes": 0}
    if runtime["identity"] != stage_id:
        raise ValueError("H07 runtime changed identity")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    print(f"Starting H07 {name} / {arm}", flush=True)
    try:
        result = run_stage(prepared, plan, name, arm, guard, stage_id, folder, run_id)
    finally:
        runtime["active_seconds"] += time.monotonic() - started
        runtime["attempts"] += 1
        runtime["peak_cuda_allocated_bytes"] = max(runtime["peak_cuda_allocated_bytes"], torch.cuda.max_memory_allocated())
        runner.atomic_json(runtime_path, runtime)
    runner.atomic_json(path, {**result, "runtime": runtime})
    print(f"Stage complete: {path}", flush=True)


def summary(run_id):
    reports = {}
    for name in MODELS:
        for arm in ARMS:
            path = WORK / name / arm / "comparison.json"
            if path.exists():
                item = runner.read_json(path)
                if item["identity"] != audio.baseline.extractors.identity([run_id, name, arm]):
                    raise ValueError("H07 summary contains incompatible results")
                reports[f"{name}-{arm}"] = {"report": path.relative_to(ROOT).as_posix(),
                    "sha256": runner.digest(path), "results": item["results"]}
    runner.atomic_json(WORK / "summary.json", {"identity": run_id, "completed": reports,
        "all_stages_complete": len(reports) == 8, "selected_window_pilot_only": True,
        "full_development_evaluation_complete": False, "test_used": False})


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
    prepared, plan = preparation.prepare()
    if args.check:
        print(f"H07 short pilot support: {plan['support']}")
        print("Metadata verified. Paired feature extraction and training not started.")
        return
    WORK.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        with runner.locked_session(WORK, False):
            runner.frozen_json(WORK / "plan.json", plan)
        print(f"H07 short pilot protocol frozen: {WORK / 'plan.json'}")
        return
    if not torch.cuda.is_available():
        parser.error("CUDA required for manual H07 feature extraction and training")
    environment = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "packages": {key: importlib.metadata.version(key) for key in plan["environment"]["packages"]}}
    if environment != plan["environment"]:
        raise ValueError("Environment differs from the frozen feature recipes")
    with ExitStack() as locks:
        for folder, resume in ((ROOT / "runs/sai-goal-test", False), (base.previous.matched.WORK, False),
            (previous.previous.context32.WORK, False), (base.previous.cache_source.WORK, False),
            (base.previous.WORK, False), (base.WORK, False), (previous.previous.WORK, False),
            (previous.WORK, False), (WORK, args.resume)):
            locks.enter_context(runner.locked_session(folder, resume))
        runner.frozen_json(WORK / "plan.json", plan)
        run_id = audio.baseline.extractors.identity(plan)
        guard = runner.Budget(plan["budget"], args.session_minutes, work=WORK, budget_file=BUDGET)
        try:
            for name in (args.model,) if args.model else MODELS:
                for arm in ARMS:
                    guard.check(boundary=True)
                    stage(prepared, plan, name, arm, guard, run_id)
                    summary(run_id)
            print(f"Selected H07 pilot models complete: {WORK / 'summary.json'}", flush=True)
        except runner.StopRun as error:
            print(str(error), flush=True)
        finally:
            guard.close()


if __name__ == "__main__":
    main()
