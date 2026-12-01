"""H06: double train volume and independently replace easy negatives at fixed size."""

import argparse
from contextlib import ExitStack
import importlib.metadata
import math
import time

import torch

import cache_sai_goal_data as cache
import prepare_sai_goal_data as preparation
from video_event_highlights.training.state import restore_rng, rng_state, seed_everything

ROOT, WORK, BUDGET = preparation.ROOT, preparation.WORK, preparation.BUDGET
runner, audio, previous = preparation.runner, preparation.audio, preparation.previous
base = previous.previous  # Frozen H04 binary-control model/training implementation.
MODELS, ARMS = preparation.MODELS, preparation.ARMS


def base_data(prepared, plan, name, index, guard):
    return base.previous.cache_source.load_data(prepared, name, index, guard, plan)


def fit(model, optimizer, train, calibration, guard, folder, stage_id, budget):
    """Same arithmetic/order/selection as the reused H04 binary controls."""
    path = folder / "last.pt"
    if path.exists():
        state = runner.load_tensor(path)
        if state["identity"] != stage_id:
            raise ValueError("H06 checkpoint identity changed")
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
                raise ValueError("Nonfinite H06 BCE")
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
        print(f"H06 epoch {epoch}: calibration BCE {validation:.6f}", flush=True)
    guard.check(boundary=True)
    model.load_state_dict(state["best"])
    return state["best_epoch"]


def mining_work(prepared, events, labels, plan, guard, run_id):
    path = WORK / "mining-plan.json"
    if path.exists():
        saved = runner.read_json(path)
        if saved["identity"] != run_id:
            raise ValueError("H06 mining belongs to another protocol")
        scores_path = WORK / "mining-extra-scores.pt"
        if runner.digest(scores_path) != saved["extra_scores_sha256"]:
            raise ValueError("Frozen H06 mining scores changed")
        extra_scores = runner.load_tensor(scores_path)
        original = runner.load_tensor(ROOT / plan["mining_base_scores"])
        if (extra_scores["identity"] != audio.baseline.extractors.identity([run_id, "mining-extra"])
                or original["identity"] != plan["base_score_identity"]):
            raise ValueError("Frozen mining score identity changed")
        expected = preparation.mine(plan["samples"]["base4096"], plan["samples"]["extra4096"],
            original["scores"].flatten().tolist(), extra_scores["scores"].flatten().tolist(), events,
            prepared[0]["classes"], plan["budget"])
        if saved != {"identity": run_id, **expected, "extra_scores_sha256": runner.digest(scores_path)}:
            raise ValueError("Frozen H06 mining selection changed")
        return saved
    print("H06: preparing shared train-only mining with frozen ResNet pooling", flush=True)
    extra = cache.read_extra(prepared, plan, "resnet18", labels, guard, run_id)
    scores_path = WORK / "mining-extra-scores.pt"
    mining_id = audio.baseline.extractors.identity([run_id, "mining-extra"])
    if not scores_path.exists():
        source = ROOT / plan["sources"]["resnet-pooling"]["folder"]
        model = base.make_head("resnet-pooling").cuda().eval().requires_grad_(False)
        state = runner.load_tensor(source / "best.pt")
        if state["identity"] != plan["sources"]["resnet-pooling"]["identity"]:
            raise ValueError("Frozen train-only mining model changed")
        model.load_state_dict(state["model"], strict=True)
        scores = base.predict(model, extra, plan["budget"]["head_batch_size"], guard)[1]
        runner.atomic_bytes(scores_path, runner.tensor_bytes({"identity": mining_id, "scores": scores}))
        del model
    extra_scores = runner.load_tensor(scores_path)
    original = runner.load_tensor(ROOT / plan["mining_base_scores"])
    if extra_scores["identity"] != mining_id or original["identity"] != plan["base_score_identity"]:
        raise ValueError("Mining scores changed identity")
    result = preparation.mine(plan["samples"]["base4096"], plan["samples"]["extra4096"],
        original["scores"].flatten().tolist(), extra_scores["scores"].flatten().tolist(), events,
        prepared[0]["classes"], plan["budget"])
    saved = {"identity": run_id, **result, "extra_scores_sha256": runner.digest(scores_path)}
    runner.frozen_json(path, saved)
    print(f"H06: frozen {len(saved['pairs'])} train-only replacements: {path}", flush=True)
    return saved


def ensure_mining(prepared, events, labels, plan, guard, run_id):
    if (WORK / "mining-plan.json").exists():
        return mining_work(prepared, events, labels, plan, guard, run_id)
    path = WORK / "mining-runtime.json"
    runtime = runner.read_json(path) if path.exists() else {
        "identity": run_id, "active_seconds": 0., "attempts": 0, "peak_cuda_allocated_bytes": 0}
    if runtime["identity"] != run_id:
        raise ValueError("Mining runtime belongs to another experiment")
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    try:
        return mining_work(prepared, events, labels, plan, guard, run_id)
    finally:
        runtime["active_seconds"] += time.monotonic() - started
        runtime["attempts"] += 1
        runtime["peak_cuda_allocated_bytes"] = max(runtime["peak_cuda_allocated_bytes"], torch.cuda.max_memory_allocated())
        runner.atomic_json(path, runtime)


def assemble(base_train, extra, arm, mining):
    if arm == "expanded8192":
        return tuple(torch.cat((left, right)) for left, right in zip(base_train, extra, strict=True))
    if arm != "hard4096":
        raise ValueError("Expected an H06 changed-data arm")
    result = tuple(value.clone() for value in base_train)
    for pair in mining["pairs"]:
        destination, origin = pair["base_index"], pair["extra_index"]
        if bool(result[2][destination]) or bool(extra[2][origin]):
            raise ValueError("Hard mining must never replace or introduce a Goal-positive window")
        for left, right in zip(result, extra, strict=True):
            left[destination] = right[origin]
    return result


def register_control(plan, name, run_id):
    folder = WORK / name / "base4096"
    source = plan["controls"][name]
    report = runner.read_json(ROOT / source["folder"] / "comparison.json")
    runner.frozen_json(folder / "comparison.json", {"identity": audio.baseline.extractors.identity([run_id, name, "base4096"]),
        "name": name, "arm": "base4096", "reused_control": True, "source": source,
        "checkpoint": source["folder"] + "/best.pt", "scores": source["folder"] + "/assessment-scores.pt",
        "results": report["results"], "best_epoch": report["best_epoch"],
        "runtime": {"active_seconds": 0., "reused": True}, "historical_runtime": report["runtime"]})


def run_stage(prepared, sound, labels, plan, mining, name, arm, guard, stage_id, folder, run_id):
    budget = plan["budget"]
    best = folder / "best.pt"
    if not best.exists():
        original = base_data(prepared, plan, name, 0, guard)
        family = previous.context32.family_for(name)
        extra = cache.read_extra(prepared, plan, family, labels, guard, run_id)
        train = assemble(original, extra, arm, mining)
        del original, extra
        calibration = base_data(prepared, plan, name, 1, guard)
        # Extraction/model construction above must not alter the paired head's dropout RNG stream.
        seed_everything(budget["seed"])
        model = base.make_head(name)
        if base.state_digest(model) != plan["initial_state_sha256"][name]:
            raise ValueError("H06 initial state differs from reused binary control")
        model = model.cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=budget["learning_rate"])
        epoch = fit(model, optimizer, train, calibration, guard, folder, stage_id, budget)
        runner.atomic_bytes(best, runner.tensor_bytes({"identity": stage_id, "epoch": epoch, "model": model.state_dict()}))
        del train, calibration, optimizer, model
    checkpoint = runner.load_tensor(best)
    if checkpoint["identity"] != stage_id:
        raise ValueError("H06 best checkpoint identity changed")
    model = base.make_head(name).cuda().eval()
    model.load_state_dict(checkpoint["model"], strict=True)
    scores_path = folder / "assessment-scores.pt"
    guard.check(boundary=True)
    if not scores_path.exists():
        data = base_data(prepared, plan, name, 2, guard)
        scores = base.predict(model, data, budget["head_batch_size"], guard)[1]
        runner.atomic_bytes(scores_path, runner.tensor_bytes({"identity": stage_id, "scores": scores}))
        del data
    saved = runner.load_tensor(scores_path)
    values = saved["scores"]
    if (saved["identity"] != stage_id or values.shape != sound["scores"].shape or not torch.isfinite(values).all()
            or not ((values >= 0) & (values <= 1)).all()):
        raise ValueError("Invalid H06 assessment probabilities")
    guard.check(boundary=True)
    result = audio.compare(prepared[0], values.double().numpy(), sound["scores"].numpy(), sound["usable"].numpy()[:, None])
    return {"identity": stage_id, "name": name, "arm": arm, "best_epoch": checkpoint["epoch"],
        "reused_control": False, "checkpoint": (folder / "best.pt").relative_to(ROOT).as_posix(),
        "scores": scores_path.relative_to(ROOT).as_posix(), "weights_sha256": runner.digest(best),
        "scores_sha256": runner.digest(scores_path), "mining_sha256": runner.digest(WORK / "mining-plan.json"),
        "support": plan["support"]["expanded8192"] if arm == "expanded8192" else mining["after"], "results": result}


def stage(prepared, sound, labels, plan, mining, name, arm, guard, run_id):
    folder = WORK / name / arm
    folder.mkdir(parents=True, exist_ok=True)
    stage_id = audio.baseline.extractors.identity([run_id, name, arm, runner.digest(WORK / "mining-plan.json")])
    path = folder / "comparison.json"
    if path.exists():
        report = runner.read_json(path)
        if (report["identity"] != stage_id or runner.digest(folder / "best.pt") != report["weights_sha256"]
                or runner.digest(folder / "assessment-scores.pt") != report["scores_sha256"]):
            raise ValueError("Completed H06 stage changed")
        print(f"Already completed H06 {name} / {arm}", flush=True)
        return
    runtime_path = folder / "runtime.json"
    runtime = runner.read_json(runtime_path) if runtime_path.exists() else {
        "identity": stage_id, "active_seconds": 0., "attempts": 0, "peak_cuda_allocated_bytes": 0}
    if runtime["identity"] != stage_id:
        raise ValueError("H06 runtime identity changed")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print(f"Starting H06 {name} / {arm}", flush=True)
    started = time.monotonic()
    try:
        result = run_stage(prepared, sound, labels, plan, mining, name, arm, guard, stage_id, folder, run_id)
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
                report = runner.read_json(path)
                expected = (audio.baseline.extractors.identity([run_id, name, arm]) if arm == "base4096" else
                            audio.baseline.extractors.identity([run_id, name, arm, runner.digest(WORK / "mining-plan.json")]))
                if report["identity"] != expected:
                    raise ValueError("H06 summary includes an incompatible stage")
                reports[f"{name}-{arm}"] = {"report": path.relative_to(ROOT).as_posix(),
                    "sha256": runner.digest(path), "reused_control": report["reused_control"], "results": report["results"]}
    runner.atomic_json(WORK / "summary.json", {"identity": run_id, "completed": reports,
        "all_stages_complete": len(reports) == 12,
        "reused_control_count": sum(report["reused_control"] for report in reports.values()),
        "new_training_count": sum(not report["reused_control"] for report in reports.values()),
        "planned_reused_controls": 4, "planned_new_training": 8, "test_used": False})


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
    prepared, sound, events, labels, plan = preparation.prepare()
    if args.check:
        print(f"H06 support: {plan['support']}")
        print(f"Train exact duplicate Goal rows: {plan['label_audit']['train_exact_duplicate_goal_rows']}; "
              f"nearby pairs: {len(plan['label_audit']['train_close_goal_pairs_5000ms'])}")
        print("H06 metadata verified; feature extraction, mining inference and training not started.")
        return
    WORK.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        with runner.locked_session(WORK, False):
            runner.frozen_json(WORK / "plan.json", plan)
        print(f"H06 protocol frozen: {WORK / 'plan.json'}")
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required for manual H06 extraction and training")
    environment = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "packages": {name: importlib.metadata.version(name) for name in plan["environment"]["packages"]}}
    if environment != plan["environment"]:
        raise ValueError("Environment differs from the existing feature caches")
    with ExitStack() as locks:
        for folder, resume in ((ROOT / "runs/sai-goal-test", False), (base.previous.matched.WORK, False),
            (previous.context32.WORK, False), (base.previous.cache_source.WORK, False), (base.previous.WORK, False),
            (base.WORK, False), (previous.WORK, False), (WORK, args.resume)):
            locks.enter_context(runner.locked_session(folder, resume))
        runner.frozen_json(WORK / "plan.json", plan)
        run_id = audio.baseline.extractors.identity(plan)
        guard = runner.Budget(plan["budget"], args.session_minutes, work=WORK, budget_file=BUDGET)
        try:
            guard.check(boundary=True)
            mining = ensure_mining(prepared, events, labels, plan, guard, run_id)
            for name in (args.model,) if args.model else MODELS:
                register_control(plan, name, run_id)
                for arm in ARMS[1:]:
                    guard.check(boundary=True)
                    stage(prepared, sound, labels, plan, mining, name, arm, guard, run_id)
                    summary(plan, run_id)
            print(f"Selected H06 models complete: {WORK / 'summary.json'}", flush=True)
        except runner.StopRun as error:
            print(str(error), flush=True)
        finally:
            guard.close()


if __name__ == "__main__":
    main()
