"""Manual H07 full-development comparison, with durable banks and head checkpoints."""

import argparse
from copy import deepcopy
from contextlib import ExitStack
import importlib.metadata
import math
import time

import torch

import cache_sai_goal_frame_full as cache
import prepare_sai_goal_frame_full as preparation

ROOT, WORK, BUDGET = preparation.ROOT, preparation.WORK, preparation.BUDGET
pilot, runner, audio = preparation.pilot, preparation.runner, preparation.audio
MODELS, ARMS = preparation.MODELS, preparation.ARMS


def execution_identity(plan):
    """A documented time-only extension preserves existing artifact identities."""
    path = WORK / "budget-extension.json"
    if not path.exists():
        return audio.baseline.extractors.identity(plan)
    change = runner.read_json(path)
    original_path = ROOT / change["original_plan"]
    if runner.digest(original_path) != change["original_plan_sha256"]:
        raise ValueError("Budget extension archive changed")
    original = runner.read_json(original_path)
    expected = deepcopy(original)
    expected["budget"]["runtime_cap_seconds"] = change["new_limit_seconds"]
    expected["provenance"][BUDGET.relative_to(ROOT).as_posix()] = runner.digest(BUDGET)
    expected["provenance"]["scripts/run_sai_goal_frame_full.py"] = runner.digest(ROOT / "scripts/run_sai_goal_frame_full.py")
    identity = audio.baseline.extractors.identity(original)
    if (plan != expected or change["artifact_identity"] != identity
            or change["new_limit_seconds"] <= original["budget"]["runtime_cap_seconds"]):
        raise ValueError("Budget extension may only change the time cap and its recorded code/config hashes")
    return identity


def control(plan, name, run_id):
    source = plan["controls"][name]
    report = runner.read_json(ROOT / source["folder"] / "comparison.json")
    runner.frozen_json(WORK / name / "crop/comparison.json", {
        "identity": audio.baseline.extractors.identity([run_id, name, "crop"]), "name": name, "arm": "crop",
        "reused_control": True, "source": source, "best_epoch": report["best_epoch"], "results": report["results"],
        "runtime": {"active_seconds": 0., "reused": True}, "historical_runtime": report["runtime"]})


def run_stage(prepared, sound, plan, name, guard, stage_id, folder, run_id):
    family = pilot.previous.previous.context32.family_for(name)
    best = folder / "best.pt"
    if not best.exists():
        train = cache.train_data(prepared, plan, family, guard, run_id)
        calibration = cache.calibration_data(prepared, plan, family, guard, run_id)
        pilot.seed_everything(plan["budget"]["seed"])
        model = pilot.base.make_head(name)
        if pilot.base.state_digest(model) != plan["initial_state_sha256"][name]:
            raise ValueError("Full H07 initialization differs from crop control")
        model = model.cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=plan["budget"]["learning_rate"])
        epoch = pilot.fit(model, optimizer, train, calibration, guard, folder, stage_id, plan["budget"])
        runner.atomic_bytes(best, runner.tensor_bytes({"identity": stage_id, "epoch": epoch, "model": model.state_dict()}))
        del train, calibration, optimizer, model
    checkpoint = runner.load_tensor(best)
    if checkpoint["identity"] != stage_id:
        raise ValueError("Full H07 checkpoint changed identity")
    path = folder / "assessment-scores.pt"
    if not path.exists():
        model = pilot.base.make_head(name).cuda().eval()
        model.load_state_dict(checkpoint["model"], strict=True)
        chunks = []
        for i, rows in enumerate(plan["validation_rows"]["assessment"].values()):
            guard.check(boundary=True)
            score_path = WORK / "cache/scores" / name / f"{i:02d}.pt"
            if not score_path.exists():
                x, mask = cache.half_data(prepared, plan, family, "assessment", i, rows, guard, run_id)
                labels = torch.zeros(len(rows), 1)
                scores = pilot.base.predict(model, (x, mask, labels), plan["budget"]["head_batch_size"], guard)[1]
                guard.cache_write(score_path, {"identity": stage_id, "half_index": i, "video": rows[0]["video_path"], "scores": scores})
                del x, mask
            saved = runner.load_tensor(score_path)
            if (saved["identity"] != stage_id or saved["half_index"] != i or saved["video"] != rows[0]["video_path"]
                    or saved["scores"].shape != (len(rows), 1) or not torch.isfinite(saved["scores"]).all()
                    or not ((0 <= saved["scores"]) & (saved["scores"] <= 1)).all()):
                raise ValueError("Full H07 half score checkpoint changed")
            chunks.append(saved["scores"])
            print(f"H07 full {name}: assessment half {i + 1}/{len(plan['validation_rows']['assessment'])} scored", flush=True)
        runner.atomic_bytes(path, runner.tensor_bytes({"identity": stage_id, "scores": torch.cat(chunks)}))
        del model
    saved = runner.load_tensor(path)
    if (saved["identity"] != stage_id or saved["scores"].shape != sound["scores"].shape
            or not torch.isfinite(saved["scores"]).all() or not ((0 <= saved["scores"]) & (saved["scores"] <= 1)).all()):
        raise ValueError("Invalid full H07 assessment scores")
    guard.check(boundary=True)
    result = audio.compare(prepared[0], saved["scores"].double().numpy(), sound["scores"].numpy(), sound["usable"].numpy()[:, None])
    return {"identity": stage_id, "name": name, "arm": "full_frame", "reused_control": False,
        "best_epoch": checkpoint["epoch"], "weights_sha256": runner.digest(best), "scores_sha256": runner.digest(path),
        "results": result}


def stage(prepared, sound, plan, name, guard, run_id):
    folder = WORK / name / "full_frame"
    folder.mkdir(parents=True, exist_ok=True)
    stage_id = audio.baseline.extractors.identity([run_id, name, "full_frame"])
    report_path = folder / "comparison.json"
    if report_path.exists():
        report = runner.read_json(report_path)
        if (report["identity"] != stage_id or report["weights_sha256"] != runner.digest(folder / "best.pt")
                or report["scores_sha256"] != runner.digest(folder / "assessment-scores.pt")):
            raise ValueError("Full H07 completed artifacts changed")
        print(f"Already complete full H07: {name}", flush=True)
        return
    runtime_path = folder / "runtime.json"
    runtime = runner.read_json(runtime_path) if runtime_path.exists() else {
        "identity": stage_id, "active_seconds": 0., "attempts": 0, "peak_cuda_allocated_bytes": 0}
    if runtime["identity"] != stage_id:
        raise ValueError("Full H07 runtime changed identity")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    try:
        result = run_stage(prepared, sound, plan, name, guard, stage_id, folder, run_id)
    finally:
        runtime["active_seconds"] += time.monotonic() - started
        runtime["attempts"] += 1
        runtime["peak_cuda_allocated_bytes"] = max(runtime["peak_cuda_allocated_bytes"], torch.cuda.max_memory_allocated())
        runner.atomic_json(runtime_path, runtime)
    runner.atomic_json(report_path, {**result, "runtime": runtime})
    print(f"Stage complete: {report_path}", flush=True)


def summary(run_id):
    completed = {}
    for name in MODELS:
        for arm in ARMS:
            path = WORK / name / arm / "comparison.json"
            if path.exists():
                report = runner.read_json(path)
                if report["identity"] != audio.baseline.extractors.identity([run_id, name, arm]):
                    raise ValueError("Full H07 summary changed identity")
                completed[f"{name}-{arm}"] = {"report": path.relative_to(ROOT).as_posix(), "sha256": runner.digest(path),
                    "reused_control": report["reused_control"], "results": report["results"]}
    runner.atomic_json(WORK / "summary.json", {"identity": run_id, "completed": completed,
        "all_stages_complete": len(completed) == 4, "full_development_evaluation_complete": len(completed) == 4,
        "test_used": False, "confirmation_panel_used": False})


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
        print(f"H07 full bank counts: {plan['bank_counts']}")
        print("Metadata only; feature extraction and training not started.")
        return
    WORK.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        with runner.locked_session(WORK, False):
            runner.frozen_json(WORK / "plan.json", plan)
        print(f"Full H07 protocol frozen: {WORK / 'plan.json'}")
        return
    if not torch.cuda.is_available():
        parser.error("CUDA required for the manual full H07 run")
    environment = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "packages": {key: importlib.metadata.version(key) for key in plan["environment"]["packages"]}}
    if environment != plan["environment"]:
        raise ValueError("Full H07 environment changed")
    base, previous = pilot.base, pilot.previous
    with ExitStack() as locks:
        for folder, resume in ((ROOT / "runs/sai-goal-test", False), (base.previous.matched.WORK, False),
            (previous.previous.context32.WORK, False), (base.previous.cache_source.WORK, False),
            (base.previous.WORK, False), (base.WORK, False), (previous.previous.WORK, False),
            (previous.WORK, False), (pilot.WORK, False), (WORK, args.resume)):
            locks.enter_context(runner.locked_session(folder, resume))
        runner.frozen_json(WORK / "plan.json", plan)
        run_id = execution_identity(plan)
        sound = runner.load_tensor(audio.WORK / "assessment-scores.pt")
        if (runner.digest(audio.WORK / "assessment-scores.pt") != plan["audio_scores_sha256"]
                or sound["identity"] != plan["audio_identity"]):
            raise ValueError("Full H07 frozen audio scores changed")
        guard = runner.Budget(plan["budget"], args.session_minutes, work=WORK, budget_file=BUDGET)
        try:
            for name in (args.model,) if args.model else MODELS:
                guard.check(boundary=True)
                control(plan, name, run_id)
                stage(prepared, sound, plan, name, guard, run_id)
                summary(run_id)
            print(f"Selected full H07 models complete: {WORK / 'summary.json'}", flush=True)
        except runner.StopRun as error:
            print(str(error), flush=True)
        finally:
            guard.close()


if __name__ == "__main__":
    main()
