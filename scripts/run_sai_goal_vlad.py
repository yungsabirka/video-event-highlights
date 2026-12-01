"""H02: paired ordinary pooling / compact past-future NetVLAD on frozen 32s features."""

import argparse
import importlib.metadata
import math
from pathlib import Path
import time

import torch

import run_sai_goal_context32 as context32
from run_sai_goal_hypotheses import predict, seed_everything
from video_event_highlights.models.temporal_vlad import TemporalVLADAdapter

matched, audio, runner, ROOT = context32.matched, context32.audio, context32.runner, context32.ROOT
WORK = ROOT / "runs/sai-goal-vlad"
BUDGET = ROOT / "configs/goal-vlad-budget.json"
MODELS = ("resnet-pooling", "x3d", "slowfast")
ARMS = ("pooling-control", "vlad-adapter")
DIMENSIONS = {"resnet-pooling": 512, "x3d": 2048, "slowfast": 2304}


def source_for(name):
    folder = context32.WORK / name / "context-32"
    report = runner.read_json(folder / "comparison.json")
    if runner.digest(folder / "best.pt") != report["weights_sha256"]:
        raise ValueError(f"The H01 32s checkpoint changed: {name}")
    return folder, report


def make_head(name, arm, budget):
    folder, report = source_for(name)
    base = (audio.video_control.GoalWithContext(DIMENSIONS[name]) if name == "slowfast"
            else matched.MatchedHead(name, 16))
    state = runner.load_tensor(folder / "best.pt")
    if state["identity"] != report["identity"]:
        raise ValueError("H01 checkpoint identity differs")
    base.load_state_dict(state["model"], strict=True)
    if arm == "pooling-control":
        return base
    if arm != "vlad-adapter":
        raise ValueError(f"Unknown arm: {arm}")
    return TemporalVLADAdapter(base, DIMENSIONS[name], budget["projected_dim"], budget["clusters_per_half"])


def prepare():
    prepared, sound, parent = context32.prepare()
    if parent != runner.read_json(context32.WORK / "plan.json"):
        raise ValueError("The H01 frozen protocol changed")
    previous = runner.read_json(context32.WORK / "summary.json")
    parent_id = audio.baseline.extractors.identity(parent)
    if previous["identity"] != parent_id or not previous["all_stages_complete"]:
        raise ValueError("Complete H01 before H02")
    for item in previous["completed"].values():
        if runner.digest(ROOT / item["report"]) != item["sha256"]:
            raise ValueError("A completed H01 report changed")
    budget = runner.read_json(BUDGET)
    sources, parameters = {}, {}
    for name in MODELS:
        folder, report = source_for(name)
        sources[name] = {"folder": folder.relative_to(ROOT).as_posix(), "identity": report["identity"],
                         "weights_sha256": report["weights_sha256"],
                         "report_sha256": runner.digest(folder / "comparison.json")}
        parameters[name] = {}
        for arm in ARMS:
            seed_everything(budget["seed"])
            parameters[name][arm] = sum(p.numel() for p in make_head(name, arm, budget).parameters())
    paths = (Path(__file__), BUDGET, ROOT / "src/video_event_highlights/models/temporal_vlad.py",
             context32.WORK / "plan.json", context32.WORK / "summary.json",
             ROOT / "scripts/run_sai_goal_context32.py", ROOT / "scripts/run_sai_goal_matched.py",
             ROOT / "scripts/run_sai_goal_hypotheses.py", ROOT / "scripts/run_sai19.py",
             ROOT / "src/video_event_highlights/training/state.py",
             audio.WORK / "comparison.json", audio.WORK / "assessment-scores.pt")
    plan = {"hypothesis": "H02", "models": list(MODELS), "arms": list(ARMS), "context_seconds": 32,
        "method": "Shared linear projection; separate past/future soft-assignment residual vocabularies; "
                  "intra/global L2 normalization; zero scalar correction added to the trained pooling head",
        "initialization": "Same H01 32s weights and initial logits in both arms; epoch 0 remains eligible",
        "scope": "Compact NetVLAD++-inspired residual adapter; includes additional trainable capacity; "
                 "not a full reproduction or a parameter-matched isolation of pooling",
        "source_paper": "https://arxiv.org/abs/2104.06779", "parameters": parameters,
        "counts": prepared[3], "sources": sources, "environment": parent["environment"],
        "budget": budget, "h01_identity": parent_id, "matched_identity": parent["matched_identity"],
        "cache_policy": "Read existing completed H01 32s caches only; no extraction or source writes",
        "test_used": False,
        "provenance": {path.relative_to(ROOT).as_posix(): runner.digest(path) for path in paths}}
    return prepared, sound, plan


def load_data(prepared, name, index, guard, plan):
    family = context32.family_for(name)
    part = context32.parts_for(prepared, family)[index]
    split = matched.SPLITS[index]
    # Fail before entering any extractor if a distant source block is missing.
    _, jobs = context32.far_plan(part[2], family)
    for i, sides in enumerate(jobs):
        if any(job is not None and job[2] is None for job in sides):
            path = context32.WORK / "cache" / family / split / f"{i:05d}.pt"
            if not path.is_file():
                raise FileNotFoundError(f"Restore the completed H01 source cache: {path}")
    return context32.read_data(prepared, part, prepared[2][index], family, split, 32,
                               context32.ReadOnlyCache(guard), plan["h01_identity"], plan["matched_identity"])


def run_stage(prepared, sound, plan, name, arm, guard, stage_id, folder):
    seed_everything(plan["budget"]["seed"])
    model = make_head(name, arm, plan["budget"]).cuda()
    budget = plan["budget"]
    best = folder / "best.pt"
    if not best.exists():
        train, calibration = load_data(prepared, name, 0, guard, plan), load_data(prepared, name, 1, guard, plan)
        optimizer = torch.optim.Adam(model.parameters(), lr=budget["learning_rate"])
        epoch = context32.fit_warm(model, optimizer, train, calibration, guard, folder, stage_id, budget)
        runner.atomic_bytes(best, runner.tensor_bytes({"identity": stage_id, "epoch": epoch,
                                                       "model": model.state_dict()}))
        del train, calibration, optimizer
    checkpoint = runner.load_tensor(best)
    if checkpoint["identity"] != stage_id:
        raise ValueError("H02 checkpoint identity changed")
    model.load_state_dict(checkpoint["model"], strict=True)
    scores_path = folder / "assessment-scores.pt"
    guard.check(boundary=True)
    if not scores_path.exists():
        data = load_data(prepared, name, 2, guard, plan)
        scores = predict(model, data, budget["head_batch_size"], guard)[2]
        runner.atomic_bytes(scores_path, runner.tensor_bytes({"identity": stage_id, "scores": scores}))
        del data
    saved = runner.load_tensor(scores_path)
    values = saved["scores"]
    if (saved["identity"] != stage_id or values.shape != sound["scores"].shape
            or not torch.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all()):
        raise ValueError("Invalid H02 development scores")
    guard.check(boundary=True)
    result = audio.compare(prepared[0], values.double().numpy(), sound["scores"].numpy(), sound["usable"].numpy()[:, None])
    return {"identity": stage_id, "name": name, "arm": arm, "context_seconds": 32,
        "source": plan["sources"][name], "best_epoch": checkpoint["epoch"],
        "parameters": plan["parameters"][name][arm], "weights_sha256": runner.digest(best),
        "scores_sha256": runner.digest(scores_path), "results": result}


def stage(prepared, sound, plan, name, arm, guard, run_id):
    folder = WORK / name / arm
    folder.mkdir(parents=True, exist_ok=True)
    stage_id = audio.baseline.extractors.identity([run_id, name, arm])
    report_path = folder / "comparison.json"
    if report_path.exists():
        report = runner.read_json(report_path)
        if (report["identity"] != stage_id or report["weights_sha256"] != runner.digest(folder / "best.pt")
                or report["scores_sha256"] != runner.digest(folder / "assessment-scores.pt")):
            raise ValueError("Completed H02 stage changed")
        print(f"Already completed: {report_path}", flush=True)
        return
    runtime_path = folder / "runtime.json"
    runtime = runner.read_json(runtime_path) if runtime_path.exists() else {
        "identity": stage_id, "active_seconds": 0.0, "peak_cuda_allocated_bytes": 0, "attempts": 0}
    if runtime["identity"] != stage_id:
        raise ValueError("H02 stage runtime identity changed")
    print(f"Starting H02 {name}, {arm}", flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    try:
        report = run_stage(prepared, sound, plan, name, arm, guard, stage_id, folder)
    finally:
        runtime["active_seconds"] += time.monotonic() - started
        runtime["attempts"] += 1
        runtime["peak_cuda_allocated_bytes"] = max(runtime["peak_cuda_allocated_bytes"], torch.cuda.max_memory_allocated())
        runner.atomic_json(runtime_path, runtime)
    runner.atomic_json(report_path, {**report, "runtime": runtime})
    print(f"Stage complete: {report_path}", flush=True)


def summary(plan, run_id):
    completed = {}
    for name in MODELS:
        for arm in ARMS:
            path = WORK / name / arm / "comparison.json"
            if path.exists():
                saved = runner.read_json(path)
                if saved["identity"] != audio.baseline.extractors.identity([run_id, name, arm]):
                    raise ValueError("H02 summary includes an incompatible stage")
                completed[f"{name}-{arm}"] = {"report": path.relative_to(ROOT).as_posix(),
                    "sha256": runner.digest(path), "results": saved["results"], "runtime": saved["runtime"]}
    previous = runner.read_json(context32.WORK / "summary.json")
    references = {name: previous["completed"][f"{name}-32s"]["results"] for name in context32.MODELS}
    runner.atomic_json(WORK / "summary.json", {"identity": run_id, "completed": completed,
        "original_32s": references, "parameters": plan["parameters"],
        "all_stages_complete": len(completed) == len(MODELS) * len(ARMS), "test_used": False})


def check(plan):
    for name in MODELS:
        seed_everything(plan["budget"]["seed"])
        control = make_head(name, ARMS[0], plan["budget"]).eval()
        seed_everything(plan["budget"]["seed"])
        candidate = make_head(name, ARMS[1], plan["budget"]).eval()
        shape = (2, 32 if name == "resnet-pooling" else 6, DIMENSIONS[name])
        x, padded = torch.randn(shape), torch.zeros(shape[:2], dtype=torch.bool)
        padded[1, 0] = True
        torch.testing.assert_close(control(x, padded), candidate(x, padded), atol=0, rtol=0)
        candidate(x, padded).sum().backward()
        if not candidate.correction.weight.grad.abs().sum() > 0:
            raise AssertionError("The new correction cannot learn")
        print(f"{name}: identical initial logits, CPU backward; parameters {plan['parameters'][name]}")
    print("H02 CPU check complete. No video extraction or training launched.")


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
    prepared, sound, plan = prepare()
    if args.check:
        check(plan)
        return
    WORK.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        with runner.locked_session(WORK, False):
            runner.frozen_json(WORK / "plan.json", plan)
        print(f"H02 protocol frozen: {WORK / 'plan.json'}")
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the manual H02 experiment")
    environment = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "packages": {name: importlib.metadata.version(name) for name in plan["environment"]["packages"]}}
    if environment != plan["environment"]:
        raise ValueError("Environment differs from the controls")
    with (
        runner.locked_session(ROOT / "runs/sai-goal-test", False),
        runner.locked_session(matched.WORK, False),
        runner.locked_session(context32.WORK, False),
        runner.locked_session(WORK, args.resume),
    ):
        runner.frozen_json(WORK / "plan.json", plan)
        run_id = audio.baseline.extractors.identity(plan)
        guard = runner.Budget(plan["budget"], args.session_minutes, work=WORK, budget_file=BUDGET)
        try:
            for name in (args.model,) if args.model else MODELS:
                for arm in ARMS:
                    guard.check(boundary=True)
                    stage(prepared, sound, plan, name, arm, guard, run_id)
                    summary(plan, run_id)
            print(f"Selected H02 models complete: {WORK / 'summary.json'}", flush=True)
        except runner.StopRun as error:
            print(str(error), flush=True)
        finally:
            guard.close()


if __name__ == "__main__":
    main()
