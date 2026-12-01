"""Compare center-aligned Goal labels against the frozen SlowFast control."""

import argparse
import importlib.metadata
import math
from pathlib import Path

import torch

import run_sai_goal_extractors as extractors
from run_sai_goal_hypotheses import BUDGET, predict, seed_everything, toml, train_model
from video_event_highlights.data.protocol import normalise_events

runner = extractors.runner
ROOT = extractors.ROOT
FAMILY = "slowfast_r50"
CONTROL = extractors.WORK / FAMILY
WORK = ROOT / "runs/sai-goal-centered"
RADIUS = 2500


def centered_labels(blocks, truth, goal):
    labels = []
    for block in blocks:
        for row in block:
            points = truth.get(row["video_path"], [])
            start, end = row["start_ms"], row["end_ms"]
            inside = [p for p in points if start <= p < end]
            if bool(inside) != bool(row["target"][goal]):
                raise ValueError(f"Original Goal label differs from source: {row['video_path']} at {start}")
            center = (start + end) / 2
            labels.append([int(any(abs(p - center) <= RADIUS for p in inside))])
    return torch.tensor(labels, dtype=torch.float32)


def prepare():
    inputs = extractors.load_inputs("goal-negatives")
    extractors.check_caches(inputs, FAMILY)
    control = runner.read_json(CONTROL / "comparison.json")
    if (control["identity"] != extractors.identity(runner.read_json(CONTROL / "plan.json"))
            or runner.digest(CONTROL / "best.pt") != control["weights_sha256"]
            or [runner.digest(CONTROL / p) for p in ("calibration-scores.pt", "assessment-scores.pt")]
            != control["scores_sha256"]):
        raise ValueError("SlowFast control artifacts changed")
    train, _, calibration, additional = inputs["caches"]
    assessment = (CONTROL, "assessment", additional[2], control["identity"])
    for i in range(len(assessment[2])):
        if not (CONTROL / "cache" / FAMILY / "assessment" / f"{i:05d}.pt").is_file():
            raise FileNotFoundError(f"Missing SlowFast assessment cache block {i}")
    goal = inputs["classes"].index("Goal")
    duration = {r["video_path"]: r["duration_ms"] for block in train[2] for r in block}
    path = inputs["dataset"] / toml("task.toml")["dataset"]["train_manifest"]
    truth = {}
    for item in runner.read_json(path)["data"]:
        video = item["inputs"][0]["path"]
        if video in duration:
            events, _ = normalise_events(item["events"], duration[video])
            truth[video] = [e["position_ms"] for e in events if e["head"] == "action" and e["label"] == "Goal"]
    if truth.keys() != duration.keys():
        raise ValueError("Missing training annotations")
    parts = (train, calibration, assessment)
    labels = [centered_labels(part[2], annotations, goal) for part, annotations in
              zip(parts, (truth, inputs["truth"]["Goal"], inputs["extra_truth"]["Goal"]), strict=True)]
    counts = [{"windows": len(y), "original_positive": sum(r["target"][goal] for b in part[2] for r in b),
               "centered_positive": int(y.sum())} for part, y in zip(parts, labels, strict=True)]
    if any(row["centered_positive"] == 0 for row in counts):
        raise ValueError("Centered targets lack positives")
    return inputs, control, parts, labels, counts


def run(prepared, minutes):
    inputs, control, parts, labels, counts = prepared
    runner.torch = torch
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the manual experiment")
    env = inputs["parent"]["environment"]
    if env != {"torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
               "packages": {name: importlib.metadata.version(name) for name in env["packages"]}}:
        raise ValueError("CUDA environment differs from the SlowFast control")
    plan = {"control": control["identity"], "parent": inputs["manifest_sha256"], "radius_ms": RADIUS,
            "counts": counts, "budget_sha256": runner.digest(BUDGET), "environment": env,
            "code_sha256": [runner.digest(p) for p in (Path(__file__), Path(extractors.__file__),
                              ROOT / "scripts/run_sai_goal_hypotheses.py")]}
    run_id = extractors.identity(plan)
    runner.frozen_json(WORK / "plan.json", plan)
    report = WORK / "comparison.json"
    if report.exists():
        print(f"Already completed: {report}")
        return
    budget = {**runner.read_json(ROOT / "configs/budget.json"), **runner.read_json(BUDGET)}
    guard = runner.Budget(budget, minutes, work=WORK, budget_file=BUDGET)
    try:
        guard.check(boundary=True)
        seed_everything(42)
        model = extractors.GoalPool(runner.FAMILIES[FAMILY][1], num_outputs=1).cuda()
        size = budget["head_batch_size"]

        def read_split(i):
            x, mask, _ = extractors.read_features(parts[i], FAMILY, guard)
            return x, mask, labels[i]

        best = WORK / "best.pt"
        if not best.exists():
            train, valid = read_split(0), read_split(1)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            epoch = train_model(model, optimizer, train, valid, size, budget["max_epochs"], budget["patience"],
                                guard, WORK, run_id)
            runner.atomic_bytes(best, runner.tensor_bytes({"identity": run_id, "epoch": epoch, "model": model.state_dict()}))
            del train, valid, optimizer
        checkpoint = runner.load_tensor(best)
        if checkpoint["identity"] != run_id:
            raise ValueError("Centered checkpoint provenance changed")
        model.load_state_dict(checkpoint["model"])
        scores_paths = [WORK / p for p in ("calibration-scores.pt", "assessment-scores.pt")]
        for i, path in enumerate(scores_paths, 1):
            guard.check(boundary=True)
            if not path.exists():
                _, _, scores = predict(model, read_split(i), size, guard)
                runner.atomic_bytes(path, runner.tensor_bytes(scores))
        runner.atomic_json(report, {"identity": run_id, "best_epoch": checkpoint["epoch"], "label_counts": counts,
                           "weights_sha256": runner.digest(best), "scores_sha256": [runner.digest(p) for p in scores_paths],
                           "original": control["goal"], "centered": extractors.report(
                               inputs, *(runner.load_tensor(p) for p in scores_paths))})
        print(f"Stage complete: {report}", flush=True)
    except runner.StopRun as error:
        print(str(error), flush=True)
    finally:
        guard.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true")
    action.add_argument("--resume", action="store_true")
    parser.add_argument("--session-minutes", type=float)
    args = parser.parse_args()
    if not args.check and (args.session_minutes is None or not math.isfinite(args.session_minutes) or args.session_minutes <= 0):
        parser.error("Specify positive --session-minutes")
    prepared = prepare()
    print(dict(zip(("train", "calibration", "assessment"), prepared[-1])), flush=True)
    if not args.check:
        WORK.mkdir(parents=True, exist_ok=True)
        with runner.locked_session(WORK, args.resume):
            run(prepared, args.session_minutes)


if __name__ == "__main__":
    main()
