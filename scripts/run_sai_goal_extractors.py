"""Compare one Goal output for three frozen backbones on matched windows."""

import argparse
import importlib.metadata
import math
from pathlib import Path

import torch

from evaluate_quality_threshold_transfer import BUDGETS, evaluate, fit, make_candidates, operating_points
from evaluate_sai19_validation_postprocessing import summarize
from run_sai_goal_hypotheses import ROOT, identity, load_inputs, predict, runner, seed_everything, train_model
from video_event_highlights.models.pooling import PoolingHead, temporal_mean

WORK = ROOT / "runs/sai-goal-extractors"
BUDGET = ROOT / "configs/goal-extractors-budget.json"


class GoalPool(PoolingHead):
    def forward(self, features, padded):
        return super().forward(temporal_mean(features, padded))


def report(inputs, calibration, assessment):
    first, second = [make_candidates(group, ["Goal"], scores.double().numpy(), 4000, smooth_radius=2)["Goal"]
                     for group, scores in ((inputs["grouped"], calibration), (inputs["extra_grouped"], assessment))]
    thresholds = fit(first, inputs["truth"]["Goal"], 2)
    truth = inputs["extra_truth"]["Goal"]
    match_by_video = {video: rows[0]["match_id"] for video, rows in inputs["extra_grouped"].items()}
    metrics = summarize({"Goal": second}, {"Goal": truth}, {"Goal": thresholds["max_f1"]},
                        inputs["deltas"], match_by_video)
    points = list(operating_points(second, truth))
    support = sum(map(len, truth.values()))
    count = len(set(match_by_video.values()))
    caps = {}
    for limit in BUDGETS:
        _, tp, fp = max((p for p in points if p[2] <= limit * count), key=lambda p: (p[1], -p[2], p[0]))
        caps[str(limit)] = {"tp": tp, "fp": fp, "fn": support - tp}
    return {"local_tight_ap": metrics["local_tight_average_map"], "assessment_fp_caps_descriptive": caps,
            "policies": {name: {"threshold": threshold, **evaluate(second, truth, threshold)}
                         for name, threshold in thresholds.items()}}


def check_caches(inputs, family):
    base, _, calibration, assessment = inputs["caches"]
    parts = [base, calibration] + ([assessment] if family == "resnet18" else [])
    for root, split, blocks, _ in parts:
        for i in range(len(blocks)):
            path = root / "cache" / family / split / f"{i:05d}.pt"
            if not path.is_file():
                raise FileNotFoundError(path)


def read_features(part, family, guard):
    root, split, blocks, expected = part
    count = sum(map(len, blocks))
    features = torch.empty((count, *runner.FAMILIES[family]), dtype=torch.float32)
    masks = torch.empty(features.shape[:2], dtype=torch.bool)
    offset = 0
    for i, block in enumerate(blocks):
        guard.check(boundary=True)
        path = root / "cache" / family / split / f"{i:05d}.pt"
        saved = runner.load_tensor(path)
        x, mask = saved["features"], saved["padded"]
        end = offset + len(block)
        if (saved["identity"] != expected or saved["index"] != i or x.shape != features[offset:end].shape
                or mask.shape != masks[offset:end].shape or x.dtype != features.dtype or mask.dtype != masks.dtype
                or not torch.isfinite(x).all()):
            raise ValueError(f"Invalid frozen cache block: {path}")
        features[offset:end].copy_(x)
        masks[offset:end].copy_(mask)
        offset = end
    return features, masks, torch.tensor([row["target"] for block in blocks for row in block], dtype=torch.float32)


def run(inputs, family, work, minutes):
    runner.torch = torch
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for manual inference and training")
    environment = inputs["parent"]["environment"]
    if environment != {"torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
                       "packages": {name: importlib.metadata.version(name) for name in environment["packages"]}}:
        raise ValueError("CUDA environment differs from the frozen comparison")
    manifest = ROOT / "runs/sai-quality-composition/composition-plan.json"
    code = [Path(__file__), ROOT / "scripts/run_sai_goal_hypotheses.py",
            ROOT / "scripts/evaluate_quality_threshold_transfer.py"]
    plan = {"family": family, "parent": runner.digest(manifest), "budget_sha256": runner.digest(BUDGET),
            "environment": environment, "code": {p.name: runner.digest(p) for p in code}}
    run_id = identity(plan)
    runner.frozen_json(work / "plan.json", plan)
    result = work / "comparison.json"
    if result.exists():
        if runner.read_json(result)["identity"] != run_id:
            raise ValueError("Saved report provenance changed")
        print(f"Already completed: {result}")
        return
    budget = {**runner.read_json(ROOT / "configs/budget.json"), **runner.read_json(BUDGET)}
    guard = runner.Budget(budget, minutes, work=work, budget_file=BUDGET)
    try:
        guard.check(boundary=True)
        seed_everything(42)
        model = GoalPool(runner.FAMILIES[family][1], num_outputs=1).cuda()
        goal = inputs["classes"].index("Goal")
        train_part, _, valid_part, assessment_part = inputs["caches"]

        def goal_targets(data):
            x, mask, y = data
            return x, mask, y[:, goal:goal + 1]

        size = budget["head_batch_size"]
        best = work / "best.pt"
        if not best.exists():
            train = goal_targets(read_features(train_part, family, guard))
            valid = goal_targets(read_features(valid_part, family, guard))
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            epoch = train_model(model, optimizer, train, valid, size, budget["max_epochs"], budget["patience"],
                                guard, work, run_id)
            runner.atomic_bytes(best, runner.tensor_bytes({"identity": run_id, "model": model.state_dict(), "epoch": epoch}))
            del train, valid, optimizer
        checkpoint = runner.load_tensor(best)
        if checkpoint["identity"] != run_id:
            raise ValueError("Checkpoint provenance changed")
        model.load_state_dict(checkpoint["model"])
        if not (work / "calibration-scores.pt").exists():
            valid = goal_targets(read_features(valid_part, family, guard))
            _, _, scores = predict(model, valid, size, guard)
            runner.atomic_bytes(work / "calibration-scores.pt", runner.tensor_bytes(scores))
            del valid
        guard.check(boundary=True)
        if not (work / "assessment-scores.pt").exists():
            if family == "resnet18":
                assessment = read_features(assessment_part, family, guard)
            else:
                assessment = runner.cache_split(family, inputs["dataset"], "assessment", assessment_part[2],
                                                guard, run_id, work=work)
            _, _, scores = predict(model, goal_targets(assessment), size, guard)
            runner.atomic_bytes(work / "assessment-scores.pt", runner.tensor_bytes(scores))
            del assessment
        scores_paths = [work / name for name in ("calibration-scores.pt", "assessment-scores.pt")]
        runner.atomic_json(result, {"identity": run_id, "family": family, "best_epoch": checkpoint["epoch"],
                                   "weights_sha256": runner.digest(best), "scores_sha256": [runner.digest(p) for p in scores_paths],
                                   "goal": report(inputs, *(runner.load_tensor(p) for p in scores_paths))})
        print(f"Stage complete: {result}", flush=True)
    except runner.StopRun as error:
        print(str(error), flush=True)
    finally:
        guard.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=runner.FAMILIES, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true")
    action.add_argument("--resume", action="store_true")
    parser.add_argument("--session-minutes", type=float)
    args = parser.parse_args()
    inputs = load_inputs("goal-negatives")
    check_caches(inputs, args.family)
    if args.check:
        print(f"Frozen {args.family} parent caches verified")
        return
    if args.session_minutes is None or not math.isfinite(args.session_minutes) or args.session_minutes <= 0:
        parser.error("Specify positive --session-minutes")
    work = WORK / args.family
    work.mkdir(parents=True, exist_ok=True)
    with runner.locked_session(WORK, False), runner.locked_session(work, args.resume):
        run(inputs, args.family, work, args.session_minutes)


if __name__ == "__main__":
    main()
