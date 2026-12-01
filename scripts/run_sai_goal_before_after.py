"""Train a Goal head that preserves before/after order on frozen SlowFast features."""

import argparse
import importlib.metadata
import math
from pathlib import Path

import torch
from torch import nn

from evaluate_e2e_spot_validation import comparison
from evaluate_quality_scale_postprocessing import score_matrix
from evaluate_quality_threshold_transfer import make_candidates
from run_sai_goal_centered import FAMILY, ROOT, WORK as CONTROL, extractors, prepare, runner
from run_sai_goal_hypotheses import BUDGET, predict, seed_everything, train_model
from video_event_highlights.models.pooling import PoolingHead, temporal_mean

WORK = ROOT / "runs/sai-goal-before-after"


class GoalBeforeAfter(PoolingHead):
    def __init__(self, input_dim):
        super().__init__(input_dim, num_outputs=1)
        self.order = nn.Linear(input_dim, 1, bias=False)
        nn.init.zeros_(self.order.weight)

    def forward(self, features, padded):
        if features.shape[1] != 4:
            raise ValueError("Expected four ordered SlowFast subclips")
        before = temporal_mean(features[:, :2], padded[:, :2])
        after = temporal_mean(features[:, 2:], padded[:, 2:])
        pooled = temporal_mean(features, padded)
        return self.classifier(pooled) + self.order((after - before) / 2)


def control_scores(inputs, counts):
    paths = [CONTROL / name for name in ("calibration-scores.pt", "assessment-scores.pt")]
    report = runner.read_json(CONTROL / "comparison.json")
    if (report["identity"] != extractors.identity(runner.read_json(CONTROL / "plan.json"))
            or report["label_counts"] != counts
            or [runner.digest(p) for p in paths] != report["scores_sha256"]
            or runner.digest(CONTROL / "best.pt") != report["weights_sha256"]):
        raise ValueError("The centered SlowFast control has changed")
    return report, score_matrix(paths[1], inputs["extra_grouped"], ["Goal"])


def run(prepared, minutes):
    inputs, _, parts, labels, counts = prepared
    runner.torch = torch
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the manual experiment")
    env = inputs["parent"]["environment"]
    if env != {"torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
               "packages": {name: importlib.metadata.version(name) for name in env["packages"]}}:
        raise ValueError("CUDA environment differs from the SlowFast control")
    control, baseline = control_scores(inputs, counts)
    plan = {"control": control["identity"], "control_scores_sha256": control["scores_sha256"],
            "parent": inputs["manifest_sha256"], "counts": counts, "environment": env,
            "code_sha256": {p.name: runner.digest(p) for p in (Path(__file__), Path(extractors.__file__),
                              ROOT / "scripts/run_sai_goal_hypotheses.py", ROOT / "scripts/run_sai_goal_centered.py",
                              ROOT / "scripts/evaluate_e2e_spot_validation.py")}, "budget_sha256": runner.digest(BUDGET)}
    run_id = extractors.identity(plan)
    runner.frozen_json(WORK / "plan.json", plan)
    report = WORK / "comparison.json"
    if report.exists():
        if runner.read_json(report)["identity"] != run_id:
            raise ValueError("Saved comparison belongs to a different run")
        print(f"Already completed: {report}")
        return
    budget = {**runner.read_json(ROOT / "configs/budget.json"), **runner.read_json(BUDGET)}
    guard = runner.Budget(budget, minutes, work=WORK, budget_file=BUDGET)
    try:
        guard.check(boundary=True)
        seed_everything(42)
        model = GoalBeforeAfter(runner.FAMILIES[FAMILY][1]).cuda()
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
            raise ValueError("Before/after checkpoint provenance changed")
        model.load_state_dict(checkpoint["model"])
        scores_path = WORK / "assessment-scores.pt"
        guard.check(boundary=True)
        if not scores_path.exists():
            _, _, scores = predict(model, read_split(2), size, guard)
            runner.atomic_bytes(scores_path, runner.tensor_bytes(scores))
        grouped = inputs["extra_grouped"]
        matrices = {"centered_mean": baseline, "before_after": score_matrix(scores_path, grouped, ["Goal"])}
        candidates = {name: make_candidates(grouped, ["Goal"], values, 4000, smooth_radius=2)["Goal"]
                      for name, values in matrices.items()}
        result = comparison(inputs, candidates)
        reference = runner.read_json(CONTROL / "threshold-transfer-lomo.json")["results"]["centered"]["totals"]
        if result["centered_mean"]["totals"] != reference:
            raise ValueError("Baseline results differ from the frozen centered experiment")
        runner.atomic_json(report, {"identity": run_id, "results": result, "best_epoch": checkpoint["epoch"],
                                    "weights_sha256": runner.digest(best), "scores_sha256": runner.digest(scores_path),
                                    "head_parameters": {"centered_mean": runner.FAMILIES[FAMILY][1] + 1,
                                                        "before_after": sum(p.numel() for p in model.parameters())}})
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
    if args.check:
        control_scores(prepared[0], prepared[-1])
        torch.set_num_threads(1)
        x = torch.randn(3, 4, 2304)
        mask = torch.zeros((3, 4), dtype=torch.bool)
        seed_everything(42)
        base = extractors.GoalPool(2304, num_outputs=1)
        seed_everything(42)
        model = GoalBeforeAfter(2304)
        torch.testing.assert_close(base(x, mask), model(x, mask), rtol=0, atol=0)
        assert torch.count_nonzero(model.order.weight) == 0
        print("Frozen caches, control scores and identical initial logits verified")
        return
    WORK.mkdir(parents=True, exist_ok=True)
    with runner.locked_session(WORK, args.resume):
        run(prepared, args.session_minutes)


if __name__ == "__main__":
    main()
