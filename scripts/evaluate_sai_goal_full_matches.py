"""Compare frozen and adapted Goal checkpoints on eight full validation matches."""

import argparse
import math
from pathlib import Path

import torch

from evaluate_quality_threshold_transfer import BUDGETS, evaluate, fit, make_candidates, operating_points
from evaluate_sai19_validation_postprocessing import summarize
from run_sai_goal_hypotheses import BUDGET, ROOT, WORK, GoalFromVideo, TemporalTransformer, load_inputs, runner, toml
from prepare_sai_quality_scale import identity
from video_event_highlights.features.resnet import FrozenResNet18
from video_event_highlights.inference.reuse import ResNetFrameReuse
from video_event_highlights.video.sequential import SequentialWindows

OUTPUT = WORK / "full-validation"
ARMS = ("frozen-control", "adapt-layer4")


def checkpoints():
    plans, paths = [], []
    for name in ARMS:
        work = WORK / name
        path = work / "best.pt"
        report = runner.read_json(work / "comparison.json")
        plan = runner.read_json(work / "plan.json")
        if (report["epoch"] != 3 or report["weights_sha256"] != runner.digest(path)
                or report["identity"] != identity(plan)):
            raise ValueError(f"Checkpoint provenance mismatch: {name}")
        plans.append(plan)
        paths.append(path)
    if {**plans[0], "stage": ARMS[1]} != plans[1]:
        raise ValueError("The two checkpoints do not come from the same paired pilot")
    return paths, plans[0]["environment"]


def make_models(paths, device):
    weights = runner.read_json(ROOT / "configs/resnet18-weights.json")
    models = []
    for path in paths:
        backbone = FrozenResNet18(ROOT / weights["path"], weights["sha256"]).backbone
        head = TemporalTransformer(**{**toml("runs/transformer-pilot.toml")["model"], "outputs": 1})
        model = GoalFromVideo(backbone, head, False)
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"])
        models.append(model.eval().to(device))
    return models


def shared_features(models):
    first, second = (model.backbone for model in models)
    common = ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3")
    for name in common:
        a, b = getattr(first, name).state_dict(), getattr(second, name).state_dict()
        if a.keys() != b.keys() or not all(torch.equal(a[k], b[k]) for k in a):
            raise ValueError(f"Backbone prefixes differ at {name}")
    device = next(first.parameters()).device

    def extract(frames, size):
        outputs = []
        for x in frames.split(size):
            x = x.to(device)
            for name in common:
                x = getattr(first, name)(x)
            outputs.append(torch.stack([torch.flatten(net.avgpool(net.layer4(x)), 1)
                                        for net in (first, second)], dim=1).cpu())
        return torch.cat(outputs)

    return extract


@torch.inference_mode()
def score_video(dataset, rows, models, extract, config, guard):
    path = dataset / rows[0]["video_path"]
    if path.stat().st_mtime_ns != rows[0]["source_mtime_ns"]:
        raise ValueError(f"Source video changed: {path}")
    reuse = ResNetFrameReuse(extract, config, 8)
    intervals = [(r["start_ms"], r["end_ms"]) for r in rows]
    device = next(models[0].parameters()).device
    parts, features, padded = [], [], []
    with SequentialWindows(path, intervals, rows[0]["duration_ms"], config["frames"],
                           config["decoder_max_timestamp_error_ms"], config["decoder_threads"]) as decoder:
        for i, clip in enumerate(decoder, 1):
            guard.check()
            features.append(reuse(clip))
            padded.append(clip.padded)
            if len(features) == 16 or i == len(rows):
                x = torch.stack(features).to(device)
                mask = torch.tensor(padded, dtype=torch.bool, device=device)
                parts.append(torch.cat([model.head(x[:, :, k], mask).sigmoid()
                                        for k, model in enumerate(models)], dim=1).cpu())
                features.clear()
                padded.clear()
    return torch.cat(parts)


def compare(inputs, calibration, assessment):
    truth = inputs["extra_truth"]["Goal"]
    match_by_video = {video: rows[0]["match_id"] for video, rows in inputs["extra_grouped"].items()}
    result = {}
    for i, arm in enumerate(ARMS):
        first, second = [make_candidates(group, ["Goal"], scores[:, i:i + 1].double().numpy(),
                                         4000, smooth_radius=2)["Goal"] for group, scores in
                         ((inputs["grouped"], calibration), (inputs["extra_grouped"], assessment))]
        thresholds = fit(first, inputs["truth"]["Goal"], 2)
        metrics = summarize({"Goal": second}, {"Goal": truth}, {"Goal": thresholds["max_f1"]},
                            inputs["deltas"], match_by_video)
        points = list(operating_points(second, truth))
        support = sum(map(len, truth.values()))
        count = len(set(match_by_video.values()))
        fixed_fp = {}
        for limit in BUDGETS:
            _, tp, fp = max((p for p in points if p[2] <= limit * count), key=lambda p: (p[1], -p[2], p[0]))
            fixed_fp[str(limit)] = {"tp": tp, "fp": fp, "fn": support - tp}
        result[arm] = {"local_tight_ap": metrics["local_tight_average_map"],
                       "descriptive_assessment_fp_caps": fixed_fp,
                       "policies": {name: {"threshold": value, **evaluate(second, truth, value)}
                                    for name, value in thresholds.items()}}
    return result


def run(inputs, paths, environment, minutes):
    import importlib.metadata

    runner.torch = torch
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for full-match inference")
    if environment != {"torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
                       "packages": {name: importlib.metadata.version(name) for name in environment["packages"]}}:
        raise ValueError("CUDA environment differs from the paired pilot")
    plan = {"parent": inputs["manifest_sha256"], "weights_sha256": [runner.digest(p) for p in paths],
            "budget_sha256": runner.digest(BUDGET), "environment": environment,
            "script_sha256": runner.digest(Path(__file__))}
    run_id = identity(plan)
    runner.frozen_json(OUTPUT / "plan.json", plan)
    report = OUTPUT / "comparison.json"
    if report.exists():
        print(f"Already completed: {report}")
        return
    guard = runner.Budget(runner.read_json(BUDGET), minutes, work=OUTPUT, budget_file=BUDGET)
    try:
        guard.check(boundary=True)
        models = make_models(paths, "cuda")
        extract = shared_features(models)
        config = toml("resnet18-input.toml")
        panels = []
        for split, grouped in (("calibration", inputs["grouped"]), ("assessment", inputs["extra_grouped"])):
            parts = []
            for i, (video, rows) in enumerate(grouped.items()):
                guard.check(boundary=True)
                cache = OUTPUT / "cache" / split / f"{i:02d}.pt"
                if not cache.exists():
                    scores = score_video(inputs["dataset"], rows, models, extract, config, guard)
                    guard.cache_write(cache, {"identity": run_id, "video": video, "scores": scores})
                    print(f"{split} half {i + 1}/{len(grouped)} complete", flush=True)
                saved = runner.load_tensor(cache)
                scores = saved["scores"]
                if (saved["identity"] != run_id or saved["video"] != video or scores.shape != (len(rows), 2)
                        or not torch.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any()):
                    raise ValueError(f"Invalid saved half: {cache}")
                parts.append(scores)
            panels.append(torch.cat(parts))
        guard.check(boundary=True)
        runner.atomic_json(report, {"identity": run_id, "arms": compare(inputs, *panels)})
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
    inputs = load_inputs("goal-negatives")
    paths, env = checkpoints()
    if args.check:
        torch.set_num_threads(1)
        models = make_models(paths, "cpu")
        extract = shared_features(models)
        with torch.inference_mode():
            frames = torch.rand(2, 3, 64, 64)
            expected = torch.stack([model.backbone(frames) for model in models], dim=1)
            torch.testing.assert_close(extract(frames, 8), expected)
        print("Both checkpoints and shared feature extraction verified on CPU")
        return
    if args.session_minutes is None or not math.isfinite(args.session_minutes) or args.session_minutes <= 0:
        parser.error("Specify positive --session-minutes")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with runner.locked_session(WORK, False), runner.locked_session(OUTPUT, args.resume):
        run(inputs, paths, env, args.session_minutes)


if __name__ == "__main__":
    main()
