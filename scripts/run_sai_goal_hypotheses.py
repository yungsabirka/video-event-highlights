"""Run the goal-only head or a paired last-block adaptation pilot on validation."""

import argparse
import importlib.metadata
import math
from pathlib import Path
import tomllib

import torch
from torch import nn

from evaluate_quality_scale_postprocessing import score_matrix
from evaluate_quality_threshold_transfer import evaluate, fit, make_candidates
from prepare_sai_quality_scale import ROOT, WORK as SCALE, identity
from run_sai_quality_composition import HEAD, cache_path, load_inputs, read_cache, runner
from video_event_highlights.data.clips import transform_frames
from video_event_highlights.data.protocol import normalise_events
from video_event_highlights.evaluation.windows import window_metrics
from video_event_highlights.features.resnet import FrozenResNet18
from video_event_highlights.models.temporal_transformer import TemporalTransformer
from video_event_highlights.training.state import restore_rng, rng_state, seed_everything
from video_event_highlights.video.sequential import SequentialWindows

WORK = ROOT / "runs/sai-goal-hypotheses"
BUDGET = ROOT / "configs/goal-hypotheses-budget.json"
STAGES = ("goal-only", "frozen-control", "adapt-layer4")


def toml(name):
    return tomllib.loads((ROOT / "configs" / name).read_text(encoding="utf-8"))


class GoalFromVideo(nn.Module):
    def __init__(self, backbone, head, adapt):
        super().__init__()
        self.backbone = backbone
        self.backbone.eval().requires_grad_(False)
        self.backbone.layer4.requires_grad_(adapt)
        self.head = head

    def train(self, mode=True):
        self.training = mode
        self.head.train(mode)
        self.backbone.eval()
        return self

    def forward(self, frames, mask):
        batch, steps = frames.shape[:2]
        embeddings = self.backbone(frames.flatten(0, 1)).reshape(batch, steps, -1)
        return self.head(embeddings, mask)


def batches(data, order, size):
    if len(data) == 3:
        for indices in order.split(size):
            yield tuple(part[indices] for part in data)
    else:
        dataset, rows, config, goal = data
        for indices in order.split(size):
            clips, masks, targets = [], [], []
            for i in indices.tolist():
                row = rows[i]
                path = dataset / row["video_path"]
                if path.stat().st_mtime_ns != row["source_mtime_ns"]:
                    raise ValueError(f"Source video changed: {path}")
                with SequentialWindows(path, [(row["start_ms"], row["end_ms"])], row["duration_ms"],
                                       config["frames"], config["decoder_max_timestamp_error_ms"],
                                       config["decoder_threads"]) as decoder:
                    (clip,) = decoder
                clips.append(transform_frames(clip.frames, config))
                masks.append(clip.padded)
                targets.append([row["target"][goal]])
            yield torch.stack(clips), torch.tensor(masks, dtype=torch.bool), torch.tensor(targets, dtype=torch.float32)


def count(data):
    return len(data[2]) if len(data) == 3 else len(data[1])


@torch.inference_mode()
def predict(model, data, size, guard):
    model.eval()
    labels, logits = [], []
    for x, mask, y in batches(data, torch.arange(count(data)), size):
        guard.check()
        logits.append(model(x.cuda(), mask.cuda()).cpu())
        labels.append(y)
    y, logit = torch.cat(labels), torch.cat(logits)
    loss = float(nn.functional.binary_cross_entropy_with_logits(logit, y))
    if not math.isfinite(loss):
        raise ValueError("Nonfinite validation loss")
    return loss, y, logit.sigmoid()


def train_model(model, optimizer, train, valid, size, epochs, patience, guard, work, run_id):
    path = work / "last.pt"
    state = {"epoch": 0, "history": [], "best_loss": math.inf, "best_epoch": 0}
    if path.exists():
        state = runner.load_tensor(path)
        if state["identity"] != run_id:
            raise ValueError("Checkpoint provenance changed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"])
    while state["epoch"] < epochs and (patience is None or state["epoch"] - state["best_epoch"] < patience):
        guard.check(boundary=True)
        epoch = state["epoch"] + 1
        order = torch.randperm(count(train), generator=torch.Generator().manual_seed(42 + epoch))
        model.train()
        for x, mask, y in batches(train, order, size):
            guard.check()
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(model(x.cuda(), mask.cuda()), y.cuda())
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
        val_loss = predict(model, valid, size, guard)[0] if patience is not None else None
        state["history"].append(val_loss)
        if val_loss is not None and val_loss < state["best_loss"]:
            state.update(best_loss=val_loss, best_epoch=epoch,
                         best={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        state.update(epoch=epoch, identity=run_id, model=model.state_dict(), optimizer=optimizer.state_dict(), rng=rng_state())
        runner.atomic_bytes(path, runner.tensor_bytes(state))
        print(f"Epoch {epoch} complete" + (f", validation BCE {val_loss:.6f}" if val_loss is not None else ""), flush=True)
    guard.check(boundary=True)
    if patience is not None:
        model.load_state_dict(state["best"])
    return state["best_epoch"] if patience is not None else state["epoch"]


def adaptation_rows(inputs):
    task = toml("task.toml")
    dataset = inputs["dataset"]
    goal = inputs["classes"].index("Goal")
    scale = runner.read_json(SCALE / "scale-plan.json")
    path = dataset / task["dataset"]["train_manifest"]
    if runner.digest(path) != scale["source_sha256"][path.relative_to(ROOT).as_posix()]:
        raise ValueError("Train labels changed")
    train = [row for _, _, blocks, _ in inputs["caches"][:2] for block in blocks for row in block]
    durations = {row["video_path"]: row["duration_ms"] for row in train}
    truths = {}
    for item in runner.read_json(path)["data"]:
        video = item["inputs"][0]["path"]
        if video in durations:
            events, _ = normalise_events(item["events"], durations[video])
            truths[video] = sorted({e["position_ms"] for e in events if e["head"] == "action" and e["label"] == "Goal"})

    def sample(rows, events, positive_count, negative_count):
        grouped = {}
        for row in rows:
            grouped.setdefault(row["video_path"], []).append(row)
        selected = []
        for video, points in events.items():
            for point in points:
                candidates = [r for r in grouped[video] if r["start_ms"] <= point < r["end_ms"]]
                if candidates:
                    selected.append(min(candidates, key=lambda r: abs(r["start_ms"] + r["end_ms"] - 2 * point)))
        key = lambda r: identity([45, r["video_path"], r["start_ms"], r["end_ms"]])
        positives = sorted({key(r): r for r in selected}.values(), key=key)[:positive_count]
        negatives = sorted((r for r in rows if not r["target"][goal] and any(r["target"])), key=key)[:negative_count]
        if len(positives) != positive_count or len(negatives) != negative_count:
            raise ValueError("Goal adaptation sample has insufficient class support")
        return positives + negatives

    train_rows = sample(train, truths, 128, 384)
    assess = [row for rows in inputs["extra_grouped"].values() for row in rows]
    assess_rows = sample(assess, inputs["extra_truth"]["Goal"], 16, 128)
    return train_rows, assess_rows


def goal_report(inputs, original, additional):
    result = {}
    goal = inputs["classes"].index("Goal")
    for label, first, second in (("four_outputs", SCALE / "heads" / HEAD / "valid-scores.pt",
                                  SCALE / "additional-valid-8192-scores.pt"), ("goal_only", original, additional)):
        matrices = []
        for path, grouped in ((first, inputs["grouped"]), (second, inputs["extra_grouped"])):
            matrix = score_matrix(path, grouped, inputs["classes"] if label == "four_outputs" else ["Goal"])
            matrices.append(matrix[:, goal:goal + 1] if label == "four_outputs" else matrix)
        candidates = [make_candidates(group, ["Goal"], matrix, 4000, smooth_radius=2)["Goal"]
                      for group, matrix in zip((inputs["grouped"], inputs["extra_grouped"]), matrices)]
        thresholds = fit(candidates[0], inputs["truth"]["Goal"], 2)
        result[label] = {"scores_sha256": [runner.digest(p) for p in (first, second)],
                         "policies": {name: {"threshold": threshold,
                                             **evaluate(candidates[1], inputs["extra_truth"]["Goal"], threshold)}
                                      for name, threshold in thresholds.items()}}
    return result


def run(stage, inputs, work, session_minutes):
    runner.torch = torch
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the manual experiment")
    environment = inputs["parent"]["environment"]
    if environment != {"torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
                       "packages": {name: importlib.metadata.version(name) for name in environment["packages"]}}:
        raise ValueError("CUDA environment differs from the 8192-window control")
    goal_only = stage == "goal-only"
    warm = WORK / "goal-only" / "best.pt"
    sample = adaptation_rows(inputs) if not goal_only else None
    code = [Path(__file__), ROOT / "scripts/run_sai_quality_composition.py",
            ROOT / "scripts/evaluate_quality_threshold_transfer.py", ROOT / "scripts/evaluate_quality_scale_postprocessing.py",
            ROOT / "scripts/evaluate_sai19_validation_postprocessing.py"]
    plan = {"stage": stage, "parent": inputs["manifest_sha256"], "environment": environment,
            "budget_sha256": runner.digest(BUDGET), "warm_sha256": runner.digest(warm) if not goal_only else None,
            "sample": sample, "code_sha256": {p.name: runner.digest(p) for p in code}}
    runner.frozen_json(work / "plan.json", plan)
    run_id = identity(plan)
    if (work / "comparison.json").exists():
        print(f"Already completed: {work / 'comparison.json'}")
        return
    budget = {**runner.read_json(ROOT / "configs/budget.json"), **runner.read_json(BUDGET)}
    guard = runner.Budget(budget, session_minutes, work=work, budget_file=BUDGET)
    try:
        guard.check(boundary=True)
        seed_everything(42)
        head = TemporalTransformer(**{**toml("runs/transformer-pilot.toml")["model"], "outputs": 1}).cuda()
        goal = inputs["classes"].index("Goal")
        if goal_only:
            def cached(parts):
                x, mask, y = read_cache(parts, len(inputs["classes"]), guard)
                return x, mask, y[:, goal:goal + 1]

            train = cached(inputs["caches"][:2])
            valid = cached(inputs["caches"][2:3])
            model = head
            optimizer = torch.optim.Adam(head.parameters(), lr=0.001)
            size, epochs, patience = budget["head_batch_size"], budget["max_epochs"], budget["patience"]
        else:
            head.load_state_dict(runner.load_tensor(warm)["model"])
            weights = runner.read_json(ROOT / "configs/resnet18-weights.json")
            backbone = FrozenResNet18(ROOT / weights["path"], weights["sha256"]).backbone.cuda()
            adapt = stage == "adapt-layer4"
            model = GoalFromVideo(backbone, head, adapt)
            groups = [{"params": head.parameters(), "lr": 0.0001}]
            if adapt:
                groups.append({"params": backbone.layer4.parameters(), "lr": 0.00001})
            optimizer = torch.optim.Adam(groups)
            config = toml("resnet18-input.toml")
            train, valid = ((inputs["dataset"], rows, config, goal) for rows in sample)
            size, epochs, patience = 2, 3, None
        epoch = train_model(model, optimizer, train, valid, size, epochs, patience, guard, work, run_id)
        runner.atomic_bytes(work / "best.pt", runner.tensor_bytes({"identity": run_id, "epoch": epoch,
                                                                    "model": model.state_dict()}))
        del train
        _, y, scores = predict(model, valid, size, guard)
        runner.atomic_bytes(work / "valid-scores.pt", runner.tensor_bytes(scores))
        result = {"identity": run_id, "epoch": epoch, "weights_sha256": runner.digest(work / "best.pt"),
                  "valid_scores_sha256": runner.digest(work / "valid-scores.pt"),
                  "window_metrics": window_metrics(y, scores, ["Goal"])}
        if goal_only:
            del valid
            _, _, additional = predict(model, cached(inputs["caches"][3:4]), size, guard)
            additional_path = work / "additional-valid-scores.pt"
            runner.atomic_bytes(additional_path, runner.tensor_bytes(additional))
            result["event_comparison"] = goal_report(inputs, work / "valid-scores.pt", additional_path)
        runner.atomic_json(work / "comparison.json", result)
        print(f"Stage complete: {work / 'comparison.json'}", flush=True)
    except runner.StopRun as error:
        print(str(error), flush=True)
    finally:
        guard.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--resume", action="store_true")
    action.add_argument("--check", action="store_true")
    parser.add_argument("--session-minutes", type=float)
    args = parser.parse_args()
    inputs = load_inputs("goal-negatives")  # Validates and exposes the unchanged parent caches.
    if args.check:
        if args.stage != "goal-only":
            torch.set_num_threads(1)
            train, valid = adaptation_rows(inputs)
            print(f"Frozen sample: {len(train)} training and {len(valid)} validation windows")
        else:
            for root, split, blocks, _ in inputs["caches"]:
                for i in range(len(blocks)):
                    path = cache_path(root, split, i)
                    if not path.is_file():
                        raise FileNotFoundError(path)
            print("Frozen 8192-window control, original validation and six-match assessment verified")
        return
    if args.session_minutes is None or not math.isfinite(args.session_minutes) or args.session_minutes <= 0:
        parser.error("Specify positive --session-minutes")
    if args.stage != "goal-only" and not (WORK / "goal-only" / "comparison.json").is_file():
        parser.error("Complete goal-only first")
    work = WORK / args.stage
    work.mkdir(parents=True, exist_ok=True)
    with runner.locked_session(WORK, False), runner.locked_session(work, args.resume):
        run(args.stage, inputs, work, args.session_minutes)


if __name__ == "__main__":
    main()
