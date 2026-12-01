"""Paired 224p Goal pilot for central crop versus full-frame letterboxing."""

import argparse
import importlib.metadata
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from prepare_sai_quality_scale import identity
from run_sai_goal_centered import FAMILY, ROOT, extractors, prepare, runner
from run_sai_goal_hypotheses import BUDGET, predict, seed_everything, toml, train_model
from video_event_highlights.data.protocol import normalise_events
from video_event_highlights.evaluation.windows import window_metrics
from video_event_highlights.features.video_models import FrozenVideoExtractor, pack_pathway, subclip_bounds
from video_event_highlights.video.sequential import SequentialWindows

WORK = ROOT / "runs/sai-goal-full-frame"
SEED = 46
EPOCHS = 30


def letterbox(rgb, size, mean, std):
    frames = torch.from_numpy(rgb).permute(0, 3, 1, 2).float() / 255
    height, width = frames.shape[-2:]
    scale = size / max(height, width)
    h, w = max(1, round(height * scale)), max(1, round(width * scale))
    frames = F.interpolate(frames, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
    frames = (frames - frames.new_tensor(mean)[None, :, None, None]) / frames.new_tensor(std)[None, :, None, None]
    top, left = (size - h) // 2, (size - w) // 2
    frames = F.pad(frames, (left, size - w - left, top, size - h - top))
    return frames.permute(1, 0, 2, 3).contiguous()


def sample(part, targets, annotations, counts, goal):
    positives, shots, background = {}, [], []
    for block_id, block in enumerate(part[2]):
        for row_id, row in enumerate(block):
            video = row["video_path"]
            start, end = row["start_ms"], row["end_ms"]
            center = (start + end) / 2
            points = annotations[video]
            key = identity([SEED, video, start, end])
            record = {"block": block_id, "row": row_id, "window": row, "target": targets[video, start, end]}
            if record["target"]:
                point = min(points["goals"], key=lambda value: abs(value - center))
                entry = (abs(point - center), key, record)
                if (video, point) not in positives or entry[:2] < positives[video, point][:2]:
                    positives[video, point] = entry
            elif not row["target"][goal]:
                pool = shots if any(start <= p < end for p in points["shots"]) else background
                pool.append((key, record))
    pools = ([(key, row) for _, key, row in positives.values()], shots, background)
    picked = [item for pool, count in zip(pools, counts, strict=True) for _, item in sorted(pool, key=lambda p: p[0])[:count]]
    if len(picked) != sum(counts) or len({(r["block"], r["row"]) for r in picked}) != len(picked):
        raise ValueError(f"Insufficient distinct matched windows: {[len(pool) for pool in pools]}")
    return picked


def matched_inputs():
    inputs, control, parts, labels, _ = prepare()
    task = toml("task.toml")
    goal = inputs["classes"].index("Goal")
    samples = []
    for split, part, tensor, counts in (("train", parts[0], labels[0], (128, 128, 128)),
                                        ("validation", parts[2], labels[2], (16, 64, 64))):
        rows = [row for block in part[2] for row in block]
        by_video = {row["video_path"]: row["duration_ms"] for row in rows}
        targets = {(row["video_path"], row["start_ms"], row["end_ms"]): int(y)
                   for row, y in zip(rows, tensor[:, 0].tolist(), strict=True)}
        source = inputs["dataset"] / task["dataset"][f"{split}_manifest"]
        annotations = {}
        for item in runner.read_json(source)["data"]:
            video = item["inputs"][0]["path"]
            if video in by_video:
                events, _ = normalise_events(item["events"], by_video[video])
                annotations[video] = {"goals": [e["position_ms"] for e in events if e["head"] == "action" and e["label"] == "Goal"],
                                      "shots": [e["position_ms"] for e in events if e["head"] == "action"
                                                and e["label"] in ("Shots on target", "Shots off target")]}
        samples.append(sample(part, targets, annotations, counts, goal))
    return inputs, control, (parts[0], parts[2]), samples


def full_features(model, dataset, row, config, guard):
    recipe = config[FAMILY]
    path = dataset / row["video_path"]
    if path.stat().st_mtime_ns != row["source_mtime_ns"]:
        raise ValueError(f"Source video changed: {path}")
    intervals = subclip_bounds(row["start_ms"], row["end_ms"], recipe, config["subclips"])
    with SequentialWindows(path, intervals, row["duration_ms"], recipe["frames"]) as decoder:
        result = []
        for clip in decoder:
            guard.check()
            frame = letterbox(clip.frames, recipe["crop"], config["mean"], config["std"])
            result.append(model(pack_pathway(frame, recipe["alpha"]))[0])
    return torch.stack(result)


def paired_cache(inputs, parts, samples, guard, run_id):
    config = toml("video-extractors.toml")
    weights = runner.read_json(ROOT / "configs/video-weights.json")[FAMILY]
    model = None
    panels = []
    for split, part, records in zip(("train", "validation"), parts, samples, strict=True):
        root, name, _, parent_id = part
        base, full = [], []
        for j, item in enumerate(records):
            guard.check(boundary=True)
            block = item["block"]
            saved = runner.load_tensor(root / "cache" / FAMILY / name / f"{block:05d}.pt")
            if saved["identity"] != parent_id or saved["index"] != block:
                raise ValueError("Reference crop cache changed")
            base.append(saved["features"][item["row"]].clone())
            path = WORK / "cache" / split / f"{j:05d}.pt"
            if not path.exists():
                if model is None:
                    model = FrozenVideoExtractor(FAMILY, ROOT / weights["path"], weights["sha256"]).cuda()
                features = full_features(model, inputs["dataset"], item["window"], config, guard)
                guard.cache_write(path, {"identity": run_id, "index": j, "features": features})
                if (j + 1) % 16 == 0 or j + 1 == len(records):
                    print(f"{split} full-frame features {j + 1}/{len(records)}", flush=True)
            saved = runner.load_tensor(path)
            features = saved["features"]
            if (saved["identity"] != run_id or saved["index"] != j or features.shape != base[-1].shape
                    or features.dtype != torch.float32 or not torch.isfinite(features).all()):
                raise ValueError(f"Invalid full-frame cache: {path}")
            full.append(features)
        mask = torch.zeros((len(records), config["subclips"]), dtype=torch.bool)
        labels = torch.tensor([[r["target"]] for r in records], dtype=torch.float32)
        panels.append([(torch.stack(features), mask, labels) for features in (base, full)])
    return panels


def run(prepared, minutes):
    inputs, control, parts, samples = prepared
    runner.torch = torch
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for manual feature extraction")
    env = inputs["parent"]["environment"]
    if env != {"torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
               "packages": {name: importlib.metadata.version(name) for name in env["packages"]}}:
        raise ValueError("CUDA environment differs from the original crop run")
    plan = {"parent": inputs["manifest_sha256"], "crop_control": control["identity"], "samples": samples,
            "environment": env, "code_sha256": runner.digest(Path(__file__)), "budget_sha256": runner.digest(BUDGET)}
    run_id = identity(plan)
    runner.frozen_json(WORK / "plan.json", plan)
    report = WORK / "comparison.json"
    if report.exists():
        print(f"Already completed: {report}")
        return
    guard = runner.Budget(runner.read_json(BUDGET), minutes, work=WORK, budget_file=BUDGET)
    try:
        train, validation = paired_cache(inputs, parts, samples, guard, run_id)
        results = {}
        for arm, training, heldout in zip(("crop", "full_frame"), train, validation, strict=True):
            guard.check(boundary=True)
            seed_everything(42)
            work = WORK / arm
            work.mkdir(exist_ok=True)
            model = extractors.GoalPool(runner.FAMILIES[FAMILY][1], num_outputs=1).cuda()
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            arm_id = identity([run_id, arm])
            epoch = train_model(model, optimizer, training, heldout, 16, EPOCHS, None, guard, work, arm_id)
            _, labels, scores = predict(model, heldout, 16, guard)
            runner.atomic_bytes(work / "validation-scores.pt", runner.tensor_bytes(scores))
            results[arm] = {"epoch": epoch, "scores_sha256": runner.digest(work / "validation-scores.pt"),
                            "metrics": window_metrics(labels, scores, ["Goal"])}
        runner.atomic_json(report, {"identity": run_id, "arms": results})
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
    prepared = matched_inputs()
    if args.check:
        print([(len(rows), sum(r["target"] for r in rows)) for rows in prepared[-1]])
        return
    WORK.mkdir(parents=True, exist_ok=True)
    with runner.locked_session(WORK, args.resume):
        run(prepared, args.session_minutes)


if __name__ == "__main__":
    main()
