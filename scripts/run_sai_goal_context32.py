"""H01: paired continuation with sparse 16- and 32-second context on frozen features."""

import argparse
import importlib.metadata
import math
from pathlib import Path

import torch

import run_sai_goal_matched as matched
from run_sai_goal_hypotheses import predict, seed_everything, train_model
from video_event_highlights.training.state import rng_state
from video_event_highlights.video.decoder import DecodeError, frame_centres

audio, runner, ROOT = matched.audio, matched.runner, matched.ROOT
WORK = ROOT / "runs/sai-goal-context32"
BUDGET = ROOT / "configs/goal-context32-budget.json"
MODELS = (*matched.MODELS, "slowfast")
FAR_MS = 12000


class ReadOnlyCache:
    def __init__(self, guard):
        self.guard = guard

    def check(self, **kwargs):
        self.guard.check(**kwargs)

    def cache_write(self, path, _value):
        raise FileNotFoundError(f"Restore the previously completed source cache: {path}")


def family_for(name):
    return {"x3d": "x3d_s", "slowfast": "slowfast_r50"}.get(name, "resnet18")


def source_for(name):
    folder = audio.video_control.WORK if name == "slowfast" else matched.WORK / name / "context-16"
    report = runner.read_json(folder / "comparison.json")
    path = folder / "best.pt"
    if runner.digest(path) != report["weights_sha256"]:
        raise ValueError(f"The 16-second source checkpoint changed: {name}")
    return folder, report


def make_head(name, report):
    model = (audio.video_control.GoalWithContext(2304) if name == "slowfast"
             else matched.MatchedHead(name, 16))
    folder, _ = source_for(name)
    state = runner.load_tensor(folder / "best.pt")
    if state["identity"] != report["identity"]:
        raise ValueError("Source checkpoint identity differs")
    model.load_state_dict(state["model"], strict=True)
    return model


def prepare():
    prepared, sound = matched.prepare()
    parent = runner.read_json(matched.WORK / "plan.json")
    if parent != matched.signature(prepared, sound):
        raise ValueError("The matched development protocol changed")
    summary = runner.read_json(matched.WORK / "summary.json")
    if (summary["identity"] != audio.baseline.extractors.identity(parent)
            or not summary["all_stages_complete"]):
        raise ValueError("Complete SAI-38 before H01")
    for item in summary["completed"].values():
        if runner.digest(ROOT / item["report"]) != item["sha256"]:
            raise ValueError("A completed matched report changed")
    sources = {}
    for name in MODELS:
        folder, report = source_for(name)
        sources[name] = {"folder": folder.relative_to(ROOT).as_posix(), "identity": report["identity"],
                         "weights_sha256": report["weights_sha256"],
                         "report_sha256": runner.digest(folder / "comparison.json")}
    paths = (Path(__file__), BUDGET, ROOT / "scripts/run_sai_goal_matched.py",
             ROOT / "scripts/run_sai_goal_hypotheses.py", ROOT / "scripts/run_sai19.py",
             ROOT / "src/video_event_highlights/training/state.py",
             matched.WORK / "plan.json", matched.WORK / "summary.json",
             audio.video_control.WORK / "plan.json", audio.WORK / "comparison.json",
             audio.WORK / "assessment-scores.pt")
    plan = {"hypothesis": "H01", "models": list(MODELS), "contexts_seconds": [16, 32],
            "sampling": "Keep central 8s and token count; move outer samples to the edges of a 32s interval",
            "outer_edge_distance_from_central_window_ms": FAR_MS,
            "initialization": "Continue both arms from the same trained 16s checkpoint; epoch 0 remains eligible",
            "counts": prepared[3], "sources": sources, "environment": parent["environment"],
            "budget": runner.read_json(BUDGET), "matched_identity": summary["identity"],
            "provenance": {path.relative_to(ROOT).as_posix(): runner.digest(path) for path in paths}}
    return prepared, sound, plan


def parts_for(prepared, family):
    return prepared[1] if family == "slowfast_r50" else matched.parts_for(prepared[0], family)


def far_plan(blocks, family):
    rows = [row for block in blocks for row in block]
    references = {}
    recipe = None if family == "resnet18" else matched.toml("video-extractors.toml")[family]
    for i, row in enumerate(rows):
        locations = (frame_centres(row["start_ms"], row["end_ms"], 16) if recipe is None else
                     matched.audio.video_control.subclip_bounds(row["start_ms"], row["end_ms"], recipe))
        for j, location in enumerate(locations):
            key = (row["video_path"], location) if recipe is None else (row["video_path"], *location)
            references.setdefault(key, (i, j))
    jobs = []
    for row in rows:
        start, end = row["start_ms"] - FAR_MS, row["end_ms"] + FAR_MS
        width = 4000 if recipe is None else round(1000 * recipe["frames"] * recipe["sampling_rate"] / recipe["reference_fps"])
        sides = []
        for lo, hi in ((start, start + width), (end - width, end)):
            if lo < 0 or hi > row["duration_ms"]:
                sides.append(None)
            elif recipe is None:
                refs = [references.get((row["video_path"], point)) for point in frame_centres(lo, hi, 8)]
                sides.append((lo, hi, refs if all(ref is not None for ref in refs) else None))
            else:
                sides.append((lo, hi, references.get((row["video_path"], lo, hi))))
        jobs.append(sides)
    return rows, jobs


def local_data(prepared, part, labels, family, split, guard, parent_id):
    jobs = matched.context_plan(part[2], family)
    source_root = audio.video_control.WORK if family == "slowfast_r50" else matched.WORK
    for i, sides in enumerate(jobs[1]):
        if any(job is not None and job[2] is None for job in sides):
            relative = Path("cache") / split if family == "slowfast_r50" else Path("cache") / family / split
            path = source_root / relative / f"{i:05d}.pt"
            if not path.is_file():
                raise FileNotFoundError(f"Restore the completed 16-second source cache: {path}")
    readonly = ReadOnlyCache(guard)
    if family == "slowfast_r50":
        run_id = runner.read_json(audio.video_control.WORK / "comparison.json")["identity"]
        return audio.video_control.add_context(prepared[0], part, labels, jobs, split, readonly,
                                               run_id, matched.toml("video-extractors.toml"))
    return matched.read_context(prepared[0], part, labels, family, split, 16, readonly, parent_id)


def read_data(prepared, part, labels, family, split, context, guard, run_id, parent_id):
    features, mask, labels = local_data(prepared, part, labels, family, split, guard, parent_id)
    if context == 16:
        return features, mask, labels
    flank = 8 if family == "resnet18" else 1
    central = features[:, flank:-flank]
    central_mask = mask[:, flank:-flank]
    features[:, :flank] = 0
    features[:, -flank:] = 0
    mask[:, :flank] = True
    mask[:, -flank:] = True
    rows, jobs = far_plan(part[2], family)
    config = matched.toml("resnet18-input.toml" if family == "resnet18" else "video-extractors.toml")
    frames = 8 if family == "resnet18" else config[family]["frames"]
    model = None
    cache_id = audio.baseline.extractors.identity([run_id, family, split])
    for i, (row, sides) in enumerate(zip(rows, jobs, strict=True)):
        guard.check(boundary=True)
        missing = []
        for destination, job in zip((0, features.shape[1] - flank), sides, strict=True):
            if job is None:
                continue
            lo, hi, reference = job
            if reference is None:
                missing.append((destination, lo, hi))
            else:
                value, padded = matched.reference_values(central, central_mask, family, reference)
                features[i, destination:destination + flank] = value
                mask[i, destination:destination + flank] = padded
        if not missing:
            continue
        cache = WORK / "cache" / family / split / f"{i:05d}.pt"
        if cache.exists():
            saved = runner.load_tensor(cache)
        else:
            if model is None:
                weights = runner.read_json(ROOT / ("configs/resnet18-weights.json" if family == "resnet18"
                                                    else "configs/video-weights.json"))
                if family != "resnet18":
                    weights = weights[family]
                model = (matched.FrozenResNet18(ROOT / weights["path"], weights["sha256"]) if family == "resnet18"
                         else matched.FrozenVideoExtractor(family, ROOT / weights["path"], weights["sha256"])).cuda()
            source = prepared[0]["dataset"] / row["video_path"]
            if source.stat().st_mtime_ns != row["source_mtime_ns"]:
                raise ValueError(f"Source video changed: {source}")
            fresh, usable = [], []
            for _, lo, hi in missing:
                try:
                    with matched.SequentialWindows(source, [(lo, hi)], row["duration_ms"], frames) as decoder:
                        (clip,) = decoder
                except DecodeError as error:
                    if str(error) != "No frame within requested timestamp tolerance":
                        raise
                    fresh.append(features.new_zeros((flank, features.shape[-1])))
                    usable.append(False)
                    print(f"{family} {split}: masked distant context at {lo} ms", flush=True)
                else:
                    value = (model(matched.transform_frames(clip.frames, config)) if family == "resnet18"
                             else model(matched.SpatialFrameReuse(config, family)(clip)))
                    fresh.append(value)
                    usable.append(True)
            saved = {"identity": cache_id, "index": i, "features": torch.stack(fresh),
                     "usable": torch.tensor(usable, dtype=torch.bool)}
            guard.cache_write(cache, saved)
        values = saved["features"]
        if (saved["identity"] != cache_id or saved["index"] != i
                or values.shape != (len(missing), flank, features.shape[-1]) or values.dtype != features.dtype
                or not torch.isfinite(values).all() or saved["usable"].shape != (len(missing),)
                or saved["usable"].dtype != torch.bool):
            raise ValueError(f"Invalid distant-context cache: {cache}")
        for (destination, _, _), value, usable in zip(missing, values, saved["usable"], strict=True):
            features[i, destination:destination + flank] = value
            mask[i, destination:destination + flank] = not bool(usable)
        if (i + 1) % 128 == 0 or i + 1 == len(rows):
            print(f"{family} {split}: 32s context {i + 1}/{len(rows)}", flush=True)
    return features, mask, labels


def fit_warm(model, optimizer, train, calibration, guard, folder, run_id, budget):
    path = folder / "last.pt"
    if not path.exists():
        initial_loss = predict(model, calibration, budget["head_batch_size"], guard)[0]
        state = {"identity": run_id, "epoch": 0, "history": [], "best_loss": initial_loss, "best_epoch": 0,
                 "best": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                 "model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng_state(),
                 "initial_validation_bce": initial_loss}
        runner.atomic_bytes(path, runner.tensor_bytes(state))
    return train_model(model, optimizer, train, calibration, budget["head_batch_size"],
                       budget["max_epochs"], budget["patience"], guard, folder, run_id)


def stage(prepared, sound, plan, name, context, guard, run_id):
    folder = WORK / name / f"context-{context}"
    folder.mkdir(parents=True, exist_ok=True)
    stage_id = audio.baseline.extractors.identity([run_id, name, context])
    report_path = folder / "comparison.json"
    if report_path.exists():
        if runner.read_json(report_path)["identity"] != stage_id:
            raise ValueError("Saved H01 stage belongs to another run")
        print(f"Already completed: {report_path}", flush=True)
        return
    print(f"Starting H01 {name}, {context}s context", flush=True)
    seed_everything(plan["budget"]["seed"])
    _, source = source_for(name)
    model = make_head(name, source).cuda()
    family = family_for(name)
    parts = parts_for(prepared, family)

    def load(index):
        return read_data(prepared, parts[index], prepared[2][index], family, matched.SPLITS[index], context,
                         guard, run_id, plan["matched_identity"])

    best = folder / "best.pt"
    budget = plan["budget"]
    if not best.exists():
        train, calibration = load(0), load(1)
        optimizer = torch.optim.Adam(model.parameters(), lr=budget["learning_rate"])
        epoch = fit_warm(model, optimizer, train, calibration, guard, folder, stage_id, budget)
        runner.atomic_bytes(best, runner.tensor_bytes({"identity": stage_id, "epoch": epoch,
                                                       "model": model.state_dict()}))
        del train, calibration, optimizer
    checkpoint = runner.load_tensor(best)
    if checkpoint["identity"] != stage_id:
        raise ValueError("H01 checkpoint identity changed")
    model.load_state_dict(checkpoint["model"])
    scores_path = folder / "assessment-scores.pt"
    guard.check(boundary=True)
    if not scores_path.exists():
        data = load(2)
        _, _, scores = predict(model, data, budget["head_batch_size"], guard)
        flank = 8 if family == "resnet18" else 1
        padded_outer = int(data[1][:, :flank].sum() + data[1][:, -flank:].sum())
        runner.atomic_bytes(scores_path, runner.tensor_bytes({"identity": stage_id, "scores": scores,
                                                              "padded_outer_tokens": padded_outer}))
        del data
    saved = runner.load_tensor(scores_path)
    values = saved["scores"]
    if (saved["identity"] != stage_id or values.shape != sound["scores"].shape
            or not torch.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all()):
        raise ValueError("Invalid H01 assessment scores")
    guard.check(boundary=True)
    result = audio.compare(prepared[0], values.double().numpy(), sound["scores"].numpy(), sound["usable"].numpy()[:, None])
    runner.atomic_json(report_path, {"identity": stage_id, "name": name, "context_seconds": context,
        "source": plan["sources"][name], "best_epoch": checkpoint["epoch"],
        "weights_sha256": runner.digest(best), "scores_sha256": runner.digest(scores_path),
        "padded_outer_tokens": saved["padded_outer_tokens"], "results": result})
    print(f"Stage complete: {report_path}", flush=True)


def summary(plan, run_id):
    completed = {}
    for name in MODELS:
        for context in (16, 32):
            path = WORK / name / f"context-{context}/comparison.json"
            if path.exists():
                saved = runner.read_json(path)
                if saved["identity"] != audio.baseline.extractors.identity([run_id, name, context]):
                    raise ValueError("H01 summary includes an incompatible stage")
                completed[f"{name}-{context}s"] = {"report": path.relative_to(ROOT).as_posix(),
                                                  "sha256": runner.digest(path), "results": saved["results"]}
    original = runner.read_json(matched.WORK / "summary.json")
    references = {name: original["completed"][f"{name}-16s"]["results"] for name in matched.MODELS}
    references["slowfast"] = original["reference_controls"]["slowfast-16s"]
    runner.atomic_json(WORK / "summary.json", {"identity": run_id, "sources": plan["sources"],
        "original_16s": references, "completed": completed, "all_stages_complete": len(completed) == 8,
        "test_used": False})


def check(prepared, plan):
    for name in MODELS:
        _, report = source_for(name)
        seed_everything(42)
        left = make_head(name, report).eval()
        seed_everything(42)
        right = make_head(name, report).eval()
        shape = (2, 32, 512) if family_for(name) == "resnet18" else (2, 6, 2048 if name == "x3d" else 2304)
        features = torch.randn(shape)
        mask = torch.zeros(shape[:2], dtype=torch.bool)
        torch.testing.assert_close(left(features, mask), right(features, mask), atol=0, rtol=0)
        right(features, mask).sum().backward()
        print(f"{name}: identical trained initialization and CPU gradients verified")
    for family in ("resnet18", "x3d_s", "slowfast_r50"):
        for split, part in zip(matched.SPLITS, parts_for(prepared, family), strict=True):
            rows, jobs = far_plan(part[2], family)
            sides = [job for pair in jobs for job in pair if job is not None]
            fresh = sum(job[2] is None for job in sides)
            print(f"{family} {split}: {len(rows)} windows, {fresh} new, "
                  f"{len(sides)-fresh} reusable, {2*len(rows)-len(sides)} outside half")
    print("H01 sparse context plan verified. Initial checkpoint is eligible for best epoch.")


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
        check(prepared, plan)
        return
    WORK.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        with runner.locked_session(WORK, False):
            runner.frozen_json(WORK / "plan.json", plan)
        print(f"H01 protocol frozen: {WORK / 'plan.json'}")
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the manual H01 experiment")
    environment = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "packages": {name: importlib.metadata.version(name) for name in plan["environment"]["packages"]}}
    if environment != plan["environment"]:
        raise ValueError("Environment differs from the controls")
    with (
        runner.locked_session(ROOT / "runs/sai-goal-test", False),
        runner.locked_session(matched.WORK, False),
        runner.locked_session(WORK, args.resume),
    ):
        runner.frozen_json(WORK / "plan.json", plan)
        run_id = audio.baseline.extractors.identity(plan)
        guard = runner.Budget(plan["budget"], args.session_minutes, work=WORK, budget_file=BUDGET)
        try:
            for name in (args.model,) if args.model else MODELS:
                for context in (16, 32):
                    guard.check(boundary=True)
                    stage(prepared, sound, plan, name, context, guard, run_id)
                    summary(plan, run_id)
            print(f"Selected H01 models complete: {WORK / 'summary.json'}", flush=True)
        except runner.StopRun as error:
            print(str(error), flush=True)
        finally:
            guard.close()


if __name__ == "__main__":
    main()
