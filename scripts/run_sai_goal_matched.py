"""Run matched development experiments for ResNet pooling, Transformer and X3D."""

import argparse
import importlib.metadata
import math
from pathlib import Path

import torch
from torch import nn

import run_sai_goal_audio as audio
from run_sai_goal_extractors import read_features
from run_sai_goal_hypotheses import predict, seed_everything, train_model
from video_event_highlights.data.clips import transform_frames
from video_event_highlights.features.preprocessing_reuse import SpatialFrameReuse
from video_event_highlights.features.resnet import FrozenResNet18
from video_event_highlights.features.video_models import FrozenVideoExtractor
from video_event_highlights.models.temporal_transformer import TemporalTransformer
from video_event_highlights.video.decoder import DecodeError, frame_centres
from video_event_highlights.video.sequential import SequentialWindows

ROOT, runner = audio.ROOT, audio.runner
WORK = ROOT / "runs/sai-goal-matched"
BUDGET = ROOT / "configs/goal-matched-budget.json"
MODELS = ("resnet-pooling", "resnet-transformer", "x3d")
SPLITS = ("train", "calibration", "assessment")
toml = audio.video_control.toml


class MatchedHead(nn.Module):
    def __init__(self, name, context):
        super().__init__()
        self.name, self.context = name, context
        if name == "resnet-transformer":
            self.head = TemporalTransformer(**{**toml("runs/transformer-pilot.toml")["model"],
                                               "max_frames": 32, "outputs": 1})
        else:
            self.head = audio.video_control.GoalWithContext(2048 if name == "x3d" else 512)

    def forward(self, features, mask):
        if self.context == 8:
            mask = mask.clone()
            flank = 1 if self.name == "x3d" else 8
            mask[:, :flank] = True
            mask[:, -flank:] = True
        if self.name == "resnet-pooling":
            segments = ((0, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 32))
            pooled, padded = [], []
            for start, end in segments:
                valid = (~mask[:, start:end]).unsqueeze(-1).to(features.dtype)
                pooled.append((features[:, start:end] * valid).sum(1) / valid.sum(1).clamp_min(1))
                padded.append(mask[:, start:end].all(1))
            features, mask = torch.stack(pooled, 1), torch.stack(padded, 1)
        return self.head(features, mask)


def prepare():
    prepared = audio.prepare()
    inputs = prepared[0]
    report = runner.read_json(audio.WORK / "comparison.json")
    audio_plan = runner.read_json(audio.WORK / "plan.json")
    if (runner.digest(audio.WORK / "assessment-scores.pt") != report["scores_sha256"]
            or runner.digest(audio.WORK / "best.pt") != report["weights_sha256"]
            or audio.baseline.extractors.identity(audio_plan) != report["identity"]
            or audio_plan["control"] != prepared[5]["identity"] or audio_plan["counts"] != prepared[3]):
        raise ValueError("Frozen audio control changed")
    sound = runner.load_tensor(audio.WORK / "assessment-scores.pt")
    if sound["identity"] != report["identity"] or sound["scores"].shape != prepared[4].shape:
        raise ValueError("Audio scores do not align with the frozen development windows")
    return prepared, sound


def parts_for(inputs, family):
    train, _, calibration, assessment = inputs["caches"]
    if family == "x3d_s":
        folder = audio.baseline.extractors.WORK / family
        report = runner.read_json(folder / "comparison.json")
        if (report["identity"] != audio.baseline.extractors.identity(runner.read_json(folder / "plan.json"))
                or runner.digest(folder / "assessment-scores.pt") != report["scores_sha256"][1]):
            raise ValueError("X3D development cache provenance changed")
        assessment = (folder, "assessment", assessment[2], report["identity"])
    return train, calibration, assessment


def resnet_plan(blocks):
    rows = [row for block in blocks for row in block]
    references = {}
    for i, row in enumerate(rows):
        for j, point in enumerate(frame_centres(row["start_ms"], row["end_ms"], 16)):
            references.setdefault((row["video_path"], point), (i, j))
    jobs = []
    for row in rows:
        sides = []
        for start, end in ((row["start_ms"] - 4000, row["start_ms"]),
                           (row["end_ms"], row["end_ms"] + 4000)):
            if start < 0 or end > row["duration_ms"]:
                sides.append(None)
            else:
                refs = [references.get((row["video_path"], point)) for point in frame_centres(start, end, 8)]
                sides.append((start, end, refs if all(ref is not None for ref in refs) else None))
        jobs.append(sides)
    return rows, jobs


def context_plan(blocks, family):
    if family == "resnet18":
        return resnet_plan(blocks)
    return audio.video_control.context_plan(blocks, toml("video-extractors.toml")[family])


def reference_values(features, mask, family, reference):
    if family == "resnet18":
        i, j = zip(*reference)
        return features[list(i), list(j)], mask[list(i), list(j)]
    i, j = reference
    return features[i, j:j + 1], mask[i, j:j + 1]


def read_context(inputs, part, labels, family, split, context, guard, run_id):
    features, central_mask, _ = read_features(part, family, guard)
    flank = 8 if family == "resnet18" else 1
    count, steps, dim = features.shape
    extended = features.new_zeros((count, steps + 2 * flank, dim))
    mask = torch.ones(extended.shape[:2], dtype=torch.bool)
    extended[:, flank:flank + steps] = features
    mask[:, flank:flank + steps] = central_mask
    if context == 8:
        return extended, mask, labels
    rows, jobs = context_plan(part[2], family)
    config = toml("resnet18-input.toml" if family == "resnet18" else "video-extractors.toml")
    frames = 8 if family == "resnet18" else config[family]["frames"]
    model = None
    for i, (row, sides) in enumerate(zip(rows, jobs, strict=True)):
        guard.check(boundary=True)
        missing = []
        for start_index, job in zip((0, flank + steps), sides, strict=True):
            if job is None:
                continue
            start, end, reference = job
            if reference is None:
                missing.append((start_index, start, end))
            else:
                value, padded = reference_values(features, central_mask, family, reference)
                extended[i, start_index:start_index + flank] = value
                mask[i, start_index:start_index + flank] = padded
        if not missing:
            continue
        path = WORK / "cache" / family / split / f"{i:05d}.pt"
        cache_id = audio.baseline.extractors.identity([run_id, family, split])
        if path.exists():
            payload = runner.load_tensor(path)
        else:
            if model is None:
                weights = runner.read_json(ROOT / ("configs/resnet18-weights.json" if family == "resnet18"
                                                    else "configs/video-weights.json"))
                if family != "resnet18":
                    weights = weights[family]
                model = (FrozenResNet18(ROOT / weights["path"], weights["sha256"]) if family == "resnet18"
                         else FrozenVideoExtractor(family, ROOT / weights["path"], weights["sha256"])).cuda()
            source = inputs["dataset"] / row["video_path"]
            if source.stat().st_mtime_ns != row["source_mtime_ns"]:
                raise ValueError(f"Source video changed: {source}")
            fresh, available = [], []
            for _, start, end in missing:
                try:
                    with SequentialWindows(source, [(start, end)], row["duration_ms"], frames) as decoder:
                        (clip,) = decoder
                except DecodeError as error:
                    if str(error) != "No frame within requested timestamp tolerance":
                        raise
                    fresh.append(features.new_zeros((flank, dim)))
                    available.append(False)
                    print(f"{family} {split}: unavailable context at {start} ms in {row['video_path']}", flush=True)
                else:
                    if family == "resnet18":
                        value = model(transform_frames(clip.frames, config))
                    else:
                        value = model(SpatialFrameReuse(config, family)(clip))
                    fresh.append(value)
                    available.append(True)
            payload = {"identity": cache_id, "index": i, "features": torch.stack(fresh),
                       "usable": torch.tensor(available, dtype=torch.bool)}
            guard.cache_write(path, payload)
        fresh = payload["features"]
        if (payload["identity"] != cache_id or payload["index"] != i
                or fresh.shape != (len(missing), flank, dim) or fresh.dtype != torch.float32
                or not torch.isfinite(fresh).all() or payload["usable"].shape != (len(missing),)
                or payload["usable"].dtype != torch.bool):
            raise ValueError(f"Invalid outer-context cache: {path}")
        for (start_index, _, _), value, usable in zip(missing, fresh, payload["usable"], strict=True):
            extended[i, start_index:start_index + flank] = value
            mask[i, start_index:start_index + flank] = not bool(usable)
        if (i + 1) % 128 == 0 or i + 1 == count:
            print(f"{family} {split}: context {i + 1}/{count}", flush=True)
    return extended, mask, labels


def signature(prepared, sound):
    inputs, _, _, counts, _, video = prepared
    paths = (Path(__file__), BUDGET, ROOT / "configs/resnet18-input.toml",
             ROOT / "configs/video-extractors.toml", ROOT / "configs/video-preprocessing.toml",
             ROOT / "configs/runs/transformer-pilot.toml", ROOT / "configs/resnet18-weights.json",
             ROOT / "configs/video-weights.json", ROOT / "scripts/run_sai_goal_hypotheses.py",
             ROOT / "scripts/run_sai_goal_extractors.py", ROOT / "scripts/run_sai_goal_centered.py",
             ROOT / "scripts/run_sai_goal_before_after.py",
             ROOT / "scripts/run_sai_goal_long_context.py", ROOT / "scripts/run_sai_goal_audio.py",
             ROOT / "scripts/evaluate_quality_threshold_transfer.py",
             ROOT / "scripts/evaluate_e2e_spot_validation.py",
             ROOT / "src/video_event_highlights/video/sequential.py",
             ROOT / "src/video_event_highlights/models/temporal_transformer.py",
             ROOT / "src/video_event_highlights/models/pooling.py",
             ROOT / "src/video_event_highlights/features/resnet.py",
             ROOT / "src/video_event_highlights/features/video_models.py",
             ROOT / "src/video_event_highlights/features/preprocessing_reuse.py",
             ROOT / "src/video_event_highlights/data/clips.py",
             audio.baseline.WORK / "comparison.json", audio.baseline.WORK / "assessment-scores.pt",
             audio.baseline.WORK / "best.pt", audio.WORK / "comparison.json")
    return {"parent": inputs["manifest_sha256"], "counts": counts, "models": list(MODELS), "contexts": [8, 16],
            "audio_identity": sound["identity"], "audio_scores_sha256": runner.digest(audio.WORK / "assessment-scores.pt"),
            "slowfast_identity": video["identity"], "seed": 42, "goal_radius_ms": 2500, "nms_ms": 4000,
            "smoothing_windows": 3, "budget": runner.read_json(BUDGET),
            "environment": inputs["parent"]["environment"],
            "code_and_configs": {path.relative_to(ROOT).as_posix(): runner.digest(path) for path in paths}}


def stage(prepared, sound, name, context, guard, run_id):
    inputs, _, labels, _, _, _ = prepared
    folder = WORK / name / f"context-{context}"
    folder.mkdir(parents=True, exist_ok=True)
    stage_id = audio.baseline.extractors.identity([run_id, name, context])
    report_path = folder / "comparison.json"
    if report_path.exists():
        if runner.read_json(report_path)["identity"] != stage_id:
            raise ValueError("Saved matched comparison has a different identity")
        print(f"Already completed: {report_path}", flush=True)
        return
    print(f"Starting {name}, {context}-second context", flush=True)
    family = "x3d_s" if name == "x3d" else "resnet18"
    parts = parts_for(inputs, family)
    budget = runner.read_json(BUDGET)
    seed_everything(budget["seed"])
    model = MatchedHead(name, context).cuda()

    def load(index):
        return read_context(inputs, parts[index], labels[index], family, SPLITS[index], context, guard, run_id)

    best = folder / "best.pt"
    if not best.exists():
        train, calibration = load(0), load(1)
        optimizer = torch.optim.Adam(model.parameters(), lr=budget["learning_rate"])
        epoch = train_model(model, optimizer, train, calibration, budget["head_batch_size"],
                            budget["max_epochs"], budget["patience"], guard, folder, stage_id)
        runner.atomic_bytes(best, runner.tensor_bytes({"identity": stage_id, "epoch": epoch, "model": model.state_dict()}))
        del train, calibration, optimizer
    checkpoint = runner.load_tensor(best)
    if checkpoint["identity"] != stage_id:
        raise ValueError("Matched head checkpoint has a different identity")
    model.load_state_dict(checkpoint["model"])
    path = folder / "assessment-scores.pt"
    guard.check(boundary=True)
    if not path.exists():
        assessment = load(2)
        _, _, scores = predict(model, assessment, budget["head_batch_size"], guard)
        outer = torch.cat((assessment[1][:, :8], assessment[1][:, -8:]), 1) if family == "resnet18" else assessment[1][:, [0, 5]]
        runner.atomic_bytes(path, runner.tensor_bytes({"identity": stage_id, "scores": scores,
                                                       "padded_context_tokens": int(outer.sum())}))
        del assessment
    payload = runner.load_tensor(path)
    scores = payload["scores"]
    if (payload["identity"] != stage_id or scores.shape != sound["scores"].shape
            or not torch.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all()):
        raise ValueError("Invalid matched score matrix")
    guard.check(boundary=True)
    result = audio.compare(inputs, scores.double().numpy(), sound["scores"].numpy(), sound["usable"].numpy()[:, None])
    runner.atomic_json(report_path, {"identity": stage_id, "name": name, "context_seconds": context,
        "best_epoch": checkpoint["epoch"], "weights_sha256": runner.digest(best), "scores_sha256": runner.digest(path),
        "head_parameters": sum(p.numel() for p in model.parameters()),
        "padded_context_tokens": payload["padded_context_tokens"], "results": result})
    print(f"Stage complete: {report_path}", flush=True)


def slowfast_controls(prepared, sound):
    inputs = prepared[0]
    folder = audio.baseline.WORK
    report = runner.read_json(folder / "comparison.json")
    if (runner.digest(folder / "assessment-scores.pt") != report["scores_sha256"]
            or runner.digest(folder / "best.pt") != report["weights_sha256"]):
        raise ValueError("SlowFast 8-second reference changed")
    video = audio.baseline.score_matrix(folder / "assessment-scores.pt", inputs["extra_grouped"], ["Goal"])
    short = audio.compare(inputs, video, sound["scores"].numpy(), sound["usable"].numpy()[:, None])
    if short["video_only"]["totals"] != runner.read_json(folder / "smoothing-audit.json")["results"]["mean_3"]["totals"]:
        raise ValueError("SlowFast 8-second reference did not reproduce")
    return {"slowfast-8s": short,
            "slowfast-16s": runner.read_json(audio.WORK / "comparison.json")["results"]}


def summary(run_id, controls):
    paths = {f"{name}-{context}s": WORK / name / f"context-{context}/comparison.json"
             for name in MODELS for context in (8, 16)}
    completed = {}
    for key, path in paths.items():
        if path.exists():
            report = runner.read_json(path)
            if report["identity"] != audio.baseline.extractors.identity([run_id, report["name"], report["context_seconds"]]):
                raise ValueError("Summary contains a stage from another matched run")
            completed[key] = {"report": str(path.relative_to(ROOT)), "sha256": runner.digest(path),
                              "results": report["results"]}
    runner.atomic_json(WORK / "summary.json", {"identity": run_id, "completed": completed,
        "reference_controls": controls,
        "all_stages_complete": len(completed) == len(paths), "test_used": False})


def check(prepared, sound, plan):
    inputs, _, labels, _, _, _ = prepared
    if [len(y) for y in labels] != [4096, 10937, 33107] or int(labels[0].sum()) != 411:
        raise ValueError("Matched development splits changed")
    for name in MODELS:
        seed_everything(42)
        small = MatchedHead(name, 8).eval()
        seed_everything(42)
        wide = MatchedHead(name, 16).eval()
        steps, dim = (6, 2048) if name == "x3d" else (32, 512)
        features = torch.randn(2, steps, dim)
        mask = torch.zeros((2, steps), dtype=torch.bool)
        flank = 1 if name == "x3d" else 8
        mask[:, :flank] = True
        mask[:, -flank:] = True
        torch.testing.assert_close(small(features, mask), wide(features, mask), atol=0, rtol=0)
        changed = features.clone()
        changed[:, :flank] = 100
        changed[:, -flank:] = -100
        torch.testing.assert_close(small(features, mask), small(changed, mask), atol=0, rtol=0)
        for parameter, other in zip(small.parameters(), wide.parameters(), strict=True):
            torch.testing.assert_close(parameter, other, atol=0, rtol=0)
        loss = nn.functional.binary_cross_entropy_with_logits(wide(features, mask), torch.tensor([[0.], [1.]]))
        loss.backward()
        if not torch.isfinite(loss):
            raise ValueError("Matched head CPU smoke failed")
        print(f"{name}: identical initialization, masked-context control and CPU gradients verified")
    for family in ("resnet18", "x3d_s"):
        for split, part in zip(SPLITS, parts_for(inputs, family), strict=True):
            rows, jobs = context_plan(part[2], family)
            available = [job for sides in jobs for job in sides if job is not None]
            fresh = sum(job[2] is None for job in available)
            print(f"{family} {split}: {len(rows)} windows, {fresh} new sides, "
                  f"{len(available) - fresh} reusable sides, {2*len(rows)-len(available)} outside half")
    if plan["audio_identity"] != sound["identity"]:
        raise ValueError("Audio control does not match")
    print("Matched plan verified on CPU. Test predictions are not used.")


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
    prepared, sound = prepare()
    plan = signature(prepared, sound)
    if args.check:
        check(prepared, sound, plan)
        return
    if args.prepare:
        WORK.mkdir(parents=True, exist_ok=True)
        with runner.locked_session(WORK, False):
            runner.frozen_json(WORK / "plan.json", plan)
            runner.frozen_json(WORK / "slowfast-controls.json",
                               {"identity": audio.baseline.extractors.identity(plan),
                                "results": slowfast_controls(prepared, sound)})
        print(f"Matched development protocol frozen: {WORK / 'plan.json'}")
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the manual matched experiments")
    environment = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
                   "packages": {name: importlib.metadata.version(name) for name in plan["environment"]["packages"]}}
    if environment != plan["environment"]:
        raise ValueError("Environment differs from the development controls")
    WORK.mkdir(parents=True, exist_ok=True)
    # Reserve the GPU experiment while the existing final-test runner is idle.
    with runner.locked_session(ROOT / "runs/sai-goal-test", False), runner.locked_session(WORK, args.resume):
        runner.frozen_json(WORK / "plan.json", plan)
        run_id = audio.baseline.extractors.identity(plan)
        guard = runner.Budget(runner.read_json(BUDGET), args.session_minutes, work=WORK, budget_file=BUDGET)
        try:
            guard.check(boundary=True)
            control_path = WORK / "slowfast-controls.json"
            if not control_path.exists():
                runner.frozen_json(control_path, {"identity": run_id, "results": slowfast_controls(prepared, sound)})
            controls = runner.read_json(control_path)
            if controls["identity"] != run_id:
                raise ValueError("Ready SlowFast controls belong to another matched protocol")
            for name in (args.model,) if args.model else MODELS:
                for context in (8, 16):
                    guard.check(boundary=True)
                    stage(prepared, sound, name, context, guard, run_id)
                    summary(run_id, controls["results"])
            print(f"Selected models complete: {WORK / 'summary.json'}", flush=True)
        except runner.StopRun as error:
            print(str(error), flush=True)
        finally:
            guard.close()


if __name__ == "__main__":
    main()
