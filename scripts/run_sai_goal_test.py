"""Freeze development settings and compare the two Goal detectors on the reserved test panel."""

import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch

import benchmark_goal_video as bench
import run_sai_goal_audio as audio
from evaluate_quality_scale_postprocessing import validation_annotations
from evaluate_sai19_validation_postprocessing import summarize
from prepare_sai_quality_scale import choose_panel
from video_event_highlights.inference.events import windows
from video_event_highlights.video.decoder import DecodeError

ROOT, runner = audio.ROOT, audio.runner
WORK = ROOT / "runs/sai-goal-test"
BUDGET = ROOT / "configs/goal-test-budget.json"
RECIPE = WORK / "frozen-recipe.json"
PLAN = WORK / "plan.json"
REPORT = WORK / "comparison.json"
SCALE = ROOT / "runs/sai-quality-scale/scale-plan.json"


def development_recipe():
    inputs, _, _, _, video, video_reference = audio.prepare()
    audio_reference = runner.read_json(audio.WORK / "comparison.json")
    audio_plan = runner.read_json(audio.WORK / "plan.json")
    if (audio.baseline.extractors.identity(audio_plan) != audio_reference["identity"]
            or runner.digest(audio.WORK / "assessment-scores.pt") != audio_reference["scores_sha256"]
            or runner.digest(audio.WORK / "best.pt") != audio_reference["weights_sha256"]
            or runner.digest(audio.video_control.WORK / "best.pt") != video_reference["weights_sha256"]):
        raise ValueError("Development artifacts changed")
    sound = runner.load_tensor(audio.WORK / "assessment-scores.pt")
    if sound["identity"] != audio_reference["identity"]:
        raise ValueError("Audio score identity changed")
    measured = audio.compare(inputs, video, sound["scores"].numpy(), sound["usable"].numpy()[:, None])
    if measured != audio_reference["results"]:
        raise ValueError("Development comparison did not reproduce")
    group, truth = inputs["extra_grouped"], inputs["extra_truth"]["Goal"]
    count = len({rows[0]["match_id"] for rows in group.values()})
    candidates = audio.candidates(group, video)
    video_threshold = audio.fit(candidates, truth, count)["max_f1"]
    options = []
    for weight in audio.AUDIO_WEIGHTS:
        mixed = np.where(sound["usable"].numpy()[:, None],
                         (1 - weight) * video + weight * sound["scores"].numpy(), video)
        predictions = audio.candidates(group, mixed)
        thresholds = audio.fit(predictions, truth, count)
        fitted = audio.evaluate(predictions, truth, thresholds[audio.PRIMARY])
        options.append((fitted["tp"], -fitted["fp"], -weight, thresholds))
    _, _, negative_weight, thresholds = max(options, key=lambda option: option[:3])
    task = audio.video_control.toml("task.toml")
    return {
        "seed": audio.SEED, "audio_weight": -negative_weight or 0.,
        "thresholds": {"video": video_threshold, "fusion": thresholds["max_f1"]},
        "selection": "On all six development matches, select audio weight by TP at <=1 FP/match, "
                     "then fewer FP, then smaller weight. Select each final threshold by event F1.",
        "classes": ["Goal"], "radius_ms": 2500, "nms_ms": 4000, "smoothing_windows": 3,
        "window_ms": 8000, "stride_ms": 1000, "deltas": inputs["deltas"],
        "context_ms": [task["highlights"]["context_before_ms"], task["highlights"]["context_after_ms"]],
        "models": {"video": video_reference["weights_sha256"], "audio": audio_reference["weights_sha256"]},
        "runs": {"video": video_reference["identity"], "audio": audio_reference["identity"]},
        "development_reports": {str(folder.relative_to(ROOT)): runner.digest(folder / "comparison.json")
                                for folder in (audio.WORK, audio.video_control.WORK)},
    }


def panel_metadata():
    scale = runner.read_json(SCALE)
    index = ROOT / "experiments/manifests/soccernet-v1/videos.json"
    task = audio.video_control.toml("task.toml")
    dataset = ROOT / task["dataset"]["root"]
    # Hash the test manifest here. Its annotations are read only after all predictions exist.
    for name, expected in scale["source_sha256"].items():
        if runner.digest(ROOT / name) != expected:
            raise ValueError(f"Dataset metadata changed: {name}")
    matches = scale["heldout_test_matches"]
    if (len(matches) != 12 or len(set(matches)) != 12
            or matches != choose_panel(scale["heldout_test_pool"], "scale-heldout", 2)
            or set(matches) & set(scale["historical_test_matches"])):
        raise ValueError("Reserved panel differs from the original selection")
    videos = sorted((row for row in runner.read_json(index) if row["match_id"] in matches),
                    key=lambda row: (row["match_id"], row["half"]))
    if len(videos) != 24 or any(row["split"] != "test" for row in videos):
        raise ValueError("Expected 24 test halves")
    result = []
    for row in videos:
        stat = (dataset / row["video_path"]).stat()
        if stat.st_size != row["bytes"]:
            raise ValueError(f"Source size changed: {row['video_path']}")
        result.append({**row, "source_mtime_ns": stat.st_mtime_ns})
    if any({r["half"] for r in result if r["match_id"] == match} != {1, 2} for match in matches):
        raise ValueError("A reserved match is missing one half")
    return dataset, result, scale


def provenance():
    paths = (
        Path(__file__), Path(bench.__file__), Path(audio.__file__), Path(audio.video_control.__file__),
        ROOT / "scripts/evaluate_quality_threshold_transfer.py",
        ROOT / "scripts/evaluate_sai19_validation_postprocessing.py",
        ROOT / "scripts/evaluate_sai19_spotting.py",
        ROOT / "src/video_event_highlights/video/sequential.py",
        ROOT / "src/video_event_highlights/features/native_batch.py",
        ROOT / "src/video_event_highlights/features/preprocessing_reuse.py",
        ROOT / "src/video_event_highlights/features/video_models.py",
        ROOT / "src/video_event_highlights/models/pooling.py",
        ROOT / "configs/video-weights.json", ROOT / "configs/video-extractors.toml",
        ROOT / "configs/video-preprocessing.toml", ROOT / "configs/task.toml", BUDGET, SCALE,
    )
    return {p.relative_to(ROOT).as_posix(): runner.digest(p) for p in paths}


def prepare():
    recipe = development_recipe()
    dataset, videos, scale = panel_metadata()
    seconds = sum(row["duration_ms"] for row in videos) / 1000
    benchmark = runner.read_json(bench.WORK / "comparison.json")
    expected = seconds * benchmark["results"]["video"]["rtf"]
    full_windows = sum(len(schedule(source, recipe)) for source in videos)
    if full_windows != scale["summary"]["panels"]["heldout_panel"]["full_windows"]:
        raise ValueError("Test window schedule differs from the reserved panel")
    plan = {"recipe_sha256": audio.baseline.extractors.identity(recipe), "videos": videos,
            "source_sha256": scale["source_sha256"], "provenance": provenance(),
            "source_seconds": seconds, "expected_inference_seconds": expected,
            "environment": {"torch": str(torch.__version__), "pyav": audio.av.__version__,
                            "numpy": np.__version__}}
    return dataset, recipe, plan


def frozen_inputs():
    recipe, plan = runner.read_json(RECIPE), runner.read_json(PLAN)
    if (plan["recipe_sha256"] != audio.baseline.extractors.identity(recipe)
            or plan["provenance"] != provenance()
            or plan["environment"] != {"torch": str(torch.__version__), "pyav": audio.av.__version__,
                                       "numpy": np.__version__}):
        raise ValueError("Frozen test recipe, code or environment changed")
    dataset, videos, scale = panel_metadata()
    if videos != plan["videos"] or scale["source_sha256"] != plan["source_sha256"]:
        raise ValueError("Test sources changed after freezing")
    return dataset, recipe, plan


def schedule(source, recipe):
    return [{**source, "start_ms": lo, "end_ms": hi} for lo, hi in
            windows(0, source["duration_ms"], recipe["window_ms"], recipe["stride_ms"])]


def video_scores(path, rows, model, head, config, profile, guard):
    device = next(head.parameters()).device
    duration = rows[0]["duration_ms"]
    try:
        scores, _ = bench.score_video(path, rows, duration, model, head, config, profile, device, guard,
                                      progress=False)
        return torch.from_numpy(scores), torch.ones(len(rows), dtype=torch.bool)
    except DecodeError as error:
        if str(error) != "No frame within requested timestamp tolerance":
            raise
    # Isolate damaged central windows. Their reference goals remain in the evaluation.
    scores = torch.zeros((len(rows), 1), dtype=torch.float64)
    usable = torch.zeros(len(rows), dtype=torch.bool)
    for i, row in enumerate(rows):
        try:
            value, _ = bench.score_video(path, [row], duration, model, head, config, profile, device, guard,
                                         progress=False)
        except DecodeError as error:
            if str(error) != "No frame within requested timestamp tolerance":
                raise
        else:
            scores[i] = torch.from_numpy(value[0])
            usable[i] = True
    print(f"  Video gaps: {int((~usable).sum())}/{len(rows)} unavailable windows", flush=True)
    return scores, usable


def cache_path(video_index, offset):
    return WORK / "cache" / f"half-{video_index:02d}" / f"{offset:05d}.pt"


def read_cache(path, run_id, rows):
    payload = runner.load_tensor(path)
    if (payload["identity"] != run_id or payload["video"] != rows[0]["video_path"]
            or payload["bounds"] != [rows[0]["start_ms"], rows[-1]["end_ms"]]):
        raise ValueError(f"Cached test scores differ from the frozen plan: {path}")
    for name in ("video_scores", "audio_scores"):
        value = payload[name]
        if value.shape != (len(rows), 1) or not torch.isfinite(value).all() or not ((value >= 0) & (value <= 1)).all():
            raise ValueError(f"Invalid cached {name}: {path}")
    for name in ("video_usable", "audio_usable"):
        if payload[name].dtype != torch.bool or payload[name].shape != (len(rows),):
            raise ValueError(f"Invalid cached {name}: {path}")
    if not math.isfinite(payload["seconds"]) or payload["seconds"] < 0:
        raise ValueError(f"Invalid cached processing time: {path}")
    return payload


def evaluate_completed(dataset, recipe, plan, run_id):
    size = runner.read_json(BUDGET)["windows_per_checkpoint"]
    group, parts, seconds = {}, [], 0.
    for index, source in enumerate(plan["videos"]):
        rows = schedule(source, recipe)
        group[source["video_path"]] = rows
        for offset in range(0, len(rows), size):
            payload = read_cache(cache_path(index, offset), run_id, rows[offset:offset + size])
            parts.append(payload)
            seconds += payload["seconds"]
    # No further selection or fitting occurs after this point.
    labels = dataset / audio.video_control.toml("task.toml")["dataset"]["test_manifest"]
    truth = validation_annotations(labels, group, ["Goal"])
    if sum(map(len, truth["Goal"].values())) != 42:
        raise ValueError("Test Goal support differs from the reserved panel")
    video = torch.cat([p["video_scores"] for p in parts]).numpy()
    sound = torch.cat([p["audio_scores"] for p in parts]).numpy()
    video_usable = torch.cat([p["video_usable"] for p in parts]).numpy()[:, None]
    audio_usable = torch.cat([p["audio_usable"] for p in parts]).numpy()[:, None]
    weight = recipe["audio_weight"]
    fusion = np.where(audio_usable, (1 - weight) * video + weight * sound, video)
    by_video = {name: rows[0]["match_id"] for name, rows in group.items()}
    results, selected = {}, {}
    for mode, scores in (("video", video), ("fusion", fusion)):
        candidates = audio.candidates(group, scores, video_usable)
        threshold = recipe["thresholds"][mode]
        results[mode] = summarize({"Goal": candidates}, truth, {"Goal": threshold}, recipe["deltas"], by_video)
        selected[mode] = [row for row in candidates if row["score"] >= threshold]
    runner.atomic_json(WORK / "events.json", {"identity": run_id, "events": selected})
    runner.atomic_json(REPORT, {"identity": run_id, "recipe_sha256": plan["recipe_sha256"], "results": results,
        "events_sha256": runner.digest(WORK / "events.json"), "windows": len(video),
        "unavailable_video_windows": int((~video_usable).sum()),
        "unavailable_audio_windows": int((~audio_usable).sum()), "shared_inference_seconds": seconds})
    print(f"Stage complete: {REPORT}", flush=True)


def run(minutes, resume):
    dataset, recipe, plan = frozen_inputs()
    run_id = audio.baseline.extractors.identity(plan)
    budget = runner.read_json(BUDGET)
    with runner.locked_session(WORK, resume):
        if REPORT.exists():
            report = runner.read_json(REPORT)
            if report["identity"] != run_id:
                raise ValueError("Saved results belong to a different test recipe")
            print(f"Already completed: {REPORT}")
            return
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the manual test run")
        guard = runner.Budget(budget, minutes, work=WORK, budget_file=BUDGET)
        try:
            guard.check(boundary=True)
            audio.seed_everything(recipe["seed"])
            device = torch.device("cuda")
            if torch.cuda.get_device_name() != runner.read_json(audio.WORK / "plan.json")["environment"]["gpu"]:
                raise ValueError("GPU differs from the measured pilot")
            config = audio.video_control.toml("video-extractors.toml")
            profile = audio.video_control.toml("video-preprocessing.toml")
            weights = runner.read_json(ROOT / "configs/video-weights.json")[bench.FAMILY]
            model = bench.FrozenVideoExtractor(bench.FAMILY, ROOT / weights["path"], weights["sha256"]).to(device)
            head = bench.load_head(bench.GoalWithContext(model.feature_dim), audio.video_control.WORK,
                                   "video", recipe, device)
            sound = bench.load_head(audio.GoalAudio(), audio.WORK, "audio", recipe, device)
            size, completed = budget["windows_per_checkpoint"], 0
            total = sum(len(schedule(source, recipe)) for source in plan["videos"])
            for index, source in enumerate(plan["videos"]):
                rows = schedule(source, recipe)
                path = dataset / source["video_path"]
                for offset in range(0, len(rows), size):
                    guard.check(boundary=True)
                    chunk = rows[offset:offset + size]
                    target = cache_path(index, offset)
                    if target.exists():
                        read_cache(target, run_id, chunk)
                    else:
                        started = time.perf_counter()
                        video, video_usable = video_scores(path, chunk, model, head, config, profile, guard)
                        spectra, audio_usable = audio.extract(path, chunk, audio.LogMel(), guard)
                        scores = audio.score_audio(sound, spectra, audio_usable, 64, guard)
                        payload = {"identity": run_id, "video": source["video_path"],
                            "bounds": [chunk[0]["start_ms"], chunk[-1]["end_ms"]],
                            "video_scores": video, "audio_scores": scores,
                            "video_usable": video_usable, "audio_usable": audio_usable,
                            "seconds": time.perf_counter() - started}
                        guard.cache_write(target, payload)
                    completed += len(chunk)
                    print(f"Test: {completed}/{total} windows; half {index + 1}/24", flush=True)
            guard.check(boundary=True)
            evaluate_completed(dataset, recipe, plan, run_id)
        except runner.StopRun as error:
            print(str(error), flush=True)
        finally:
            guard.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--check", action="store_true")
    action.add_argument("--resume", action="store_true")
    parser.add_argument("--session-minutes", type=float)
    args = parser.parse_args()
    if not (args.prepare or args.check) and (args.session_minutes is None or not math.isfinite(args.session_minutes)
                                           or args.session_minutes <= 0):
        parser.error("Specify positive --session-minutes")
    runner.torch = torch
    torch.set_num_threads(1 if args.prepare or args.check else 2)
    if args.prepare or args.check:
        _, recipe, plan = prepare()
        if args.prepare:
            WORK.mkdir(parents=True, exist_ok=True)
            with runner.locked_session(WORK, False):
                runner.frozen_json(RECIPE, recipe)
                runner.frozen_json(PLAN, plan)
        print(f"Audio weight: {recipe['audio_weight']}; thresholds: {recipe['thresholds']}")
        print(f"24 halves, {plan['source_seconds'] / 3600:.2f} source hours; "
              f"linear estimate {plan['expected_inference_seconds'] / 3600:.2f} hours")
        print("Development recipe and reserved panel verified. Test predictions have not been computed.")
        return
    run(args.session_minutes, args.resume)


if __name__ == "__main__":
    main()
