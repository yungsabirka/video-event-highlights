"""Time the trained Goal detectors on both halves of one local validation match."""

import argparse
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

import run_sai_goal_audio as audio
from run_sai_goal_long_context import FAMILY, GoalWithContext, context_plan, toml
from video_event_highlights.features.native_batch import extract_native_batch_device
from video_event_highlights.features.preprocessing_reuse import SpatialFrameReuse
from video_event_highlights.features.video_models import FrozenVideoExtractor, subclip_bounds
from video_event_highlights.inference.events import context_intervals
from video_event_highlights.video.decoder import DecodeError
from video_event_highlights.video.export import export_clip, probe
from video_event_highlights.video.sequential import SequentialWindows

ROOT, runner = audio.ROOT, audio.runner
WORK = ROOT / "runs/sai-goal-speed"
MATCH = "england_epl/2015-2016/2015-09-26 - 17-00 Manchester United 3 - 0 Sunderland"
MODES = ("video", "fusion")
VIDEO_WORK = audio.video_control.WORK
BIN = ROOT / ".tools/ffmpeg/bin"


class Guard:
    def __init__(self, folder):
        self.pause = folder / "pause.request"

    def check(self):
        if self.pause.exists():
            raise runner.StopRun("Paused. The current half can be restarted with --resume.")


def fixture():
    source = ROOT / "runs/sai-quality-scale/additional-validation-plan.json"
    blocks = runner.read_json(source)["chunks"]
    grouped = {half: [row for block in blocks for row in block
                      if row["match_id"] == MATCH and row["half"] == half] for half in (1, 2)}
    for half, rows in grouped.items():
        if (not rows or len({row["video_path"] for row in rows}) != 1 or rows[0]["start_ms"] != 0
                or rows[-1]["end_ms"] != rows[0]["duration_ms"]
                or any(a["start_ms"] >= b["start_ms"] for a, b in zip(rows, rows[1:]))):
            raise ValueError(f"Expected the frozen full-half schedule for half {half}")
    video = runner.read_json(VIDEO_WORK / "comparison.json")
    combined = runner.read_json(audio.WORK / "comparison.json")
    combined_plan = runner.read_json(audio.WORK / "plan.json")
    if (audio.baseline.extractors.identity(combined_plan) != combined["identity"]
            or combined_plan["control"] != video["identity"]
            or combined["results"]["video_only"] != video["results"]["context_16s"]):
        raise ValueError("Audio and video references do not match")
    fusion = combined["results"]["video_plus_audio"]["folds"][MATCH]
    task = toml("task.toml")
    weights = ROOT / "configs/video-weights.json"
    hashes = (Path(__file__), source, weights, ROOT / "configs/video-extractors.toml",
              ROOT / "configs/video-preprocessing.toml", ROOT / "configs/task.toml",
              Path(audio.__file__), Path(audio.video_control.__file__),
              ROOT / "src/video_event_highlights/video/sequential.py",
              ROOT / "src/video_event_highlights/features/video_models.py",
              ROOT / "src/video_event_highlights/video/export.py")
    plan = {
        "match": MATCH, "halves": {str(i): rows[0]["video_path"] for i, rows in grouped.items()},
        "provenance": {path.relative_to(ROOT).as_posix(): runner.digest(path) for path in hashes},
        "models": {"video": video["weights_sha256"], "audio": combined["weights_sha256"]},
        "runs": {"video": video["identity"], "audio": combined["identity"]},
        "audio_weight": fusion["audio_weight"],
        "thresholds": {"video": combined["results"]["video_only"]["folds"][MATCH]["max_f1"]["threshold"],
                       "fusion": fusion["max_f1"]["threshold"]},
        "context_ms": [task["highlights"]["context_before_ms"], task["highlights"]["context_after_ms"]],
        "environment": {"torch": str(torch.__version__), "pyav": audio.av.__version__,
                        "numpy": np.__version__},
    }
    return ROOT / task["dataset"]["root"], grouped, plan, runner.read_json(weights)[FAMILY]


def native_plan(rows, recipe):
    _, outer = context_plan([rows], recipe)
    central = [subclip_bounds(r["start_ms"], r["end_ms"], recipe) for r in rows]
    unique = sorted({interval for slots in central for interval in slots})
    extras = sorted({job[:2] for pair in outer for job in pair if job is not None and job[2] is None})
    by_interval = {interval: index + 1 for index, interval in enumerate(unique + extras)}
    indices = []
    for center, (left, right) in zip(central, outer, strict=True):
        intervals = [left[:2] if left else None, *center, right[:2] if right else None]
        indices.append([by_interval.get(interval, 0) for interval in intervals])
    return unique, extras, torch.tensor(indices)


@torch.inference_mode()
def score_video(path, rows, duration, model, head, config, profile, device, guard, progress=True):
    recipe = config[FAMILY]
    central, extras, indices = native_plan(rows, recipe)
    bank = torch.zeros((1 + len(central) + len(extras), model.feature_dim), device=device)
    missing = torch.zeros(len(bank), dtype=torch.bool, device=device)
    missing[0] = True
    reuse = SpatialFrameReuse(config, FAMILY, profile["max_cache_bytes"])

    def store(index, clip, preprocess):
        bank[index:index + 1] = extract_native_batch_device(model, [preprocess(clip)])

    with SequentialWindows(path, central, duration, recipe["frames"]) as decoder:
        for index, clip in enumerate(decoder, 1):
            if index % 32 == 1:
                guard.check()
            store(index, clip, reuse)
            if progress and (index % 256 == 0 or index == len(central)):
                print(f"  SlowFast: {index}/{len(central)} unique central subclips", flush=True)
        decoded = decoder.decoded_frames
    for index, interval in enumerate(extras, len(central) + 1):
        guard.check()
        with SequentialWindows(path, [interval], duration, recipe["frames"]) as decoder:
            try:
                (clip,) = decoder
            except DecodeError as error:
                if str(error) != "No frame within requested timestamp tolerance":
                    raise
                missing[index] = True
            else:
                store(index, clip, SpatialFrameReuse(config, FAMILY, profile["max_cache_bytes"]))
            decoded += decoder.decoded_frames
    if not torch.isfinite(bank).all():
        raise ValueError("Nonfinite SlowFast embeddings")
    result = []
    for block in indices.to(device).split(16):
        guard.check()
        result.append(head(bank[block], missing[block]).sigmoid())
    probabilities = torch.cat(result).cpu().numpy().astype(np.float64)
    if not np.isfinite(probabilities).all():
        raise ValueError("Nonfinite Goal scores")
    return probabilities, {"central_unique": len(central), "outer_only": len(extras),
                           "outer_unavailable": int(missing.sum()) - 1, "decoded_video_frames": decoded}


def load_head(model, folder, key, plan, device):
    path = folder / "best.pt"
    if runner.digest(path) != plan["models"][key]:
        raise ValueError(f"{key} checkpoint hash differs")
    checkpoint = runner.load_tensor(path)
    if checkpoint["identity"] != plan["runs"][key]:
        raise ValueError(f"{key} checkpoint belongs to another run")
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval().to(device)


def save_clips(path, rows, duration, scores, threshold, output, context, guard):
    events = [event for event in audio.candidates({rows[0]["video_path"]: rows}, scores)
              if event["score"] >= threshold]
    intervals = context_intervals(events, duration, *context)
    for i, interval in enumerate(intervals, 1):
        guard.check()
        name = f"goal-{i:02d}.mp4"
        result = export_clip(path, output / name, interval["start_ms"], interval["end_ms"],
                             BIN / "ffmpeg.exe", BIN / "ffprobe.exe")
        interval.update(file=name, exported=result)
    runner.atomic_json(output / "events.json", {"events": events, "clips": intervals})
    return len(events), len(intervals)


def measure_half(dataset, rows, plan, weights, mode, output, guard):
    started = time.perf_counter()
    path = dataset / rows[0]["video_path"]
    info = probe(path, BIN / "ffprobe.exe")
    duration = rows[0]["duration_ms"]
    if path.stat().st_mtime_ns != rows[0]["source_mtime_ns"] or abs(info["duration_ms"] - duration) > 1:
        raise ValueError("Validation source differs from the frozen fixture")
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    config = toml("video-extractors.toml")
    profile = toml("video-preprocessing.toml")
    model = FrozenVideoExtractor(FAMILY, ROOT / weights["path"], weights["sha256"]).to(device)
    head = load_head(GoalWithContext(model.feature_dim), VIDEO_WORK, "video", plan, device)
    audio_head = load_head(audio.GoalAudio(), audio.WORK, "audio", plan, device) if mode == "fusion" else None
    after_startup = time.perf_counter()
    video, counters = score_video(path, rows, duration, model, head, config, profile, device, guard)
    after_video = time.perf_counter()
    scores = video
    if audio_head is not None:
        print("  Audio: computing log-mel and Goal scores", flush=True)
        spectra, usable = audio.extract(path, rows, audio.LogMel(), guard)
        probs = audio.score_audio(audio_head, spectra, usable, 64, guard).numpy()
        weight = plan["audio_weight"]
        scores = np.where(usable.numpy()[:, None], (1 - weight) * video + weight * probs, video)
        counters["usable_audio_windows"] = int(usable.sum())
    after_audio = time.perf_counter()
    events, clips = save_clips(path, rows, duration, scores, plan["thresholds"][mode], output, plan["context_ms"], guard)
    elapsed = time.perf_counter() - started
    runner.atomic_bytes(output / "scores.pt", runner.tensor_bytes({"video": torch.from_numpy(video),
                                                                   "prediction": torch.from_numpy(scores)}))
    return {"source_seconds": duration / 1000, "seconds": elapsed, "rtf": elapsed / (duration / 1000),
            "timings": {"startup": after_startup - started, "video": after_video - after_startup,
                        "audio": after_audio - after_video, "postprocess_export": elapsed - (after_audio - started)},
            "windows": len(rows), "events": events, "clips": clips, "counters": counters,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()}


def report_mode(folder, plan_id, mode, halves):
    completed = {str(half): runner.read_json(folder / f"half-{half}/result.json")
                 for half in halves if (folder / f"half-{half}/result.json").is_file()}
    if any(result["identity"] != plan_id or result["mode"] != mode for result in completed.values()):
        raise ValueError("Saved benchmark halves belong to a different recipe")
    if len(completed) != 2:
        return
    duration = sum(r["source_seconds"] for r in completed.values())
    elapsed = sum(r["seconds"] for r in completed.values())
    runner.atomic_json(folder / "summary.json", {"identity": plan_id, "mode": mode, "halves": completed,
        "source_seconds": duration, "seconds": elapsed, "rtf": elapsed / duration,
        "clips": sum(r["clips"] for r in completed.values())})
    print(f"{mode} complete: {elapsed:.1f}s, RTF {elapsed/duration:.3f}", flush=True)


def report_pair(plan_id):
    paths = {mode: WORK / mode / "summary.json" for mode in MODES}
    if not all(path.is_file() for path in paths.values()):
        return
    results = {mode: runner.read_json(path) for mode, path in paths.items()}
    video, fusion = (results[mode] for mode in MODES)
    if (any(r["identity"] != plan_id or r["mode"] != mode for mode, r in results.items())
            or video["source_seconds"] != fusion["source_seconds"]):
        raise ValueError("Saved benchmarks belong to different fixtures")
    deltas = []
    for half in (1, 2):
        a, b = (runner.load_tensor(WORK / mode / f"half-{half}/scores.pt")["video"] for mode in MODES)
        deltas.append(float((a - b).abs().max()))
    runner.atomic_json(WORK / "comparison.json", {"identity": plan_id, "results": results,
        "fusion_minus_video_seconds": fusion["seconds"] - video["seconds"],
        "fusion_audio_seconds": sum(r["timings"]["audio"] for r in fusion["halves"].values()),
        "repeated_video_score_max_abs_delta": max(deltas)})
    print(f"Stage complete: {WORK / 'comparison.json'}", flush=True)


def check(dataset, grouped, plan, weights):
    rows = grouped[1][20:22]
    path = dataset / rows[0]["video_path"]
    config = toml("video-extractors.toml")
    recipe = config[FAMILY]
    central, extra, indices = native_plan(rows, recipe)
    assert indices.shape == (len(rows), 6) and len(set(central + extra)) == len(central) + len(extra)
    assert indices[:, 1:5].ne(0).all()
    assert all((BIN / name).is_file() for name in ("ffmpeg.exe", "ffprobe.exe"))
    assert runner.digest(ROOT / weights["path"]) == weights["sha256"]
    for half in grouped.values():
        source = dataset / half[0]["video_path"]
        assert source.stat().st_mtime_ns == half[0]["source_mtime_ns"]
        assert abs(probe(source, BIN / "ffprobe.exe")["duration_ms"] - half[0]["duration_ms"]) <= 1
        native, outer, mapping = native_plan(half, recipe)
        assert mapping.shape == (len(half), 6) and mapping[:, 1:5].ne(0).all()
        assert len(native) + len(outer) == len(set(native + outer))
        print(f"Half {half[0]['half']}: {half[0]['duration_ms'] / 1000:.3f}s, {len(half)} windows, "
              f"{len(native)} central intervals and {len(outer)} outer-only intervals")

    class SmokeExtractor(torch.nn.Module):
        feature_dim = recipe["feature_dim"]

        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()), requires_grad=False)

        def backbone(self, inputs):
            return inputs[-1].mean().expand(1, self.feature_dim)

    device = torch.device("cpu")
    head = load_head(GoalWithContext(recipe["feature_dim"]), VIDEO_WORK, "video", plan, device)
    sound = load_head(audio.GoalAudio(), audio.WORK, "audio", plan, device)
    with tempfile.TemporaryDirectory(prefix="goal-speed-check-", dir=ROOT) as temporary:
        output = Path(temporary)
        guard = Guard(output)
        duration = rows[0]["duration_ms"]
        scores, counters = score_video(path, rows, duration, SmokeExtractor().eval(), head, config,
                                       toml("video-preprocessing.toml"), device, guard, progress=False)
        assert scores.shape == (len(rows), 1) and counters["central_unique"] == len(central)
        spectra, usable = audio.extract(path, rows, audio.LogMel(), guard)
        predictions = audio.score_audio(sound, spectra, usable, 64, guard)
        assert usable.all() and predictions.shape == scores.shape
        assert save_clips(path, rows, duration, scores, 0., output, (1000, 1000), guard) == (1, 1)
    print(f"Full fixture ({sum(map(len, grouped.values()))} windows) and short CPU decode/audio/MP4 smoke verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--half", type=int, choices=(1, 2))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not args.check and args.mode is None:
        parser.error("Select --mode video or --mode fusion")
    torch.set_num_threads(1 if args.check else 2)
    runner.torch = torch
    dataset, grouped, plan, weights = fixture()
    if args.check:
        check(dataset, grouped, plan, weights)
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the manual speed benchmark")
    audio.seed_everything(42)
    plan["environment"]["gpu"] = torch.cuda.get_device_name()
    plan_id = audio.baseline.extractors.identity(plan)
    folder = WORK / args.mode
    folder.mkdir(parents=True, exist_ok=True)
    with runner.locked_session(WORK, args.resume):
        runner.frozen_json(WORK / "plan.json", plan)
        guard = Guard(WORK)
        try:
            for half in (args.half,) if args.half else grouped:
                guard.check()
                destination = folder / f"half-{half}"
                if destination.exists():
                    saved = runner.read_json(destination / "result.json")
                    if saved["identity"] != plan_id or saved["mode"] != args.mode or saved["half"] != half:
                        raise ValueError("Saved benchmark result has different provenance")
                    print(f"{args.mode}: half {half} already completed", flush=True)
                    continue
                print(f"{args.mode}: starting half {half} ({len(grouped[half])} windows)", flush=True)
                with tempfile.TemporaryDirectory(prefix=f"half-{half}-", dir=folder) as temporary:
                    output = Path(temporary) / "result"
                    output.mkdir()
                    result = measure_half(dataset, grouped[half], plan, weights, args.mode, output, guard)
                    runner.atomic_json(output / "result.json", {**result, "half": half, "mode": args.mode,
                                                               "identity": plan_id})
                    output.rename(destination)
                print(f"  Half {half}: {result['seconds']:.1f}s, RTF {result['rtf']:.3f}, {result['clips']} clips",
                      flush=True)
            report_mode(folder, plan_id, args.mode, grouped)
            report_pair(plan_id)
        except runner.StopRun as error:
            print(str(error), flush=True)


if __name__ == "__main__":
    main()
