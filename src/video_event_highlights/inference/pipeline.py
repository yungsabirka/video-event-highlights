"""Local prototype: video -> window scores -> points -> merged context clips."""

import json
import ctypes
import sys
import time
import tomllib
from contextlib import nullcontext
from pathlib import Path

import torch

from .events import windows, select_events, context_intervals
from ..data.clips import transform_frames
from ..data.protocol import sha256, write_json
from ..features.cache import FeatureCache, fingerprint
from ..features.resnet import FrozenResNet18
from ..models.pooling import PoolingHead, temporal_mean
from ..models.temporal_transformer import TemporalTransformer
from ..training.config import local_path
from ..training.state import seed_everything
from ..training.tracking import LocalRun
from ..video.decoder import decode_clip
from ..video.export import probe, export_clip
from ..video.sequential import SequentialWindows
from .reuse import ResNetFrameReuse


def peak_process_working_set():
    """Windows peak RSS of the actual interpreter, excluding FFmpeg children."""
    if sys.platform != "win32":
        return None
    class Memory(ctypes.Structure):
        _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
            'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
            'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
    memory = Memory(); memory.cb = ctypes.sizeof(memory)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(memory), memory.cb):
        raise ctypes.WinError()
    return memory.PeakWorkingSetSize


def calibrate(target, probability, grid):
    thresholds = []
    for k in range(target.shape[1]):
        options = []
        truth = target[:, k].bool()
        for threshold in grid:
            prediction = probability[:, k] >= threshold
            tp = int((prediction & truth).sum())
            denominator = int(prediction.sum()+truth.sum())
            options.append((2*tp/denominator if denominator else 0., threshold))
        thresholds.append(max(options)[1])
    return thresholds


def analyse_video(root: Path, video: Path, output: Path, config_path: Path, start_seconds=0., duration_seconds=None):
    end_to_end_started = time.perf_counter()
    if not video.is_file() or start_seconds < 0 or duration_seconds is not None and duration_seconds <= 0:
        raise ValueError("Invalid video or analysis interval")
    if output.exists():
        raise ValueError("Choose a new output directory to preserve existing results")
    config = tomllib.loads(config_path.read_text())
    seed_everything(42); torch.set_num_threads(config["cpu_threads"])
    task = tomllib.loads((root/"configs/task.toml").read_text())
    protocol = tomllib.loads((root/"configs/protocol.toml").read_text())
    inputs = tomllib.loads((root/"configs/resnet18-input.toml").read_text())
    weights = json.loads((root/"configs/resnet18-weights.json").read_text())
    run = local_path(root, config["checkpoint_run"])
    resolved = json.loads((run/"resolved.json").read_text())
    expected = resolved["execution_sha256"]
    if fingerprint(resolved["provenance"]) != expected:
        raise ValueError("Training provenance fingerprint mismatch")
    checkpoint = torch.load(run/"best.pt", map_location="cpu", weights_only=True)
    if checkpoint["config_sha256"] != expected:
        raise ValueError("Checkpoint/provenance mismatch")
    cache_folder = local_path(root, resolved["config"]["cache_directory"])
    if sha256(cache_folder/"index.json") != resolved["provenance"]["cache_index_sha256"]:
        raise ValueError("Training cache changed")
    index = json.loads((cache_folder/"index.json").read_text())
    identity = index["identity"]
    manifest_checks = json.loads((root/"experiments/manifests/soccernet-v1/checks.json").read_text())
    for name in ("configs/task.toml", "configs/protocol.toml"):
        if sha256(root/name) != manifest_checks["input_sha256"][name]:
            raise ValueError("Task/protocol changed since training")
    if sha256(root/"experiments/manifests/soccernet-v1/checks.json") != identity["manifest_sha256"]["checks.json"]:
        raise ValueError("Manifest provenance changed")
    if sha256(root/"configs/resnet18-input.toml") != identity["input_config_sha256"] or weights["sha256"] != identity["weights_sha256"]:
        raise ValueError("Input recipe or pretrained weights differ from training")
    for name, digest in identity["code_sha256"].items():
        if sha256(root/"src/video_event_highlights"/name) != digest:
            raise ValueError("Feature implementation changed since training")
    classes = task["task"]["classes"]
    if resolved["config"]["num_outputs"] != len(classes):
        raise ValueError("Task output count changed")
    device = torch.device(config["device"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    temporal = resolved["config"].get("architecture") == "temporal_transformer"
    head = (TemporalTransformer(**resolved["config"]["model"]) if temporal else PoolingHead()).to(device)
    head.load_state_dict(checkpoint["model"]); head.eval()
    valid = FeatureCache(cache_folder, identity, "valid")
    vx, vy, vm = [], [], []
    for i in range(len(valid)):
        item = valid[i]
        vx.append(item["features"] if temporal else temporal_mean(item["features"][None], item["padded"][None])[0])
        vy.append(item["target"]); vm.append(item["padded"])
    with torch.inference_mode():
        valid_x = torch.stack(vx).to(device)
        logits = head(valid_x, torch.stack(vm).to(device)) if temporal else head(valid_x)
        thresholds = calibrate(torch.stack(vy), logits.sigmoid().cpu(), config["calibration_grid"])
    ffmpeg, ffprobe = [root/f".tools/ffmpeg/bin/{name}.exe" for name in ("ffmpeg", "ffprobe")]
    info = probe(video, ffprobe)
    start = round(start_seconds*1000)
    end = info["duration_ms"] if duration_seconds is None else min(info["duration_ms"], start+round(duration_seconds*1000))
    schedule = windows(start, end, task["window"]["duration_ms"], task["window"]["inference_stride_ms"])
    extractor = FrozenResNet18(local_path(root, weights["path"]), weights["sha256"]).to(device)
    output.mkdir(parents=True)
    calibration = {"source": "32_pilot_validation_windows_only_optimistic", "classes": classes,
                   "thresholds": thresholds, "grid": config["calibration_grid"], "checkpoint_sha256": sha256(run/"best.pt")}
    write_json(output/"calibration.json", calibration)
    started = time.perf_counter(); rows = []
    timings = {"startup": started-end_to_end_started, "decode": 0., "transform": 0., "extract": 0., "head": 0.}
    accelerated = config.get("sequential_decode", True)
    intervals_requested = [(a, a+task["window"]["duration_ms"]) for a, _ in schedule]
    decoder = SequentialWindows(video, intervals_requested, end, inputs["frames"],
                                inputs["decoder_max_timestamp_error_ms"], inputs["decoder_threads"]) if accelerated else None
    reuse = ResNetFrameReuse(extractor, inputs, config["frame_batch_size"]) if accelerated else None
    decoded_frames = 0
    with decoder if accelerated else nullcontext():
        iterator = iter(decoder) if accelerated else iter(
            decode_clip(video, a, b, end, inputs["frames"], inputs["decoder_max_timestamp_error_ms"],
                        inputs["decoder_threads"]) for a, b in intervals_requested)
        for i, (a, b) in enumerate(schedule):
            tick = time.perf_counter(); clip = next(iterator)
            timings["decode"] += time.perf_counter()-tick
            decoded_frames += clip.decoded_frames if not accelerated else 0
            if accelerated:
                features = reuse(clip)
            else:
                tick = time.perf_counter(); frames = transform_frames(clip.frames, inputs)
                timings["transform"] += time.perf_counter()-tick
                tick = time.perf_counter(); features = extractor(frames, config["frame_batch_size"])
                timings["extract"] += time.perf_counter()-tick
            tick = time.perf_counter()
            with torch.inference_mode():
                mask = torch.tensor(clip.padded)[None]
                logits = head(features[None].to(device), mask.to(device)) if temporal else head(temporal_mean(features[None], mask).to(device))
                scores = logits.sigmoid()[0].cpu().tolist()
            timings["head"] += time.perf_counter()-tick
            rows.append({"start_ms": a, "end_ms": b, "scores": scores})
            if (i+1) % 128 == 0: print(f"analysed {i+1}/{len(schedule)} windows", flush=True)
    if accelerated:
        timings.update(reuse.seconds)
        decoded_frames = decoder.decoded_frames
    tick = time.perf_counter()
    events = select_events(rows, classes, thresholds, protocol["postprocessing"]["same_class_min_distance_ms"])
    intervals = context_intervals(events, info["duration_ms"], task["highlights"]["context_before_ms"], task["highlights"]["context_after_ms"])
    timings["postprocess"] = time.perf_counter()-tick
    tick = time.perf_counter()
    clips = []
    for i, interval in enumerate(intervals):
        destination = output/f"clip-{i+1:03d}.mp4"
        exported = export_clip(video, destination, interval["start_ms"], interval["end_ms"], ffmpeg, ffprobe,
                               config["ffmpeg_preset"], config["ffmpeg_crf"])
        clips.append({**interval, "file": destination.name, "actual_duration_ms": exported["duration_ms"]})
    timings["export"] = time.perf_counter()-tick
    report = {"ok": True, "prototype": "trained_on_64_windows_not_final_quality", "video": str(video.resolve()),
              "head_architecture": "transformer" if temporal else "pooling",
              "video_duration_ms": info["duration_ms"], "analysis_start_ms": start, "analysis_end_ms": end,
              "video_width": info["width"], "video_height": info["height"],
              "windows": len(rows), "classes": classes, "events": events, "clips": clips,
              "thresholds": thresholds, "checkpoint_sha256": calibration["checkpoint_sha256"],
              "config_sha256": sha256(config_path), "elapsed_seconds": time.perf_counter()-started,
              "sequential_decode": accelerated, "timing_seconds": timings,
              "decoded_frames": decoded_frames,
              "extracted_frames": reuse.extracted_frames if accelerated else len(rows)*inputs["frames"],
              "reused_frames": reuse.reused_frames if accelerated else 0,
              "peak_retained_rgb_frames": decoder.peak_retained_frames if accelerated else inputs["frames"],
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
              "context_bounds": "full_source_video_may_extend_beyond_analysis_range"}
    write_json(output/"window_scores.json", rows)
    write_json(output/"events.json", report)
    with LocalRun(root/"runs/mlflow", "video-prototype", f"{report['head_architecture']}-single-video") as tracked:
        tracked.client.set_tag(tracked.run_id, "scope", "pilot_model_prototype_not_quality_evaluation")
        tracked.param("checkpoint_sha256", report["checkpoint_sha256"])
        tracked.metric("windows", len(rows)); tracked.metric("events", len(events))
        for name in ("events.json", "calibration.json", "window_scores.json"):
            tracked.client.log_artifact(tracked.run_id, str(output/name))
    report["end_to_end_seconds"] = time.perf_counter()-end_to_end_started
    report["real_time_factor"] = report["end_to_end_seconds"]/((end-start)/1000)
    report["timing_scope"] = "function entry through export and local tracking; excludes Python imports/process startup"
    report["peak_process_working_set_bytes"] = peak_process_working_set()
    write_json(output/"events.json", report)
    # Replace the preliminary tracking artifact with the final timing/memory report.
    tracked.client.log_artifact(tracked.run_id, str(output/"events.json"))
    return report
