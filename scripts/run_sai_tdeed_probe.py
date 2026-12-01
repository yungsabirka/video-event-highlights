"""Manual H10 batch-one inference capacity probe; no training or event metrics."""
import argparse
from contextlib import nullcontext
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import tomllib

import cv2
import numpy as np
import torch

import run_sai19 as runner
import tdeed_reference_runtime as runtime
from video_event_highlights.video.decoder import decode_clip

ROOT = runtime.ROOT
WORK = ROOT / "runs/sai-tdeed-probe"
BUDGET = ROOT / "configs/tdeed-probe-budget.json"


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def prepare():
    verified = runtime.verified_preparation()
    budget = runtime.read_json(BUDGET)
    parent_path = ROOT / "runs/sai-backbone-full/plan.json"
    parent = runtime.read_json(parent_path)
    video = parent["half_order"]["calibration"][0]
    row = parent["validation_rows"]["calibration"][video][0]
    confirmation = runtime.read_json(ROOT / "experiments/manifests/quality-cycle/confirmation-valid.json")
    if row["split"] != "valid" or row["match_id"] in confirmation["matches"]:
        raise ValueError("Probe may use an existing calibration half only")
    task_path = ROOT / "configs/task.toml"
    dataset = ROOT / tomllib.loads(task_path.read_text(encoding="utf-8"))["dataset"]["root"]
    source = (dataset / video).resolve()
    if not source.is_relative_to(dataset.resolve()):
        raise ValueError("Video path escaped dataset root")
    if source.stat().st_size != row["bytes"] or source.stat().st_mtime_ns != row["source_mtime_ns"]:
        raise ValueError("Calibration video changed")
    step, frames = budget["sample_interval_ms"], budget["clip_frames"]
    start = budget["first_sample_ms"] - step // 2
    end = start + frames * step
    if start < 0 or end > row["duration_ms"] or frames != 100 or budget["batch_size"] != 1:
        raise ValueError("Invalid fixed-size T-DEED probe interval")
    paths = [Path(__file__), ROOT / "scripts/tdeed_reference_runtime.py", BUDGET,
             ROOT / "scripts/verify_sai_tdeed_cpu.py", ROOT / "tests/test_tdeed_probe.py",
             ROOT / "src/video_event_highlights/video/decoder.py", ROOT / "scripts/run_sai19.py",
             task_path, parent_path, ROOT / "experiments/manifests/quality-cycle/confirmation-valid.json"]
    plan = {
        "hypothesis": "H10", "phase": "inference_resource_probe_only", "budget": budget,
        "preparation": verified[-1], "expected_gpu": parent["environment"]["gpu"],
        "torch": verified[1]["torch"], "torchvision": verified[1]["torchvision"],
        "environment": {"python": sys.version, "numpy": np.__version__,
                        "av": importlib.metadata.version("av"), "opencv": cv2.__version__},
        "video": {k: row[k] for k in ("video_path", "match_id", "split", "duration_ms", "bytes", "source_mtime_ns")},
        "dataset_root": dataset.relative_to(ROOT).as_posix(),
        "decode_interval_ms": [start, end],
        "requested_sample_times_ms": [budget["first_sample_ms"] + i * step for i in range(frames)],
        "preprocessing": "RGB uint8, cv2.INTER_LINEAR resize full frame to 398x224, raw float32 0..255 at model input; internal model normalization",
        "precision": "FP32 weights in both cases; FP16 case uses torch.autocast(cuda,float16), no TF32, no TTA",
        "determinism": "seed42, strict algorithms, cudnn benchmark off, CUBLAS_WORKSPACE_CONFIG=:4096:8",
        "scope": "One calibration clip, same input repeated. Capacity/precision diagnostics only, no Goal quality claim or full-match speed claim. End-to-end timing includes input validation/hashing, excludes output serialization",
        "coverage_projection": "100*480ms=48s nominal clip; with 50-frame overlap each interior clip adds 24s. Decode timings are independent seeks, not sequential full-match throughput",
        "cpu_temperature": "Not measured by this script; one CPU thread, decoder thread and OpenCV thread. Existing thermal settings unchanged",
        "test_used": False, "confirmation_panel_used": False, "training": False,
        "provenance": {path.relative_to(ROOT).as_posix(): runner.digest(path) for path in paths},
    }
    return verified, plan


def pixels_to_tensor(frames, resize_wh):
    import cv2
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("Expected uint8 RGB frames")
    cv2.setNumThreads(1)
    resized = np.stack([cv2.resize(frame, tuple(resize_wh), interpolation=cv2.INTER_LINEAR) for frame in frames])
    # Preserve uint8 until the GPU transfer; never pre-normalize a T-DEED input.
    return torch.from_numpy(resized).permute(0, 3, 1, 2).contiguous().unsqueeze(0)


def input_clip(plan):
    row = plan["video"]
    path = ROOT / plan["dataset_root"] / row["video_path"]
    if path.stat().st_size != row["bytes"] or path.stat().st_mtime_ns != row["source_mtime_ns"]:
        raise ValueError("Probe video changed during the session")
    started = time.monotonic()
    clip = decode_clip(path, *plan["decode_interval_ms"], row["duration_ms"],
                       count=100, max_error_ms=plan["budget"]["max_timestamp_error_ms"],
                       threads=plan["budget"]["decoder_threads"])
    if any(clip.padded) or not np.allclose(clip.requested_ms, plan["requested_sample_times_ms"], atol=1e-7, rtol=0):
        raise ValueError("Unexpected probe padding or sample schedule")
    tensor = pixels_to_tensor(clip.frames, plan["budget"]["resize_wh"])
    return tensor, {
        "decode_resize_seconds": time.monotonic() - started, "decoded_frames": clip.decoded_frames,
        "requested_ms": clip.requested_ms, "actual_ms": clip.actual_ms,
        "max_timestamp_error_ms": max(abs(a-b) for a, b in zip(clip.requested_ms, clip.actual_ms)),
        "input_sha256": hashlib.sha256(tensor.numpy().tobytes()).hexdigest(),
        "shape": list(tensor.shape), "dtype": str(tensor.dtype),
        "min": int(tensor.min()), "max": int(tensor.max()), "padded_frames": 0,
    }


def output_values(result):
    values, _ = result
    logits, displacement = values["im_feat"], values["displ_feat"]
    if tuple(logits.shape) != (1, 100, 18) or tuple(displacement.shape) != (1, 100):
        raise ValueError("Unexpected T-DEED output dimensions")
    logits, displacement = logits.detach().float().cpu(), displacement.detach().float().cpu()
    if not torch.isfinite(logits).all() or not torch.isfinite(displacement).all():
        raise ValueError("Nonfinite T-DEED outputs")
    probabilities = torch.softmax(logits, dim=-1)
    return {"class_probabilities": probabilities[0].tolist(), "displacement_frames": displacement[0].tolist()}


def displaced_goal(values):
    probabilities = np.asarray(values["class_probabilities"], dtype=np.float64)
    displacement = np.asarray(values["displacement_frames"], dtype=np.float64)
    if probabilities.shape != (100, 18) or displacement.shape != (100,):
        raise ValueError("Malformed recorded predictions")
    out = np.zeros(100)
    # numpy.rint and torch.round both use ties-to-even; match author's t-displacement.
    target = np.clip(np.arange(100) - np.rint(displacement).astype(int), 0, 99)
    np.maximum.at(out, target, probabilities[:, 3])
    return out


def precision_comparison(cases):
    if any(cases[name]["outcome"] != "complete" for name in ("fp32", "fp16")):
        return {"available": False, "reason": "Both full-size precision cases must complete", "precision_adopted": False}
    a, b = (cases[name]["outputs"] for name in ("fp32", "fp16"))
    pa, pb = (np.asarray(x["class_probabilities"]) for x in (a, b))
    da, db = (np.asarray(x["displacement_frames"]) for x in (a, b))
    return {"available": True, "precision_adopted": False,
            "max_abs_class_probability": float(np.max(np.abs(pa-pb))),
            "max_abs_goal_probability": float(np.max(np.abs(pa[:, 3]-pb[:, 3]))),
            "max_abs_displacement_frames": float(np.max(np.abs(da-db))),
            "rounded_displacement_changed_positions": int(np.sum(np.rint(da) != np.rint(db))),
            "max_abs_displaced_goal_score": float(np.max(np.abs(displaced_goal(a)-displaced_goal(b)))),
            "note": "One-clip numerical diagnostic, not an event-quality acceptance test"}


def gpu_snapshot():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.used",
                                 "--format=csv,noheader,nounits", "--id=0"], capture_output=True, text=True, check=True, timeout=5)
        numbers = result.stdout.strip().split(",")
        return {key: float(value.strip()) for key, value in zip(("temperature_c", "power_w", "utilization_percent", "memory_mib"), numbers)}
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        return {"unavailable": str(error)}


def infer(model, x, precision):
    context = torch.autocast(device_type="cuda", dtype=torch.float16) if precision == "fp16" else nullcontext()
    with torch.inference_mode(), context:
        return model(x, inference=True, augment_inference=False)


def case(model, plan, precision, pixels, input_evidence, guard):
    guard.check(boundary=True)
    model.cuda().eval()
    x = pixels.to(device="cuda", dtype=torch.float32)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    latencies = []
    representative = None
    telemetry = [gpu_snapshot()]
    budget = plan["budget"]
    for index in range(budget["warmup_steps"] + budget["measured_steps"]):
        guard.check(boundary=True)
        torch.cuda.synchronize()
        started = time.monotonic()
        result = infer(model, x, precision)
        torch.cuda.synchronize()
        seconds = time.monotonic() - started
        if index >= budget["warmup_steps"]:
            latencies.append(seconds)
        values = output_values(result)
        if representative is None:
            representative = values
        del result
        print(f"H10 {precision} forward {index+1}/{budget['warmup_steps']+budget['measured_steps']}: {seconds:.3f}s", flush=True)
        telemetry.append(gpu_snapshot())
    del x
    end_to_end = []
    for index in range(budget["end_to_end_steps"]):
        guard.check(boundary=True)
        torch.cuda.synchronize()
        started = time.monotonic()
        fresh, evidence = input_clip(plan)
        if evidence["input_sha256"] != input_evidence["input_sha256"]:
            raise ValueError("Independent decode did not reproduce the same pixels")
        x = fresh.to(device="cuda", dtype=torch.float32)
        result = infer(model, x, precision)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - started
        output_values(result)
        end_to_end.append({"seconds": elapsed, "decode_resize_seconds": evidence["decode_resize_seconds"]})
        del result, x, fresh
        telemetry.append(gpu_snapshot())
        print(f"H10 {precision} decode+transfer+forward {index+1}/{budget['end_to_end_steps']}: {elapsed:.3f}s", flush=True)
    mean = statistics.mean(latencies)
    new_seconds = (budget["clip_frames"] - budget["overlap_frames_for_projection"]) * budget["sample_interval_ms"] / 1000
    return {"outcome": "complete", "precision": precision, "batch_size": 1,
            "forward_seconds": latencies, "mean_forward_seconds": mean,
            "end_to_end": end_to_end, "mean_end_to_end_seconds": statistics.mean(x["seconds"] for x in end_to_end),
            "projected_compute_rtf_at_50_frame_overlap": mean / new_seconds,
            "projection_new_seconds_per_clip": new_seconds,
            "projection_is_full_match_measurement": False,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
            "gpu_snapshots": telemetry, "telemetry_scope": "Boundary samples only; brief peaks may be missed",
            "outputs": representative, "training": False, "quality_metrics": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--resume", action="store_true")
    parser.add_argument("--session-minutes", type=float)
    args = parser.parse_args()
    if not args.prepare and (args.session_minutes is None or not math.isfinite(args.session_minutes) or args.session_minutes <= 0):
        parser.error("Specify positive --session-minutes")
    runner.torch = torch
    verified, plan = prepare()
    WORK.mkdir(parents=True, exist_ok=True)
    with runner.locked_session(WORK, args.resume), runtime.preparation.session_lock():
        runner.frozen_json(WORK / "plan.json", plan)
        run_id = identity(plan)
        if args.prepare:
            print(f"H10 resource protocol prepared without CUDA: {WORK / 'plan.json'}")
            return
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.set_num_threads(plan["budget"]["cpu_threads"])
        torch.manual_seed(plan["budget"]["seed"])
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        if not torch.cuda.is_available() or torch.cuda.get_device_name() != plan["expected_gpu"]:
            raise ValueError("The approved GPU is not available")
        guard = runner.Budget(plan["budget"], args.session_minutes, work=WORK, budget_file=BUDGET)
        model = None
        try:
            guard.check(boundary=True)
            pixels, evidence = input_clip(plan)
            runner.frozen_json(WORK / "input.json", evidence_without_time(evidence))
            model = runtime.build_cpu_model(verified)
            for precision in plan["budget"]["cases"]:
                path = WORK / f"{precision}.json"
                if path.exists():
                    if runtime.read_json(path)["identity"] != run_id:
                        raise ValueError("Resource case belongs to another protocol")
                    continue
                guard.check(boundary=True)
                print(f"H10 probe: big, {precision}, batch1, 100x398x224", flush=True)
                try:
                    result = case(model, plan, precision, pixels, evidence, guard)
                except torch.OutOfMemoryError as error:
                    result = {"outcome": "oom", "precision": precision, "error": str(error),
                              "gpu_snapshot": gpu_snapshot(), "quality_metrics": None}
                finally:
                    model.cpu()
                    gc.collect()
                    torch.cuda.empty_cache()
                runner.atomic_json(path, {"identity": run_id, **result})
            cases = {name: runtime.read_json(WORK / f"{name}.json") for name in plan["budget"]["cases"]}
            summary = {"identity": run_id, "cases": cases, "precision_comparison": precision_comparison(cases),
                       "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                       "training": False, "test_used": False, "confirmation_panel_used": False,
                       "quality_metrics": None, "checkpoint_sha256": verified[-1]["checkpoint_sha256"]}
            runner.atomic_json(WORK / "summary.json", summary)
            print(f"H10 resource probe complete: {WORK / 'summary.json'}", flush=True)
        except runner.StopRun as error:
            print(str(error), flush=True)
        finally:
            if model is not None:
                model.cpu()
            gc.collect()
            torch.cuda.empty_cache()
            guard.close()


def evidence_without_time(evidence):
    return {key: value for key, value in evidence.items() if key != "decode_resize_seconds"}


if __name__ == "__main__":
    main()
