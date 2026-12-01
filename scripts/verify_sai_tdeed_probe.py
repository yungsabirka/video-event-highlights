"""Audit H10 resource results on CPU; reproduce input pixels, not GPU inference."""
import importlib.util
import math
from pathlib import Path
import statistics
import time

import numpy as np
import torch

import run_sai_tdeed_probe as probe


def positive(value):
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid positive resource measurement: {value}")


def main():
    started = time.monotonic()
    torch.set_num_threads(1)
    if torch.cuda.is_initialized():
        raise ValueError("Verification must start without CUDA")
    verified, rebuilt = probe.prepare()
    work = probe.WORK
    plan = probe.runtime.read_json(work / "plan.json")
    if rebuilt != plan:
        raise ValueError("Saved resource protocol no longer matches its inputs")
    run_id = probe.identity(plan)
    summary = probe.runtime.read_json(work / "summary.json")
    if summary["identity"] != run_id or summary["checkpoint_sha256"] != verified[-1]["checkpoint_sha256"]:
        raise ValueError("Summary has the wrong protocol or weights")
    if summary["training"] or summary["test_used"] or summary["confirmation_panel_used"] or summary["quality_metrics"] is not None:
        raise ValueError("Resource-only scope changed")
    if summary["gpu"] != plan["expected_gpu"] or summary["torch"] != plan["torch"]:
        raise ValueError("GPU probe environment changed")
    budget = plan["budget"]
    ledger = probe.runtime.read_json(work / "budget-ledger.json")
    if ledger["budget_sha256"] != probe.runner.digest(probe.BUDGET):
        raise ValueError("Budget ledger has the wrong identity")
    positive(ledger["charged_seconds"])
    if ledger["charged_seconds"] > budget["runtime_cap_seconds"]:
        raise ValueError("Resource probe exceeded its approved budget")
    saved_input = probe.runtime.read_json(work / "input.json")
    pixels, input_evidence = probe.input_clip(plan)
    if probe.evidence_without_time(input_evidence) != saved_input:
        raise ValueError("CPU decode did not reproduce the saved input exactly")
    del pixels
    # Cross-check the displacement sign, rounding and scatter against reviewed
    # official CPU code, in addition to the independent numpy implementation.
    spec = importlib.util.spec_from_file_location("h10_official_modules_verification", verified[3] / "model/modules.py")
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    cases, rows, official_goal_errors = {}, {}, {}
    for precision in budget["cases"]:
        case = probe.runtime.read_json(work / f"{precision}.json")
        if case != summary["cases"][precision] or case["identity"] != run_id:
            raise ValueError("Summary and per-case report differ")
        if case["outcome"] != "complete":
            if case["outcome"] != "oom":
                raise ValueError("Unknown resource case outcome")
            cases[precision] = case
            rows[precision] = {"outcome": "oom"}
            continue
        if case["training"] or case["quality_metrics"] is not None or case["batch_size"] != 1 or case["precision"] != precision:
            raise ValueError("Unexpected precision-case scope")
        timings, e2e = case["forward_seconds"], case["end_to_end"]
        if len(timings) != budget["measured_steps"] or len(e2e) != budget["end_to_end_steps"]:
            raise ValueError("Incomplete timing observations")
        for seconds in timings:
            positive(seconds)
        for row in e2e:
            positive(row["seconds"])
            positive(row["decode_resize_seconds"])
            if row["decode_resize_seconds"] > row["seconds"]:
                raise ValueError("Decode duration exceeds the enclosing measurement")
        new_seconds = (budget["clip_frames"] - budget["overlap_frames_for_projection"]) * budget["sample_interval_ms"] / 1000
        if case["mean_forward_seconds"] != statistics.mean(timings) or case["mean_end_to_end_seconds"] != statistics.mean(x["seconds"] for x in e2e):
            raise ValueError("Recorded mean timing is incorrect")
        if case["projected_compute_rtf_at_50_frame_overlap"] != statistics.mean(timings) / new_seconds or case["projection_new_seconds_per_clip"] != new_seconds or case["projection_is_full_match_measurement"]:
            raise ValueError("Overlap-aware compute projection is incorrect")
        allocated, reserved = case["peak_cuda_allocated_bytes"], case["peak_cuda_reserved_bytes"]
        if not 0 < allocated <= reserved:
            raise ValueError("Invalid allocated/reserved memory ordering")
        probabilities = np.asarray(case["outputs"]["class_probabilities"])
        displacement = np.asarray(case["outputs"]["displacement_frames"])
        if probabilities.shape != (100, 18) or displacement.shape != (100,) or not np.isfinite(probabilities).all() or not np.isfinite(displacement).all():
            raise ValueError("Invalid prediction arrays")
        # FP32 softmax over 18 classes accumulates several float32 rounding units.
        if np.any(probabilities < 0) or np.any(probabilities > 1) or not np.allclose(probabilities.sum(1), 1, atol=1e-6, rtol=0):
            raise ValueError("Invalid class probability distribution")
        with torch.inference_mode():
            source_goal = official.process_prediction(torch.from_numpy(probabilities).log()[None], torch.from_numpy(displacement)[None])[0, :, 3].numpy()
        error = float(np.max(np.abs(source_goal - probe.displaced_goal(case["outputs"]))))
        if error > 1e-7:
            raise ValueError("Recorded displacement does not match official Goal scatter")
        official_goal_errors[precision] = error
        temperatures = [x["temperature_c"] for x in case["gpu_snapshots"] if "temperature_c" in x]
        cases[precision] = case
        rows[precision] = {
            "outcome": "complete", "mean_forward_seconds": case["mean_forward_seconds"],
            "forward_samples_seconds": timings, "mean_end_to_end_seconds": case["mean_end_to_end_seconds"],
            "peak_allocated_gib": allocated / 2**30, "peak_reserved_gib": reserved / 2**30,
            "observed_gpu_temperature_min_c": min(temperatures) if temperatures else None,
            "observed_gpu_temperature_max_c": max(temperatures) if temperatures else None,
            "goal_probability_max": float(probabilities[:, 3].max()),
            "class_probability_sum_max_abs_error": float(np.max(np.abs(probabilities.sum(1)-1))),
        }
    precision_result = probe.precision_comparison(cases)
    if precision_result != summary["precision_comparison"]:
        raise ValueError("Precision comparison does not reproduce exactly")
    analysis = {
        "phase": "H10_resource_probe_verified", "identity": run_id, "cases": rows,
        "precision_comparison": precision_result, "charged_seconds": ledger["charged_seconds"],
        "scope": "One 48-second calibration clip, capacity/timing/precision only; not event quality or full-match throughput",
        "cpu_temperature_measured": False, "gpu_temperature_scope": "Boundary samples; brief peaks may be missed",
        "next_step": "Implement and verify full-video PTS/tail/overlap adapter, then development Goal evaluation; retain FP32 control until event quality is checked",
    }
    if all(cases[x]["outcome"] == "complete" for x in ("fp32", "fp16")):
        analysis["fp16_forward_speedup"] = rows["fp32"]["mean_forward_seconds"] / rows["fp16"]["mean_forward_seconds"]
        analysis["fp16_end_to_end_speedup"] = rows["fp32"]["mean_end_to_end_seconds"] / rows["fp16"]["mean_end_to_end_seconds"]
        analysis["fp16_allocated_memory_reduction_fraction"] = 1 - rows["fp16"]["peak_allocated_gib"] / rows["fp32"]["peak_allocated_gib"]
    if torch.cuda.is_initialized():
        raise ValueError("CPU verifier unexpectedly initialized CUDA")
    probe.runtime.preparation.atomic_json(work / "analysis.json", analysis)
    paths = ["plan.json", "summary.json", "fp32.json", "fp16.json", "input.json", "budget-ledger.json", "analysis.json"]
    verification = {
        "identity": run_id, "all_source_and_weight_hashes_verified": True,
        "input_pixels_and_timestamps_reproduced_on_cpu": True,
        "timing_means_and_overlap_projections_reproduced_exactly": True,
        "precision_comparison_reproduced_exactly": True, "official_goal_scatter_max_abs_errors": official_goal_errors,
        "summary_matches_individual_cases": True, "gpu_inference_repeated": False,
        "cuda_initialized": False, "quality_measured": False,
        "test_used": False, "confirmation_panel_used": False,
        "seconds": time.monotonic() - started,
        "verifier_sha256": probe.runner.digest(Path(__file__)),
        "artifact_sha256": {name: probe.runner.digest(work / name) for name in paths},
    }
    probe.runtime.preparation.atomic_json(work / "verification.json", verification)
    print(f"H10 resource probe verified on CPU: {work / 'analysis.json'}")


if __name__ == "__main__":
    main()
