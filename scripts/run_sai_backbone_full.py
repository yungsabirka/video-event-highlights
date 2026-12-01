"""Manual H08 full-match ResNet evaluation of fixed pilot weights; no new training."""
import argparse
from contextlib import ExitStack
import importlib.metadata
import math
from pathlib import Path
import time

import torch

import cache_sai_backbone_full as cache
import run_sai_backbone_quality_pilot as pilot
from video_event_highlights.features.resnet import FrozenResNet18
from video_event_highlights.training.state import seed_everything

ROOT, runner, WORK = pilot.ROOT, pilot.runner, cache.WORK
BUDGET = ROOT / "configs/backbone-full-budget.json"
audio = pilot.probe.isolated.previous.audio
ARMS = pilot.ARMS


def prepare():
    prepared, parent = pilot.prepare()
    if parent != runner.read_json(pilot.WORK / "plan.json"):
        raise ValueError("Quality pilot protocol changed")
    verification = runner.read_json(pilot.WORK / "verification.json")
    if not verification["all_four_window_reports_reproduced_exactly"] or verification["identity"] != pilot.identity(parent):
        raise ValueError("Verify the paired quality pilot first")
    sources = {}
    for arm in ARMS:
        folder = pilot.WORK / "resnet18" / arm
        report = runner.read_json(folder / "comparison.json")
        verified = verification["cases"][f"resnet18-{arm}"]
        if runner.digest(folder / "comparison.json") != verified["report_sha256"]:
            raise ValueError("Verified quality-pilot report changed")
        if runner.digest(ROOT / report["weights_path"]) != report["weights_sha256"]:
            raise ValueError("Selected pilot weights changed")
        sources[arm] = {"path": report["weights_path"], "sha256": report["weights_sha256"],
            "identity": report["identity"], "epoch": report["best_epoch"],
            "initial_suffix_sha256": report["initial_suffix_sha256"]}
    full_path = pilot.probe.isolated.previous.WORK / "plan.json"
    rows = runner.read_json(full_path)["validation_rows"]
    if rows["assessment"] != prepared[0]["extra_grouped"] or rows["calibration"] != prepared[0]["grouped"]:
        raise ValueError("Full calibration/assessment order changed")
    # JSON objects do not preserve the intended cross-half score order by identity.
    # Make that order explicit, including when a frozen plan is read back from disk.
    rows = {"calibration": prepared[0]["grouped"], "assessment": prepared[0]["extra_grouped"]}
    config = cache.layout_source.configs("resnet18")[0]
    stats = {split: {"windows": sum(map(len, group.values())), "halves": len(group),
        "unique_frames": sum(len(cache.layout(items, config)[0]) for items in group.values()),
        "duration_ms": sum(items[0]["duration_ms"] for items in group.values()),
        "events": sum(map(len, prepared[0]["truth" if split == "calibration" else "extra_truth"]["Goal"].values()))}
        for split, group in rows.items()}
    if (stats["calibration"]["windows"], stats["assessment"]["windows"]) != (10937, 33107):
        raise ValueError("Full-development window schedule changed")
    if (stats["calibration"]["events"], stats["assessment"]["events"]) != (4, 16):
        raise ValueError("Goal support changed")
    matches = [{items[0]["match_id"] for items in group.values()} for group in rows.values()]
    if matches[0] & matches[1] or any(row["split"] != "valid" for group in rows.values() for items in group.values() for row in items):
        raise ValueError("Unexpected split or match overlap")
    budget = runner.read_json(BUDGET)
    paths = [Path(__file__), BUDGET, ROOT / "scripts/cache_sai_backbone_full.py", ROOT / "tests/test_backbone_full.py",
        pilot.WORK / "plan.json", pilot.WORK / "verification.json", full_path,
        ROOT / "scripts/cache_sai_goal_frame_full.py", ROOT / "src/video_event_highlights/features/resnet.py",
        ROOT / "scripts/run_sai_goal_audio.py", ROOT / "scripts/evaluate_e2e_spot_validation.py",
        ROOT / "scripts/evaluate_quality_threshold_transfer.py", ROOT / "scripts/evaluate_sai19_validation_postprocessing.py",
        ROOT / "scripts/evaluate_sai19_spotting.py", ROOT / "src/video_event_highlights/inference/events.py",
        ROOT / "src/video_event_highlights/evaluation/spotting.py", audio.WORK / "assessment-scores.pt", audio.WORK / "comparison.json"]
    return prepared, {"hypothesis": "H08", "phase": "resnet_paired_full_development", "budget": budget,
        "sources": sources, "environment": parent["environment"], "input_config": config,
        "validation_rows": rows, "half_order": {split: list(group) for split, group in rows.items()}, "support": stats,
        "truth": {"calibration": prepared[0]["truth"]["Goal"], "assessment": prepared[0]["extra_truth"]["Goal"]},
        "deltas": prepared[0]["deltas"], "context_seconds": 32, "spatial": "unchanged crop",
        "weights": "Fixed selected H08 pilot heads and suffix; no epoch selection or training in this phase",
        "feature_method": "Decode unique requested frames once for both arms; independent frozen/adapt backbone outputs; FP32 frame batch8",
        "old_features_reused": False, "old_features_note": "H07 full banks use full-frame, not crop; original crop row caches are not used for weight-specific deduplicated banks",
        "nominal_bank_tensor_bytes": sum(item["unique_frames"] for item in stats.values()) * 512 * 4 * 2,
        "parity": {"feature_rtol": 1e-4, "feature_atol": 1e-5, "score_rtol": 1e-5, "score_atol": 1e-6,
            "scope": "First, middle, last calibration windows versus direct pilot recipe; runtime CUDA gate before full extraction"},
        "primary": "Same LOMO on six assessment matches; max_1_fp_per_match policy; report other fixed policies and local tight AP",
        "additional": "Event thresholds fitted on two full calibration matches, transferred without refitting to six assessment matches; video only",
        "postprocessing": {"smooth_radius": 1, "nms_ms": 4000, "radius_ms": 2500},
        "audio": "Reuse identical frozen assessment audio scores and existing LOMO fusion; no extraction or training",
        "limitations": "Repeated development, single seed; not independent confirmation or production RTF; calibration has only four goals",
        "test_used": False, "confirmation_panel_used": False, "new_training": False,
        "provenance": {**parent["provenance"], **{p.relative_to(ROOT).as_posix(): runner.digest(p) for p in paths}}}


def make_models(plan, device="cuda"):
    seed_everything(plan["budget"]["seed"])
    weights = runner.read_json(ROOT / "configs/resnet18-weights.json")
    models = {}
    for arm in ARMS:
        source = plan["sources"][arm]
        if runner.digest(ROOT / source["path"]) != source["sha256"]:
            raise ValueError("Selected full-match weights changed")
        saved = runner.load_tensor(ROOT / source["path"])
        if saved["identity"] != source["identity"] or saved["epoch"] != source["epoch"]:
            raise ValueError("Selected full-match checkpoint identity changed")
        extractor = FrozenResNet18(ROOT / weights["path"], weights["sha256"])
        if pilot.metrics.base.state_digest(extractor.backbone.layer4) != source["initial_suffix_sha256"]:
            raise ValueError("Original backbone initialization changed")
        if arm == "adapt":
            extractor.backbone.layer4.load_state_dict(saved["weights"]["suffix"], strict=True)
        elif saved["weights"]["suffix"]:
            raise ValueError("Frozen arm contains adapted weights")
        head = pilot.metrics.base.make_head("resnet-pooling")
        head.load_state_dict(saved["weights"]["head"], strict=True)
        models[arm] = (extractor.to(device).eval(), head.to(device).eval().requires_grad_(False))
    return models


def parity(prepared, plan, models, guard, run_id):
    path = WORK / "parity.json"
    if path.exists():
        saved = runner.read_json(path)
        if saved["identity"] != run_id or not saved["passed"]:
            raise ValueError("Full-match parity gate changed")
        return
    rows = plan["validation_rows"]["calibration"][plan["half_order"]["calibration"][0]]
    cases = []
    for index in (0, len(rows) // 2, len(rows) - 1):
        guard.check(boundary=True)
        row = rows[index]
        source = cache.layout_source.check_source(prepared[0]["dataset"], row)
        keys, indices = cache.layout([row], plan["input_config"])
        features, ok, failures, _ = cache.bank_chunk(models, source, keys, row["duration_ms"], plan["input_config"], plan["budget"], guard)
        usable = torch.cat([torch.tensor([False]), ok])
        mask = cache.window_masks(usable, indices)
        direct_jobs, direct_mask, _ = pilot.probe.decode_jobs(prepared, {"row": row}, "resnet18")
        assert torch.equal(mask[0], direct_mask)
        errors = {}
        with torch.inference_mode():
            for arm in ARMS:
                extractor, head = models[arm]
                device = next(head.parameters()).device
                bank = torch.cat([torch.zeros(1, 512), features[arm]])
                gathered = bank[indices]
                gathered[mask] = 0
                direct = torch.zeros(32, 512)
                for start, end, data in direct_jobs:
                    direct[start:end] = extractor.backbone(data.to(device)).cpu()
                torch.testing.assert_close(gathered[0], direct, rtol=plan["parity"]["feature_rtol"], atol=plan["parity"]["feature_atol"])
                a = head(gathered.to(device), mask.to(device)).sigmoid().cpu()
                b = head(direct[None].to(device), mask.to(device)).sigmoid().cpu()
                torch.testing.assert_close(a, b, rtol=plan["parity"]["score_rtol"], atol=plan["parity"]["score_atol"])
                errors[arm] = {"feature_max_abs": float((gathered[0] - direct).abs().max()), "probability_max_abs": float((a - b).abs().max())}
        cases.append({"window_index": index, "errors": errors, "failures": failures})
    runner.atomic_json(path, {"identity": run_id, "passed": True, "cases": cases, "tolerances": plan["parity"]})
    print("H08 crop bank/direct-window parity passed", flush=True)


def validate_scores(saved, run_id, split, half_index, rows):
    if (saved["identity"] != run_id or saved["split"] != split or saved["half_index"] != half_index
            or saved["video"] != rows[0]["video_path"] or saved["rows_sha256"] != pilot.identity(rows)
            or set(saved["logits"]) != set(ARMS)):
        raise ValueError("Full-match score checkpoint changed identity/order")
    for value in saved["logits"].values():
        if value.shape != (len(rows), 1) or value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError("Invalid full-match score checkpoint")
    for item in saved["banks"]:
        if runner.digest(ROOT / item["path"]) != item["sha256"]:
            raise ValueError("Scored feature bank changed")


def evaluate(plan, scores, sound):
    groups = {split: {video: plan["validation_rows"][split][video] for video in plan["half_order"][split]}
              for split in ("calibration", "assessment")}
    inputs = {"extra_grouped": groups["assessment"],
              "extra_truth": {"Goal": plan["truth"]["assessment"]}, "deltas": plan["deltas"]}
    results = {}
    for arm in ARMS:
        values = scores["assessment"][arm].sigmoid().double().numpy()
        lomo = audio.compare(inputs, values, sound["scores"].numpy(), sound["usable"].numpy()[:, None])
        calibration = audio.candidates(groups["calibration"], scores["calibration"][arm].sigmoid().double().numpy())
        assessment = audio.candidates(groups["assessment"], values)
        thresholds = audio.fit(calibration, plan["truth"]["calibration"], 2)
        by_video = {video: rows[0]["match_id"] for video, rows in plan["validation_rows"]["assessment"].items()}
        transfer = {policy: {"threshold": threshold,
            "counts": audio.evaluate(assessment, plan["truth"]["assessment"], threshold),
            "summary": audio.summarize({"Goal": assessment}, {"Goal": plan["truth"]["assessment"]}, {"Goal": threshold}, plan["deltas"], by_video)}
            for policy, threshold in {**thresholds, "fixed_0_5": .5}.items()}
        results[arm] = {"lomo": lomo, "calibration_transfer": transfer}
    return results


def run(prepared, plan, guard):
    run_id = pilot.identity(plan)
    instances = None
    def models():
        nonlocal instances
        if instances is None:
            instances = make_models(plan)
        return instances
    if not (WORK / "parity.json").exists():
        parity(prepared, plan, models(), guard, run_id)
    else:
        parity(prepared, plan, None, guard, run_id)
    matrices, score_files = {}, []
    for split, group in plan["validation_rows"].items():
        accumulated = {arm: [] for arm in ARMS}
        for i, video in enumerate(plan["half_order"][split]):
            rows = group[video]
            guard.check(boundary=True)
            cache.layout_source.check_source(prepared[0]["dataset"], rows[0])
            path = WORK / "cache/scores" / split / f"half-{i:02d}.pt"
            if not path.exists():
                banks, indices, mask, manifests = cache.read_half(plan, prepared[0]["dataset"], models, split, i, rows, guard, run_id)
                logits = cache.predict_banks(models(), banks, indices, mask, plan["budget"]["head_batch_size"], guard)
                guard.cache_write(path, {"identity": run_id, "split": split, "half_index": i, "video": rows[0]["video_path"],
                    "rows_sha256": pilot.identity(rows), "logits": logits, "banks": manifests})
                del banks, indices, mask
            saved = runner.load_tensor(path)
            validate_scores(saved, run_id, split, i, rows)
            for arm in ARMS:
                accumulated[arm].append(saved["logits"][arm])
            score_files.append({"path": path.relative_to(ROOT).as_posix(), "sha256": runner.digest(path)})
            print(f"H08 ResNet full {split}: half {i + 1}/{len(group)} scored for both arms", flush=True)
        matrices[split] = {arm: torch.cat(values) for arm, values in accumulated.items()}
    guard.check(boundary=True)
    sound = runner.load_tensor(audio.WORK / "assessment-scores.pt")
    assert sound["scores"].shape == matrices["assessment"]["frozen"].shape
    report_path = WORK / "comparison.json"
    if report_path.exists():
        saved = runner.read_json(report_path)
        if saved["identity"] != run_id or saved["score_files"] != score_files:
            raise ValueError("Completed full-match comparison changed")
        print("H08 ResNet full comparison already complete", flush=True)
        return
    result = evaluate(plan, matrices, sound)
    runner.atomic_json(report_path, {"identity": run_id, "sources": plan["sources"], "score_files": score_files,
        "parity_sha256": runner.digest(WORK / "parity.json"),
        "results": result, "new_training": False, "test_used": False, "confirmation_panel_used": False,
        "runtime_scope": "See runtime.json/budget-ledger; includes both arms and cache IO, not a production RTF benchmark"})
    print(f"H08 ResNet full-development complete: {report_path}", flush=True)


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
    torch.set_num_threads(1 if args.prepare else 2)
    prepared, plan = prepare()
    WORK.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for work, resume in ((ROOT / "runs/sai-goal-test", False), (pilot.WORK, False), (WORK, args.resume)):
            locks.enter_context(runner.locked_session(work, resume))
        runner.frozen_json(WORK / "plan.json", plan)
        if args.prepare:
            print("H08 full-development protocol frozen; no CUDA work started")
            return
        env = plan["environment"]
        if not torch.cuda.is_available() or str(torch.__version__) != env["torch"] or torch.cuda.get_device_name() != env["gpu"]:
            raise ValueError("CUDA/environment mismatch")
        if any(importlib.metadata.version(name) != version for name, version in env["packages"].items()):
            raise ValueError("Package versions changed")
        run_id = pilot.identity(plan)
        guard = runner.Budget(plan["budget"], args.session_minutes, work=WORK, budget_file=BUDGET)
        runtime_path = WORK / "runtime.json"
        runtime = runner.read_json(runtime_path) if runtime_path.exists() else {
            "identity": run_id, "active_seconds": 0., "attempts": 0, "peak_cuda_allocated_bytes": 0, "peak_cuda_reserved_bytes": 0}
        if runtime["identity"] != run_id:
            raise ValueError("Full-development runtime identity changed")
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        try:
            runner.atomic_json(WORK / "session-status.json", {"identity": run_id, "status": "running"})
            run(prepared, plan, guard)
            runner.atomic_json(WORK / "session-status.json", {"identity": run_id, "status": "complete"})
        except runner.StopRun as error:
            runner.atomic_json(WORK / "session-status.json", {"identity": run_id, "status": "paused", "reason": str(error)})
            print(str(error), flush=True)
        except BaseException as error:
            runner.atomic_json(WORK / "session-status.json", {"identity": run_id, "status": "failed", "reason": str(error)})
            raise
        finally:
            runtime["active_seconds"] += time.monotonic() - started
            runtime["attempts"] += 1
            runtime["peak_cuda_allocated_bytes"] = max(runtime["peak_cuda_allocated_bytes"], torch.cuda.max_memory_allocated())
            runtime["peak_cuda_reserved_bytes"] = max(runtime["peak_cuda_reserved_bytes"], torch.cuda.max_memory_reserved())
            runner.atomic_json(runtime_path, runtime)
            guard.close()


if __name__ == "__main__":
    main()
