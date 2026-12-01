"""Freeze H07 full-development metadata and resource estimates; no inference."""

from collections import OrderedDict
from pathlib import Path

import cache_sai_goal_frame_full as features
import run_sai_goal_frame_pilot as pilot

ROOT, runner, audio = pilot.ROOT, pilot.runner, pilot.audio
WORK = ROOT / "runs/sai-goal-frame-full"
BUDGET = ROOT / "configs/goal-frame-full-budget.json"
MODELS = ("resnet-pooling", "slowfast")
ARMS = ("crop", "full_frame")


def prepare():
    prepared, parent = pilot.preparation.prepare()
    if parent != runner.read_json(pilot.WORK / "plan.json"):
        raise ValueError("H07 pilot protocol changed")
    verified = runner.read_json(pilot.WORK / "verification.json")
    if (not verified["all_eight_window_reports_reproduced_exactly"]
            or not verified["all_selected_head_probabilities_reproduced_on_cpu"]
            or verified["identity"] != audio.baseline.extractors.identity(parent)):
        raise ValueError("Verify the H07 pilot before the full phase")
    for key, item in verified["stages"].items():
        folder = pilot.WORK / item["name"] / item["arm"]
        if runner.digest(folder / "comparison.json") != item["report_sha256"]:
            raise ValueError(f"Verified pilot changed: {key}")
    budget = runner.read_json(BUDGET)
    for field in ("seed", "head_batch_size", "max_epochs", "patience", "learning_rate"):
        if budget[field] != parent["budget"][field]:
            raise ValueError("Keep the original paired training settings")
    if budget["bank_chunk_size"] <= 0:
        raise ValueError("Invalid embedding-bank chunk size")
    parts = pilot.previous.previous.context32.parts_for(prepared, "resnet18")
    train_rows = [row for block in parts[0][2] for row in block]
    if len(train_rows) != 4096 or int(prepared[2][0].sum()) != 411:
        raise ValueError("Full H07 uses the unchanged base4096 training sample")
    validation = {}
    for split, part, count in zip(("calibration", "assessment"), parts[1:], (10937, 33107), strict=True):
        group = OrderedDict()
        for block in part[2]:
            for row in block:
                group.setdefault(row["video_path"], []).append(row)
        if sum(map(len, group.values())) != count:
            raise ValueError("Full H07 validation schedule changed")
        validation[split] = group
    if validation["assessment"] != prepared[0]["extra_grouped"]:
        raise ValueError("Full H07 audio and video ordering differs")
    control_plan = runner.read_json(pilot.base.WORK / "plan.json")
    controls, reuse, counts = {}, {}, {}
    for name in MODELS:
        family = pilot.previous.previous.context32.family_for(name)
        folder = pilot.base.WORK / name / "binary-control"
        report = runner.read_json(folder / "comparison.json")
        h04_verified = runner.read_json(pilot.base.WORK / "verification.json")["stages"][f"{name}-binary-control"]
        if (runner.digest(folder / "comparison.json") != h04_verified["report_sha256"]
                or runner.digest(folder / "best.pt") != report["weights_sha256"]
                or runner.digest(folder / "assessment-scores.pt") != report["scores_sha256"]):
            raise ValueError("Restore the exact H04 crop control")
        controls[name] = {"folder": folder.relative_to(ROOT).as_posix(), "identity": report["identity"],
            "report_sha256": runner.digest(folder / "comparison.json"), "weights_sha256": report["weights_sha256"],
            "scores_sha256": report["scores_sha256"]}
        reuse[family] = {}
        for i, item in enumerate(parent["samples"]["train"]):
            path = pilot.WORK / "cache" / family / "train" / f"{i:05d}.pt"
            index = item["source_index"]
            if item["window"] != train_rows[index]:
                raise ValueError("Pilot train reuse points at a different source window")
            relative = path.relative_to(ROOT).as_posix()
            sha = verified["feature_caches"][family]["train"]["row_sha256"][relative]
            if runner.digest(path) != sha:
                raise ValueError("Verified paired pilot train cache changed")
            reuse[family][str(index)] = {"path": relative, "sha256": sha,
                "identity": audio.baseline.extractors.identity([verified["identity"], family, "train"])}
        config, _ = features.configs(family)
        stats = {}
        for split, group in validation.items():
            unique = sum(len(features.layout(rows, family, config)[0]) for rows in group.values())
            stats[split] = {"windows": sum(map(len, group.values())), "halves": len(group), "unique_tokens": unique}
        dim = features.DIMENSIONS[family]
        tokens = 32 if family == "resnet18" else 6
        nominal = ((4096 - len(reuse[family])) * tokens + sum(s["unique_tokens"] for s in stats.values())) * dim * 4
        counts[family] = {"validation": stats, "pilot_train_rows_reused": len(reuse[family]),
                          "new_train_rows": 4096 - len(reuse[family]), "nominal_new_tensor_bytes": nominal}
    paths = [Path(__file__), BUDGET, ROOT / "scripts/cache_sai_goal_frame_full.py", ROOT / "scripts/run_sai_goal_frame_full.py",
        ROOT / "src/video_event_highlights/features/full_frame_reuse.py", ROOT / "tests/test_frame_full.py",
        pilot.WORK / "plan.json", pilot.WORK / "verification.json", pilot.base.WORK / "plan.json",
        pilot.base.WORK / "verification.json", ROOT / "scripts/run_sai_goal_context_loss.py",
        ROOT / "scripts/run_sai_goal_frame_pilot.py", ROOT / "src/video_event_highlights/features/full_frame.py",
        ROOT / "configs/resnet18-input.toml", ROOT / "configs/video-extractors.toml", ROOT / "configs/video-preprocessing.toml",
        ROOT / "configs/resnet18-weights.json", ROOT / "configs/video-weights.json",
        ROOT / "src/video_event_highlights/video/sequential.py", ROOT / "src/video_event_highlights/features/native_batch.py",
        audio.WORK / "assessment-scores.pt", audio.WORK / "comparison.json"]
    return prepared, {"hypothesis": "H07", "phase": "full_development", "models": list(MODELS), "arms": list(ARMS),
        "budget": budget, "train_rows": train_rows, "validation_rows": validation, "controls": controls,
        "pilot_train_reuse": reuse, "bank_counts": counts, "environment": parent["environment"],
        "initial_state_sha256": control_plan["initial_state_sha256"], "context_seconds": 32,
        "audio_identity": runner.read_json(audio.WORK / "comparison.json")["identity"],
        "audio_scores_sha256": runner.digest(audio.WORK / "assessment-scores.pt"),
        "training": "Two fresh full-frame heads on unchanged base4096; exact H04 binary crop controls reused",
        "evaluation": "All six full development matches, existing event metrics, same frozen audio and LOMO transfer",
        "efficiency": "Unique frame/native-interval banks, FP32, original per-frame/native batches; no frame-rate reduction",
        "nominal_new_tensor_bytes": sum(v["nominal_new_tensor_bytes"] for v in counts.values()),
        "expected_active_hours": [6, 10], "estimate_is_measurement": False,
        "test_used": False, "confirmation_panel_used": False,
        "provenance": {p.relative_to(ROOT).as_posix(): runner.digest(p) for p in paths}}
