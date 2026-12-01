"""H09: manual CPU-only, one-component postprocessing ablation of fixed scores."""
import argparse
from contextlib import ExitStack
import math
from pathlib import Path
import time

import numpy as np
import torch

import run_sai_backbone_full as full
from evaluate_sai19_validation_postprocessing import transform_scores
from video_event_highlights.evaluation.spotting import match_ranked
from video_event_highlights.inference.temporal_suppression import suppress

ROOT, runner, audio = full.ROOT, full.runner, full.audio
WORK = ROOT / "runs/sai-goal-postprocessing"
BUDGET = ROOT / "configs/goal-postprocessing-budget.json"
PRIMARY = "max_1_fp_per_match"
SPECS = {
    "pooling-h04": ("sai-goal-context-loss", "resnet-pooling", "binary-control"),
    "transformer-hard": ("sai-goal-data", "resnet-transformer", "hard4096"),
    "x3d-hard": ("sai-goal-data", "x3d", "hard4096"),
    "x3d-context": ("sai-goal-context-loss", "x3d", "context-weighted"),
    "slowfast-expanded": ("sai-goal-data", "slowfast", "expanded8192"),
    "slowfast-context": ("sai-goal-context-loss", "slowfast", "context-weighted"),
    "slowfast-full-frame": ("sai-goal-frame-full", "slowfast", "full_frame")}


def prepare():
    prepared, current = full.prepare()
    parent = runner.read_json(full.WORK / "plan.json")
    verified = runner.read_json(full.WORK / "verification.json")
    if current != parent or not verified["all_event_reports_reproduced_exactly"]:
        raise ValueError("Verify H08 full development first")
    if runner.digest(full.WORK / "comparison.json") != verified["comparison_sha256"]:
        raise ValueError("Verified H08 comparison changed")
    extra = runner.read_json(ROOT / "runs/sai-audio-only-audit/analysis.json")
    extra_plan = runner.read_json(ROOT / "runs/sai-audio-only-audit/plan.json")
    if (not extra["standalone_audio_reproduced_exactly_without_video_scores"]
            or extra["protocol_sha256"] != runner.digest(ROOT / "runs/sai-audio-only-audit/plan.json")
            or not all(runner.digest(ROOT / path) == sha for path, sha in extra_plan["source_sha256"].items())):
        raise ValueError("Completed H08A provenance changed")
    sources = {}
    paths = [Path(__file__), BUDGET, ROOT / "tests/test_goal_postprocessing.py",
        ROOT / "src/video_event_highlights/inference/temporal_suppression.py",
        full.WORK / "plan.json", full.WORK / "verification.json", full.WORK / "comparison.json",
        ROOT / "runs/sai-audio-only-audit/plan.json", ROOT / "runs/sai-audio-only-audit/analysis.json",
        ROOT / "scripts/run_sai19.py", ROOT / "scripts/run_sai_goal_audio.py",
        ROOT / "scripts/evaluate_e2e_spot_validation.py", ROOT / "scripts/evaluate_quality_threshold_transfer.py",
        ROOT / "scripts/evaluate_sai19_validation_postprocessing.py", ROOT / "scripts/evaluate_sai19_spotting.py",
        ROOT / "src/video_event_highlights/evaluation/spotting.py", ROOT / "src/video_event_highlights/inference/events.py",
        ROOT / "research/notes/Q6.md", audio.WORK / "assessment-scores.pt", audio.WORK / "comparison.json", audio.WORK / "best.pt"]
    for name, (directory, model, arm) in SPECS.items():
        work = ROOT / "runs" / directory
        folder = work / model / arm
        report = runner.read_json(folder / "comparison.json")
        verification = runner.read_json(work / "verification.json")
        recorded = verification["stages"][f"{model}-{arm}"]
        score_path, weight_path = folder / "assessment-scores.pt", folder / "best.pt"
        if (runner.digest(folder / "comparison.json") != recorded["report_sha256"]
                or runner.digest(score_path) != report["scores_sha256"] or runner.digest(weight_path) != report["weights_sha256"]):
            raise ValueError(f"Verified source changed: {name}")
        scores = runner.load_tensor(score_path)
        if scores["identity"] != report["identity"]:
            raise ValueError("Source score identity changed")
        validate_probability(scores["scores"])
        sources[name] = {"kind": "probability", "model": model, "arm": arm, "identity": report["identity"],
            "scores": score_path.relative_to(ROOT).as_posix(), "scores_sha256": runner.digest(score_path),
            "weights": weight_path.relative_to(ROOT).as_posix(), "weights_sha256": report["weights_sha256"],
            "reference": report["results"], "role": "Previously retained development candidate; fixed before H09"}
        paths += [work / "verification.json", folder / "comparison.json", score_path, weight_path]
    reference = runner.read_json(full.WORK / "comparison.json")
    source = parent["sources"]["adapt"]
    sources["pooling-adapt"] = {"kind": "half_logits", "model": "resnet-pooling", "arm": "adapt",
        "weights": source["path"], "weights_sha256": source["sha256"], "reference": reference["results"]["adapt"]["lomo"],
        "score_files": [item for item in reference["score_files"] if "/assessment/" in item["path"]],
        "role": "H08 paired adaptation candidate, no universal replacement of H04"}
    paths.append(ROOT / source["path"])
    for item in sources["pooling-adapt"]["score_files"]:
        if runner.digest(ROOT / item["path"]) != item["sha256"]:
            raise ValueError("H08 half scores changed")
        paths.append(ROOT / item["path"])
    budget = runner.read_json(BUDGET)
    for name, variant in budget["variants"].items():
        changed = [key for key, value in variant.items() if value != budget["variants"]["control"][key]]
        if name != "control" and len(changed) != 1:
            raise ValueError("One postprocessing component per variant")
    return {"hypothesis": "H09", "sources": sources, "budget": budget,
        "half_order": parent["half_order"]["assessment"], "grouped": parent["validation_rows"]["assessment"],
        "truth": parent["truth"]["assessment"], "deltas": parent["deltas"],
        "primary": PRIMARY, "audio_reference": extra["audio_only_event_report"],
        "source_scope": "Eight fixed candidates covering four core configurations; extra candidates retained for distinct video/fusion tradeoffs",
        "protocol": "LOMO on six repeatedly reused development matches; thresholds refit on other five; baseline audio weights fixed per fold for every variant",
        "primary_audio_weights": {name: {match: fold["audio_weight"] for match, fold in source["reference"]["video_plus_audio"]["folds"].items()} for name, source in sources.items()},
        "selection": "Descriptive per-source ablation; no automatic best-variant adoption; independent confirmation remains closed",
        "soft_nms": "Soares & Shah arXiv:2206.07846v2 §5, f=min(abs(dt)/radius,1), radius=w/2=4s; reselect after decay; omit zero-score entries",
        "diagnostics": "Primary matched events, near-reference duplicate FPs versus other FPs, close reference/selected pairs; no replay labels inferred",
        "reference_pairs_within6s": [{"video": video, "first_ms": first, "second_ms": second}
            for video, points in parent["truth"]["assessment"].items()
            for i, first in enumerate(points) for second in points[i + 1:] if abs(second - first) < 6000],
        "new_training": False, "new_inference": False, "gpu_used": False, "test_used": False, "confirmation_panel_used": False,
        "provenance": {path.relative_to(ROOT).as_posix(): runner.digest(path) for path in paths}}


def validate_probability(scores):
    if (scores.shape != (33107, 1) or not torch.isfinite(scores).all()
            or not ((0 <= scores) & (scores <= 1)).all()):
        raise ValueError("Expected aligned full-development Goal probabilities")


def candidates(grouped, scores, variant, available=None, check=None):
    count = sum(map(len, grouped.values()))
    if scores.shape != (count, 1) or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Invalid candidate probabilities or row order")
    if available is not None and (available.shape != scores.shape or available.dtype != np.bool_):
        raise ValueError("Invalid candidate availability")
    result, offset = [], 0
    for video, rows in grouped.items():
        values = transform_scores(scores[offset:offset + len(rows)], smooth_radius=variant["smooth_radius"])
        if available is not None:
            values = np.where(available[offset:offset + len(rows)], values, -1.)
        values = transform_scores(values, peak_radius=variant["peak_radius"])
        times = np.array([(row["start_ms"] + row["end_ms"]) / 2 for row in rows])
        for index, score in suppress(times, values[:, 0], variant["radius_ms"], variant["method"], check):
            result.append({"class": "Goal", "video": video, "timestamp_ms": float(times[index]), "score": score})
        offset += len(rows)
    return result


def diagnostic(predictions, truth, threshold):
    selected = [row for row in predictions if row["score"] >= threshold]
    ranked, matches = match_ranked(selected, truth, 2500)
    events, duplicate, background = [], 0, 0
    for row, match in zip(ranked, matches):
        near = any(abs(row["timestamp_ms"] - point) <= 2500 for point in truth.get(row["video"], []))
        if match is None:
            duplicate += int(near)
            background += int(not near)
        events.append({**row, "matched_annotation": list(match) if match is not None else None})
    close = sum(1 for i, a in enumerate(selected) for b in selected[i + 1:]
                if a["video"] == b["video"] and abs(a["timestamp_ms"] - b["timestamp_ms"]) < 4000)
    return {"selected": events, "near_reference_duplicate_fp": duplicate, "other_fp": background,
            "selected_pairs_within_4s": close}


def evaluate_mode(plan, by_weight, weights_by_match):
    grouped = {video: plan["grouped"][video] for video in plan["half_order"]}
    by_video = {video: rows[0]["match_id"] for video, rows in grouped.items()}
    matches = sorted(set(by_video.values()))
    folds, heldout = {}, []
    for match in matches:
        predictions = by_weight[weights_by_match[match]]
        fitting = [row for row in predictions if by_video[row["video"]] != match]
        held = [row for row in predictions if by_video[row["video"]] == match]
        fit_truth = {video: points for video, points in plan["truth"].items() if by_video[video] != match}
        held_truth = {video: points for video, points in plan["truth"].items() if by_video[video] == match}
        thresholds = audio.fit(fitting, fit_truth, len(matches) - 1)
        fold = {policy: {"threshold": threshold, **audio.evaluate(held, held_truth, threshold)} for policy, threshold in thresholds.items()}
        fold["diagnostics"] = diagnostic(held, held_truth, thresholds[PRIMARY])
        folds[match] = fold
        heldout.extend(held)
    policies = ("max_f1", "max_1_fp_per_match", "max_2_fp_per_match", "max_4_fp_per_match")
    totals = {policy: {key: sum(fold[policy][key] for fold in folds.values()) for key in ("tp", "fp", "fn")} for policy in policies}
    ap = audio.summarize({"Goal": heldout}, {"Goal": plan["truth"]}, {"Goal": 2.}, plan["deltas"], by_video)["local_tight_average_map"]
    summary = {}
    for policy, counts in totals.items():
        tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
        summary[policy] = {**counts, "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.,
            "precision": tp / (tp + fp) if tp + fp else 0., "recall": tp / (tp + fn), "fp_per_match": fp / len(matches)}
    return {"folds": folds, "totals": totals, "summary": summary, "local_tight_ap": ap,
        "duplicate_fp": sum(fold["diagnostics"]["near_reference_duplicate_fp"] for fold in folds.values()),
        "other_fp": sum(fold["diagnostics"]["other_fp"] for fold in folds.values()),
        "close_selected_pairs": sum(fold["diagnostics"]["selected_pairs_within_4s"] for fold in folds.values())}


def validate_control(actual, expected, weights=None):
    if actual["totals"] != expected["totals"] or actual["local_tight_ap"] != expected["local_tight_ap"]:
        raise ValueError("H09 baseline did not reproduce the verified event report")
    for match, fold in actual["folds"].items():
        for policy in actual["totals"]:
            if fold[policy] != expected["folds"][match][policy]:
                raise ValueError("H09 baseline fold/threshold changed")
        if weights is not None and weights[match] != expected["folds"][match]["audio_weight"]:
            raise ValueError("H09 baseline audio weights changed")


def source_scores(plan, name):
    source = plan["sources"][name]
    if source["kind"] == "probability":
        saved = runner.load_tensor(ROOT / source["scores"])
        if saved["identity"] != source["identity"] or runner.digest(ROOT / source["scores"]) != source["scores_sha256"]:
            raise ValueError("Source scores changed")
        scores = saved["scores"]
    else:
        chunks = []
        for i, video in enumerate(plan["half_order"]):
            path = full.WORK / "cache/scores/assessment" / f"half-{i:02d}.pt"
            ref = next(item for item in source["score_files"] if ROOT / item["path"] == path)
            if runner.digest(path) != ref["sha256"]:
                raise ValueError("Adapted source scores changed")
            saved = runner.load_tensor(path)
            if saved["video"] != video or saved["rows_sha256"] != full.pilot.identity(plan["grouped"][video]):
                raise ValueError("Adapted half order changed")
            chunks.append(saved["logits"]["adapt"])
        scores = torch.cat(chunks).sigmoid()
    validate_probability(scores)
    return scores.double().numpy()


def run_case(plan, name, variant_name, sound, guard, run_id):
    path = WORK / "cache/cases" / name / f"{variant_name}.pt"
    stage_id = full.pilot.identity([run_id, name, variant_name])
    if path.exists():
        result = runner.load_tensor(path)
        if result["identity"] != stage_id:
            raise ValueError("Saved H09 case changed identity")
        return result
    guard.check(boundary=True)
    started = time.monotonic()
    grouped = {video: plan["grouped"][video] for video in plan["half_order"]}
    matches = sorted({rows[0]["match_id"] for rows in grouped.values()})
    variant = plan["budget"]["variants"][variant_name]
    if name == "audio-only":
        values = candidates(grouped, sound["scores"].numpy(), variant, sound["usable"].numpy()[:, None], guard.check)
        result = {"audio_only": evaluate_mode(plan, {0.: values}, dict.fromkeys(matches, 0.))}
        if variant_name == "control":
            validate_control(result["audio_only"], plan["audio_reference"])
    else:
        scores = source_scores(plan, name)
        weights = plan["primary_audio_weights"][name]
        by_weight = {}
        for weight in sorted({0., *weights.values()}):
            guard.check()
            values = np.where(sound["usable"].numpy()[:, None], (1 - weight) * scores + weight * sound["scores"].numpy(), scores)
            by_weight[weight] = candidates(grouped, values, variant, check=guard.check)
        result = {"video_only": evaluate_mode(plan, by_weight, dict.fromkeys(matches, 0.)),
                  "video_plus_audio": evaluate_mode(plan, by_weight, weights)}
        if variant_name == "control":
            for mode, actual in result.items():
                validate_control(actual, plan["sources"][name]["reference"][mode], weights if mode == "video_plus_audio" else None)
    payload = {"identity": stage_id, "source": name, "variant": variant_name, "results": result,
        "seconds": time.monotonic() - started, "baseline_verified": variant_name == "control"}
    guard.cache_write(path, payload)
    print(f"H09 complete {name}/{variant_name}: " + str({mode: value["summary"][PRIMARY] for mode, value in result.items()}), flush=True)
    return payload


def summary(plan, run_id):
    completed = {}
    for name in ["audio-only", *plan["sources"]]:
        for variant in plan["budget"]["variants"]:
            path = WORK / "cache/cases" / name / f"{variant}.pt"
            if path.exists():
                saved = runner.load_tensor(path)
                if saved["identity"] != full.pilot.identity([run_id, name, variant]):
                    raise ValueError("H09 summary identity changed")
                completed[f"{name}/{variant}"] = {"path": path.relative_to(ROOT).as_posix(), "sha256": runner.digest(path), **saved}
    expected = (1 + len(plan["sources"])) * len(plan["budget"]["variants"])
    runner.atomic_json(WORK / "summary.json", {"identity": run_id, "completed_cases": len(completed), "expected_cases": expected,
        "all_cases_complete": len(completed) == expected, "cases": completed,
        "variants_adopted": [], "test_used": False, "confirmation_panel_used": False})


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
    torch.set_num_threads(1)
    plan = prepare()
    WORK.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for work, resume in ((ROOT / "runs/sai-goal-test", False), (audio.WORK, False), (WORK, args.resume)):
            locks.enter_context(runner.locked_session(work, resume))
        runner.frozen_json(WORK / "plan.json", plan)
        if args.prepare:
            print("H09 CPU protocol frozen; no sweep, training or CUDA started")
            return
        run_id = full.pilot.identity(plan)
        guard = runner.Budget(plan["budget"], args.session_minutes, work=WORK, budget_file=BUDGET)
        sound = runner.load_tensor(audio.WORK / "assessment-scores.pt")
        try:
            runner.atomic_json(WORK / "session-status.json", {"identity": run_id, "status": "running"})
            names = ["audio-only", *plan["sources"]]
            # Reproduce every source control before spending time on changed variants.
            for variant in ["control", *[name for name in plan["budget"]["variants"] if name != "control"]]:
                for name in names:
                    run_case(plan, name, variant, sound, guard, run_id)
            summary(plan, run_id)
            runner.atomic_json(WORK / "session-status.json", {"identity": run_id, "status": "complete"})
            print(f"H09 postprocessing complete: {WORK / 'summary.json'}", flush=True)
        except runner.StopRun as error:
            summary(plan, run_id)
            runner.atomic_json(WORK / "session-status.json", {"identity": run_id, "status": "paused", "reason": str(error)})
            print(str(error), flush=True)
        except BaseException as error:
            runner.atomic_json(WORK / "session-status.json", {"identity": run_id, "status": "failed", "reason": str(error)})
            raise
        finally:
            guard.close()


if __name__ == "__main__":
    main()
