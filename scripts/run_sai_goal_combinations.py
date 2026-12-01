"""SAI-39A: manual CPU screening of fixed compatible seed42 combinations."""
import argparse
from contextlib import ExitStack
import math
from pathlib import Path
import time

import numpy as np
import torch

import run_sai_goal_postprocessing as previous
from video_event_highlights.inference.events import select_events

ROOT, runner, audio = previous.ROOT, previous.runner, previous.audio
WORK = ROOT / "runs/sai-goal-combinations"
BUDGET = ROOT / "configs/goal-combinations-budget.json"
PRIMARY = "max_1_fp_per_match"
MODES = ("video_only", "video_plus_audio")


def case_id(source, variant, offset):
    return f"{source}--{variant}--{'offset' if offset else 'center'}"


def cases_for(budget):
    return [{"id": case_id(source, variant, offset), "source": source, "model": options["model"],
             "variant": variant, "offset": offset}
            for source, options in budget["source_options"].items()
            for offset in options["offsets"] for variant in options["variants"]]


def prepare():
    parent_path = previous.WORK / "plan.json"
    parent, check = runner.read_json(parent_path), runner.read_json(previous.WORK / "verification.json")
    if not check["all_63_cases_recomputed_exactly_from_source_scores"] or runner.digest(parent_path) != check["protocol_sha256"]:
        raise ValueError("Verify H09 before combination screening")
    for path, sha in parent["provenance"].items():
        if runner.digest(ROOT / path) != sha:
            raise ValueError(f"Verified H09 source changed: {path}")
    budget = runner.read_json(BUDGET)
    paths = [Path(__file__), BUDGET, parent_path, previous.WORK / "verification.json",
             ROOT / "scripts/run_sai_goal_postprocessing.py", ROOT / "scripts/run_sai_goal_audio.py",
             ROOT / "scripts/evaluate_quality_threshold_transfer.py", ROOT / "scripts/evaluate_sai19_validation_postprocessing.py",
             ROOT / "scripts/evaluate_sai19_spotting.py", ROOT / "scripts/run_sai19.py",
             ROOT / "src/video_event_highlights/inference/events.py",
             ROOT / "src/video_event_highlights/evaluation/spotting.py", ROOT / "tests/test_goal_combinations.py"]
    offsets = {}
    h03 = ROOT / "runs/sai-goal-offset"
    offset_plan, offset_check = runner.read_json(h03 / "plan.json"), runner.read_json(h03 / "verification.json")
    if not offset_check["all_four_paired_reports_reproduced_exactly"]:
        raise ValueError("Verify H03 before using its trained offset regressors")
    # These crop features share the same H01 tensors and global row order. The
    # full-frame SlowFast source is deliberately excluded from this mapping.
    h04_path = ROOT / "runs/sai-goal-context-loss/plan.json"
    if runner.read_json(h04_path)["h01_identity"] != offset_plan["h01_identity"]:
        raise ValueError("Offset and classifier crop-feature provenance differ")
    paths += [h03 / "plan.json", h03 / "verification.json", h04_path]
    for family in ("resnet18", "slowfast_r50"):
        folder = h03 / family
        complete = runner.read_json(folder / "complete.json")
        proof = offset_check["families"][family]
        if any(runner.digest(folder / name) != proof[field] for name, field in
               (("complete.json", "complete_sha256"), ("best.pt", "weights_sha256"), ("assessment-offsets.pt", "offsets_sha256"))):
            raise ValueError("Verified H03 offset artifacts changed")
        payload = runner.load_tensor(folder / "assessment-offsets.pt")
        if payload["identity"] != complete["identity"] or payload["offsets_ms"].shape != (33107, 1):
            raise ValueError("Offset tensor identity/shape changed")
        offsets[family] = {"path": (folder / "assessment-offsets.pt").relative_to(ROOT).as_posix(),
                           "sha256": proof["offsets_sha256"]}
        paths += [folder / name for name in ("complete.json", "best.pt", "assessment-offsets.pt")]
    cases = cases_for(budget)
    if len(cases) != 21 or any(c["offset"] and c["source"] not in ("pooling-h04", "slowfast-context", "slowfast-expanded") for c in cases):
        raise ValueError("Invalid fixed combination list or incompatible crop offset")
    source_plan = {key: parent[key] for key in ("sources", "grouped", "half_order", "truth", "deltas")}
    return {"stage": "SAI-39A", "phase": "seed42_cached_score_combinations", "budget": budget,
            **source_plan, "offsets": offsets, "cases": cases,
            "audio_scores": (audio.WORK / "assessment-scores.pt").relative_to(ROOT).as_posix(),
            "primary": PRIMARY,
            "fusion": "For each fixed case refit audio weight and all thresholds on the other five matches; never the heldout match",
            "source_selection": "Descriptive development tuning. A provisional training source must have a non-worse primary F1 in BOTH modes versus its anchor; rank fusion F1/AP then video F1/AP. Postprocessing may differ by mode for the same head",
            "repeat_selection": "Freeze training/postprocessing recipes before seed43/44. Report every seed, never select the best seed. Audio/backbones/offset regressors fixed; head-seed variability is conditional on them",
            "pending_training_combinations": [
                {"model": "x3d", "proposal": "H06 hard4096 crop features + H04 contextual negative weights; recompute weights for replaced rows, not original row indices"},
                {"model": "slowfast", "proposal": "H07 full-frame features + H04 contextual negative weights; fresh head compared with verified H07 BCE"}],
            "next_phase": "Two fresh seed42 combined-loss heads, compare to retained controls, freeze four recipes, then head repeats43/44; GPU launcher prepared after this CPU screening",
            "new_training": False, "new_model_inference": False, "gpu_used": False,
            "test_used": False, "confirmation_panel_used": False,
            "provenance": {path.relative_to(ROOT).as_posix(): runner.digest(path) for path in paths}}


def candidates(grouped, scores, variant, offsets=None, available=None):
    if variant["method"] != "hard" or variant["peak_radius"] != 0 or variant["smooth_radius"] < 0 or variant["radius_ms"] <= 0:
        raise ValueError("Only the fixed hard-NMS/smoothing combinations are supported")
    count = sum(len(rows) for rows in grouped.values())
    scores = np.asarray(scores)
    if scores.shape != (count, 1) or not np.isfinite(scores).all() or np.any(scores < 0) or np.any(scores > 1):
        raise ValueError("Invalid aligned probabilities")
    offsets = np.zeros_like(scores) if offsets is None else np.asarray(offsets)
    if offsets.shape != scores.shape or not np.isfinite(offsets).all() or np.any(np.abs(offsets) > 2500.001):
        raise ValueError("Invalid aligned offsets")
    if available is not None and (available.shape != scores.shape or available.dtype != np.bool_):
        raise ValueError("Invalid audio availability")
    result, offset = [], 0
    for video, rows in grouped.items():
        values = audio.transform_scores(scores[offset:offset+len(rows)], smooth_radius=variant["smooth_radius"])
        if available is not None:
            values = np.where(available[offset:offset+len(rows)], values, -1.)
        times = np.array([max(0., min((r["start_ms"]+r["end_ms"])/2 + float(offsets[offset+i, 0]), r["duration_ms"]-1.)) for i, r in enumerate(rows)])
        # Offsets may reverse neighbours or create duplicate timestamps. Hard NMS
        # ranks scores/times directly instead of requiring a sorted time grid.
        active = values[:, 0] >= 0
        for index in np.lexsort((np.arange(len(rows)), times, -values[:, 0])):
            if active[index]:
                result.append({"class": "Goal", "video": video, "timestamp_ms": float(times[index]), "score": float(values[index, 0])})
                active[np.abs(times-times[index]) < variant["radius_ms"]] = False
        offset += len(rows)
    return result


def compare(plan, video, sound, usable, variant, offsets, guard):
    grouped = {name: plan["grouped"][name] for name in plan["half_order"]}
    by_video = {name: rows[0]["match_id"] for name, rows in grouped.items()}
    matches = sorted(set(by_video.values()))
    by_weight = {}
    for weight in audio.AUDIO_WEIGHTS:
        guard.check()
        values = np.where(usable, (1-weight)*video + weight*sound, video)
        by_weight[weight] = candidates(grouped, values, variant, offsets)
    video_report = previous.evaluate_mode(plan, by_weight, dict.fromkeys(matches, 0.))
    weights = {}
    for heldout in matches:
        fit_truth = {name: t for name, t in plan["truth"].items() if by_video[name] != heldout}
        options = []
        for weight, predictions in by_weight.items():
            fitting = [row for row in predictions if by_video[row["video"]] != heldout]
            thresholds = audio.fit(fitting, fit_truth, len(matches)-1)
            counts = audio.evaluate(fitting, fit_truth, thresholds[PRIMARY])
            options.append((counts["tp"], -counts["fp"], -weight))
        weights[heldout] = -max(options)[2] or 0.
    fusion_report = previous.evaluate_mode(plan, by_weight, weights)
    for match, weight in weights.items():
        fusion_report["folds"][match]["audio_weight"] = weight
    return {"video_only": video_report, "video_plus_audio": fusion_report}


def choose_provisional(plan, cases):
    selected = {}
    for model, anchor in plan["budget"]["anchors"].items():
        baseline = cases[case_id(anchor, "control", False)]["results"]
        options = []
        for source, settings in plan["budget"]["source_options"].items():
            if settings["model"] != model:
                continue
            best = {}
            for mode in MODES:
                pool = [c for c in cases.values() if c["source"] == source]
                # Higher primary F1, then AP; exact ties prefer the unchanged case.
                best[mode] = max(pool, key=lambda c: (c["results"][mode]["summary"][PRIMARY]["f1"],
                    c["results"][mode]["local_tight_ap"], -int(c["offset"]), int(c["variant"] == "control"), c["id"]))
            if any(best[m]["results"][m]["summary"][PRIMARY]["f1"] < baseline[m]["summary"][PRIMARY]["f1"] for m in MODES):
                continue
            score = tuple(v for mode in ("video_plus_audio", "video_only") for v in
                          (best[mode]["results"][mode]["summary"][PRIMARY]["f1"], best[mode]["results"][mode]["local_tight_ap"]))
            options.append((score, source, best))
        if not options:
            raise ValueError("The unchanged anchor must remain selectable")
        _, source, best = max(options, key=lambda x: (x[0], x[1] == anchor, x[1]))
        selected[model] = {"source": source, "modes": {mode: {"case": c["id"], "variant": c["variant"],
            "offset": c["offset"], "metrics": c["results"][mode]["summary"][PRIMARY],
            "local_tight_ap": c["results"][mode]["local_tight_ap"]} for mode, c in best.items()},
            "provisional": True, "final_repeat_recipe_frozen": False}
    return selected


def run(plan, guard, run_id):
    source_plan = {key: plan[key] for key in ("sources", "half_order", "grouped")}
    scores = {source: previous.source_scores(source_plan, source) for source in plan["budget"]["source_options"]}
    sound = runner.load_tensor(ROOT / plan["audio_scores"])
    usable = sound["usable"].numpy()[:, None]
    offsets = {family: runner.load_tensor(ROOT / item["path"])["offsets_ms"].double().numpy() for family, item in plan["offsets"].items()}
    variants = runner.read_json(previous.BUDGET)["variants"]
    results = {}
    for spec in plan["cases"]:
        path = WORK / "cache" / (spec["id"] + ".pt")
        if path.exists():
            payload = runner.load_tensor(path)
            if payload["identity"] != run_id or payload["id"] != spec["id"]:
                raise ValueError("Saved combination has another identity")
        else:
            guard.check(boundary=True)
            start = time.monotonic()
            family = "resnet18" if spec["model"] == "resnet-pooling" else "slowfast_r50"
            shift = offsets[family] if spec["offset"] else np.zeros((33107, 1))
            result = compare(plan, scores[spec["source"]], sound["scores"].numpy(), usable, variants[spec["variant"]], shift, guard)
            if spec["variant"] == "control" and not spec["offset"]:
                for mode in MODES:
                    previous.validate_control(result[mode], plan["sources"][spec["source"]]["reference"][mode])
            payload = {"identity": run_id, **spec, "results": result, "seconds": time.monotonic()-start}
            guard.cache_write(path, payload)
            print(f"SAI-39A {len(results)+1}/{len(plan['cases'])}: {spec['id']}", flush=True)
        results[spec["id"]] = payload
    selection = choose_provisional(plan, results)
    runner.atomic_json(WORK / "selection.json", {"identity": run_id, "provisional": True, "models": selection,
        "pending_training_combinations": plan["pending_training_combinations"],
        "next_phase": plan["next_phase"], "repeat_seeds": [43, 44], "test_used": False, "confirmation_panel_used": False})
    runner.atomic_json(WORK / "summary.json", {"identity": run_id, "cases": results, "selection": selection,
        "case_files": {c["id"]: runner.digest(WORK / "cache" / (c["id"]+".pt")) for c in plan["cases"]},
        "new_training": False, "gpu_used": False, "test_used": False, "confirmation_panel_used": False})
    print(f"SAI-39A screening complete: {WORK / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(); action.add_argument("--prepare", action="store_true"); action.add_argument("--resume", action="store_true")
    parser.add_argument("--session-minutes", type=float); args = parser.parse_args()
    if not args.prepare and (args.session_minutes is None or not math.isfinite(args.session_minutes) or args.session_minutes <= 0):
        parser.error("Specify positive --session-minutes")
    runner.torch = torch; torch.set_num_threads(1)
    plan = prepare(); WORK.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for work, resume in ((previous.WORK, False), (ROOT / "runs/sai-goal-offset", False), (WORK, args.resume)):
            stack.enter_context(runner.locked_session(work, resume))
        runner.frozen_json(WORK / "plan.json", plan)
        if args.prepare:
            print(f"SAI-39A protocol prepared; no sweep/GPU/training: {WORK / 'plan.json'}"); return
        guard = runner.Budget(plan["budget"], args.session_minutes, work=WORK, budget_file=BUDGET)
        try:
            run(plan, guard, previous.full.pilot.identity(plan))
        except runner.StopRun as error:
            print(str(error), flush=True)
        finally:
            guard.close()


if __name__ == "__main__": main()
