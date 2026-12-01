"""Run one resumable 8192-window composition experiment on the local CUDA machine."""

import argparse
import importlib.metadata
import math
from pathlib import Path
import tomllib

import torch

import run_sai19 as runner
from evaluate_quality_scale_postprocessing import score_matrix, validation_annotations
from evaluate_sai19_spotting import RADIUS, load_split
from evaluate_sai19_validation_postprocessing import VARIANTS, make_candidates, summarize
from prepare_sai_quality_scale import BASELINE, ROOT, WORK as SCALE, identity
from run_sai_quality_scale import FAMILY, HEAD, group_rows
from video_event_highlights.data.protocol import labels_for_window, normalise_events
from video_event_highlights.evaluation.spotting import calibrate_threshold, match_ranked

WORK = ROOT / "runs/sai-quality-composition"
BUDGET = ROOT / "configs/quality-composition-budget.json"
ORIGINAL_BUDGET = ROOT / "configs/budget.json"
ARM_REPLACEMENTS = {"goal-negatives": 256, "diverse-shots": 80}


def key(row):
    return row["video_path"], row["start_ms"], row["end_ms"]


def group_by_video(blocks):
    grouped = {}
    for block in blocks:
        grouped.setdefault(block[0]["video_path"], []).extend(block)
    return grouped


def load_inputs(name):
    manifest_path = WORK / "composition-plan.json"
    manifest = runner.read_json(manifest_path)
    if manifest["schema_version"] != 1:
        raise ValueError("Unsupported composition plan version")
    paths = {
        "parent_scale_sha256": SCALE / "scale-plan.json",
        "parent_pilot_sha256": SCALE / "pilot.json",
        "parent_additional_validation_sha256": SCALE / "additional-validation.json",
        "parent_repair_sha256": SCALE / "train-repair.json",
        "parent_additional_validation_plan_sha256": SCALE / "additional-validation-plan.json",
        "parent_run_plan_sha256": SCALE / "run-plan.json",
    }
    for field, path in paths.items():
        if runner.digest(path) != manifest[field]:
            raise ValueError(f"Parent experiment artifact changed: {path}")
    scale, pilot, measured, repair, extra, parent = (runner.read_json(path) for path in paths.values())
    parent_id = identity(parent)
    if (pilot["identity"] != parent_id or measured["identity"] != parent_id
            or repair["run_identity"] != parent_id or extra["identity"] != identity([parent_id, extra["chunks"]])
            or measured["train_repair_sha256"] != manifest["parent_repair_sha256"]
            or pilot["train_repair_sha256"] != manifest["parent_repair_sha256"]):
        raise ValueError("Parent cache and report identities differ")
    for source, expected in parent["code_sha256"].items():
        if source == "scripts/run_sai_quality_scale.py":
            expected = repair["launcher_sha256"]
        if runner.digest(ROOT / source) != expected:
            raise ValueError(f"Parent implementation changed: {source}")

    old_path = BASELINE / "train-valid-plan.json"
    recipe_path = BASELINE / "spotting-v1/frozen-recipe.json"
    if (runner.digest(old_path) != scale["baseline_plan_sha256"]
            or runner.digest(recipe_path) != parent["baseline_recipe_sha256"]):
        raise ValueError("Historical validation inputs changed")
    old, recipe = runner.read_json(old_path), runner.read_json(recipe_path)
    classes = manifest["classes"]
    if (classes != scale["classes"] or classes != old["classes"] or classes != recipe["classes"]
            or recipe["radius_ms"] != RADIUS or recipe["nms_ms"] != VARIANTS["baseline"]["nms_ms"]
            or measured["thresholds"] != recipe["heads"][HEAD]["thresholds"]):
        raise ValueError("Class order or evaluation recipe changed")
    for source, expected in old["provenance"].items():
        if source.startswith("configs") and runner.digest(ROOT / source) != expected:
            raise ValueError(f"Historical experiment config changed: {source}")

    task = tomllib.loads((ROOT / "configs/task.toml").read_text(encoding="utf-8"))
    dataset = ROOT / task["dataset"]["root"]
    labels = dataset / task["dataset"]["validation_manifest"]
    train_labels = dataset / task["dataset"]["train_manifest"]
    for path in (labels, train_labels):
        if runner.digest(path) != scale["source_sha256"][path.relative_to(ROOT).as_posix()]:
            raise ValueError(f"Source annotations changed: {path}")
    grouped, truth, old_id = load_split("valid", old, task)
    extra_grouped = group_by_video(extra["chunks"])
    extra_matches = {rows[0]["match_id"] for rows in extra_grouped.values()}
    if (extra_matches != set(scale["additional_valid_matches"])
            or extra_matches & {rows[0]["match_id"] for rows in grouped.values()}):
        raise ValueError("Additional validation matches do not match the frozen split")
    extra_truth = validation_annotations(labels, extra_grouped, classes)

    original_train = old["splits"]["train"]
    extra_train = group_rows(scale["additional_train"])
    block = repair["block_index"]
    if extra_train[block] != [repair["original"]]:
        raise ValueError("Parent repaired block has moved")
    extra_train[block] = [repair["replacement"]]
    extra_rows = [row for block in extra_train for row in block]
    original_keys = {key(row) for block in original_train + extra_train for row in block}
    video_index = ROOT / "experiments/manifests/soccernet-v1/videos.json"
    if runner.digest(video_index) != scale["source_sha256"][video_index.relative_to(ROOT).as_posix()]:
        raise ValueError("Source video index changed")
    video_meta = {row["video_path"]: row for row in runner.read_json(video_index)}
    arm = manifest["arms"][name]
    indices, added = arm["removed_additional_indices"], arm["added"]
    replacements = ARM_REPLACEMENTS[name]
    if (sum(map(len, original_train)) != 4096 or len(extra_rows) != 4096 or len(original_keys) != 8192
            or len(indices) != replacements or len(added) != len(indices) or indices != sorted(set(indices))
            or not all(type(i) is int and 0 <= i < len(extra_rows) for i in indices)
            or len({key(row) for row in added}) != len(added) or any(key(row) in original_keys for row in added)):
        raise ValueError(f"Expected {replacements} distinct one-for-one replacements in the 8192-window plan")
    wanted = {row["video_path"] for row in added}
    annotations = {}
    for item in runner.read_json(train_labels)["data"]:
        video = item["inputs"][0]["path"]
        if video in wanted:
            annotations[video], _ = normalise_events(item["events"], video_meta[video]["duration_ms"])
    for i, row in zip(indices, added):
        original = extra_rows[i]
        source = video_meta[row["video_path"]]
        stat = (dataset / row["video_path"]).stat()
        if (row["split"] != "train" or row["target"] != original["target"]
                or any(row[field] != source[field] for field in ("split", "match_id", "duration_ms"))
                or row["video_path"] != original["video_path"]
                or not 0 <= row["start_ms"] < row["end_ms"] <= row["duration_ms"]
                or row["end_ms"] - row["start_ms"] != task["window"]["duration_ms"]
                or labels_for_window(annotations[row["video_path"]], classes, row["start_ms"], row["end_ms"])
                != row["target"]
                or stat.st_size != source["bytes"] or stat.st_mtime_ns != row["source_mtime_ns"]):
            raise ValueError(f"Invalid replacement for additional training index {i}")

    post_path = SCALE / "additional-validation-postprocessing.json"
    post = runner.read_json(post_path)
    control = post["results"]["8192"]
    for path, expected in ((SCALE / "additional-valid-8192-scores.pt", control["additional_scores_sha256"]),
                           (SCALE / "heads" / HEAD / "valid-scores.pt", control["calibration_scores_sha256"]),
                           (labels, post["validation_labels_sha256"])):
        if runner.digest(path) != expected:
            raise ValueError(f"Control scores or labels changed: {path}")
    if (post["additional_plan_sha256"] != manifest["parent_additional_validation_plan_sha256"]
            or post["calibration_plan_sha256"] != scale["baseline_plan_sha256"]
            or post["radius_ms"] != RADIUS or post["tight_delta_seconds"] != recipe["delta_grids_seconds"][0]):
        raise ValueError("Control postprocessing does not match the evaluation recipe")

    raw_control = measured["arms"]["8192"]
    control_variants = {name: control["variants"][name] for name in ("baseline", "smooth_5")}
    control_summary = {"raw_shared": {"event_macro_f1": raw_control["event_macro_f1_at_2500ms"],
                                      "local_tight_average_map": raw_control["local_tight_average_map"],
                                      "fp_per_match": raw_control["false_positives_per_match"],
                                      "classes": raw_control["classes"], "thresholds": measured["thresholds"]},
                       "variants": control_variants}
    caches = [(BASELINE, "train", original_train, old_id), (SCALE, "train-extra", extra_train, parent_id),
              (BASELINE, "valid", old["splits"]["valid"], old_id),
              (SCALE, "additional-valid", extra["chunks"], extra["identity"])]
    return {"dataset": dataset, "manifest_sha256": runner.digest(manifest_path), "parent": parent,
            "classes": classes, "indices": indices, "added": added, "caches": caches,
            "grouped": grouped, "truth": truth, "extra_grouped": extra_grouped, "extra_truth": extra_truth,
            "shared": measured["thresholds"], "deltas": recipe["delta_grids_seconds"][0],
            "control": control_summary,
            "control_postprocessing_sha256": runner.digest(post_path)}


def cache_path(root, split, index):
    return root / "cache" / FAMILY / split / f"{index:05d}.pt"


def read_cache(parts, nclasses, guard):
    count = sum(len(block) for _, _, blocks, _ in parts for block in blocks)
    x = torch.empty((count, *runner.FAMILIES[FAMILY]), dtype=torch.float32)
    masks = torch.empty(x.shape[:2], dtype=torch.bool)
    targets = torch.empty((count, nclasses), dtype=torch.float32)
    offset = 0
    for root, split, blocks, expected in parts:
        for i, block in enumerate(blocks):
            guard.check(boundary=True)
            path = cache_path(root, split, i)
            data = runner.load_tensor(path)
            features, mask = data["features"], data["padded"]
            end = offset + len(block)
            if (data["identity"] != expected or data["index"] != i or features.shape != x[offset:end].shape
                    or features.dtype != x.dtype or mask.shape != masks[offset:end].shape or mask.dtype != masks.dtype
                    or not torch.isfinite(features).all()):
                raise ValueError(f"Parent cache block changed: {path}")
            x[offset:end].copy_(features)
            masks[offset:end].copy_(mask)
            targets[offset:end] = torch.tensor([row["target"] for row in block], dtype=torch.float32)
            offset = end
    return x, masks, targets


def apply_replacements(train, added, indices, rows, extraction_blocks):
    ordered = {key(row): i for i, row in enumerate(row for block in extraction_blocks for row in block)}
    source = [ordered[key(row)] for row in rows]
    destination = [4096 + i for i in indices]
    if not torch.equal(train[2][destination], added[2][source]):
        raise ValueError("Feature assembly changed training targets")
    train[0][destination] = added[0][source]
    train[1][destination] = added[1][source]


def compare(inputs, calibration_path, extra_path):
    classes = inputs["classes"]
    grouped, truth = inputs["grouped"], inputs["truth"]
    measured, measured_truth = inputs["extra_grouped"], inputs["extra_truth"]
    original_scores = score_matrix(calibration_path, grouped, classes)
    extra_scores = score_matrix(extra_path, measured, classes)
    match_by_video = {video: rows[0]["match_id"] for video, rows in measured.items()}
    support = {label: sum(map(len, truth[label].values())) for label in classes}
    variants = {}
    for name in ("baseline", "smooth_5"):
        settings = VARIANTS[name]
        original = make_candidates(grouped, classes, original_scores, **settings)
        thresholds = {label: calibrate_threshold(*match_ranked(original[label], truth[label], RADIUS), support[label])
                      for label in classes}
        candidates = make_candidates(measured, classes, extra_scores, **settings)
        variants[name] = {"settings": settings, **summarize(candidates, measured_truth, thresholds,
                                                          inputs["deltas"], match_by_video)}
        if name == "baseline":
            raw_shared = summarize(candidates, measured_truth, inputs["shared"], inputs["deltas"], match_by_video)
    return {"raw_shared": raw_shared, "variants": variants}


def run(inputs, work, arm, session_minutes):
    runner.torch = torch
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the manual experiment")
    old_env = inputs["parent"]["environment"]
    env = {"torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
           "packages": {name: importlib.metadata.version(name) for name in old_env["packages"]}}
    if env != old_env:
        raise ValueError("CUDA environment differs from the parent experiment")
    code = [Path(__file__), ROOT / "scripts/evaluate_quality_scale_postprocessing.py",
            ROOT / "scripts/evaluate_sai19_validation_postprocessing.py"]
    plan = {"arm": arm, "manifest_sha256": inputs["manifest_sha256"],
            "control_postprocessing_sha256": inputs["control_postprocessing_sha256"],
            "budget_sha256": runner.digest(BUDGET), "environment": env,
            "code_sha256": {path.resolve().relative_to(ROOT).as_posix(): runner.digest(path) for path in code}}
    run_id = identity(plan)
    runner.frozen_json(work / "run-plan.json", plan)
    budget = {**runner.read_json(ORIGINAL_BUDGET), **runner.read_json(BUDGET)}
    status = work / "session-status.json"
    report = work / "comparison.json"
    if report.exists():
        if runner.read_json(report)["identity"] != run_id:
            raise ValueError("Completed report belongs to another run")
        runner.atomic_json(status, {"arm": arm, "status": "completed"})
        print(f"Already completed: {report}", flush=True)
        return
    guard = runner.Budget(budget, session_minutes, work=work, budget_file=BUDGET)
    try:
        guard.check(boundary=True)
        runner.atomic_json(status, {"arm": arm, "status": "running"})
        base_train, extra_train, early_stop, assessment = inputs["caches"]
        classes = inputs["classes"]
        head = work / "heads" / HEAD
        training_path = head / "validation.json"
        if not training_path.exists():
            blocks = group_rows(inputs["added"])
            print(f"{arm}: preparing {len(inputs['added'])} replacement windows", flush=True)
            added = runner.cache_split(FAMILY, inputs["dataset"], "train-replacements", blocks, guard, run_id, work=work)
            print(f"{arm}: reading the parent train and early-stopping caches", flush=True)
            train = read_cache([base_train, extra_train], len(classes), guard)
            valid = read_cache([early_stop], len(classes), guard)
            apply_replacements(train, added, inputs["indices"], inputs["added"], blocks)
            runner.train_head(FAMILY, "transformer", train, valid, budget, guard, run_id, classes, work=work)
            del train, valid, added
        training = runner.read_json(training_path)
        best = head / "best.pt"
        if training["identity"] != run_id:
            raise ValueError("Training report belongs to another run")
        best_sha = runner.digest(best)
        scores_path = work / "additional-valid-scores.pt"
        marker = work / "additional-valid.json"
        if not marker.exists():
            print(f"{arm}: scoring the six additional validation matches from cache", flush=True)
            valid = read_cache([assessment], len(classes), guard)
            checkpoint = runner.load_tensor(best)
            if checkpoint["identity"] != run_id or checkpoint["epoch"] != training["epoch"]:
                raise ValueError("Best checkpoint and training report differ")
            model, forward = runner.make_head(FAMILY, "transformer")
            model.load_state_dict(checkpoint["model"])
            loss, scores = runner.evaluate(model, forward, valid, budget["head_batch_size"], guard)
            runner.atomic_bytes(scores_path, runner.tensor_bytes(scores))
            runner.atomic_json(marker, {"identity": run_id, "weight_sha256": best_sha,
                                        "scores_sha256": runner.digest(scores_path), "loss": loss})
            del valid, model, forward
        scored = runner.read_json(marker)
        if (scored["identity"] != run_id or scored["weight_sha256"] != best_sha
                or scored["scores_sha256"] != runner.digest(scores_path)):
            raise ValueError("Saved assessment scores do not match this checkpoint")
        guard.check(boundary=True)
        calibration_path = head / "valid-scores.pt"
        results = compare(inputs, calibration_path, scores_path)
        steps = 8192 // budget["head_batch_size"]
        runner.atomic_json(report, {"identity": run_id, "arm": arm, "classes": classes, "seed": budget["seed"][0],
                                    "calibration_scores_sha256": runner.digest(calibration_path),
                                    "additional_scores_sha256": scored["scores_sha256"], "weights_sha256": best_sha,
                                    "control_8192": inputs["control"], "treatment_8192": results,
                                    "training": {"windows": 8192, "replacements": len(inputs["added"]),
                                                 "best_epoch": training["epoch"], "steps_at_best": steps * training["epoch"],
                                                 "steps_total": steps * len(training["history"])}})
        runner.atomic_json(status, {"arm": arm, "status": "completed"})
        print(f"Stage complete: {report}", flush=True)
    except runner.StopRun as error:
        runner.atomic_json(status, {"arm": arm, "status": "stopped", "reason": str(error)})
        print(str(error), flush=True)
    except Exception as error:
        runner.atomic_json(status, {"arm": arm, "status": "failed", "reason": str(error)})
        raise
    finally:
        guard.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARM_REPLACEMENTS, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--pause", action="store_true")
    action.add_argument("--resume", action="store_true")
    action.add_argument("--check", action="store_true", help="Check inputs and cache files on CPU")
    parser.add_argument("--session-minutes", type=float)
    args = parser.parse_args()
    work = WORK / args.arm
    if args.pause:
        if not work.is_dir():
            parser.error("The selected arm has not started")
        (work / runner.PAUSE.name).touch()
        print("Pause requested. Wait for the running process to exit.")
        return
    if not args.check and (args.session_minutes is None or not math.isfinite(args.session_minutes) or args.session_minutes <= 0):
        parser.error("Specify positive --session-minutes")
    inputs = load_inputs(args.arm)
    if args.check:
        for root, split, blocks, _ in inputs["caches"]:
            for i in range(len(blocks)):
                path = cache_path(root, split, i)
                if not path.is_file():
                    raise FileNotFoundError(path)
        print(f"Checked {args.arm}: {len(inputs['added'])} label-preserving replacements; all parent cache blocks are available.")
        return
    work.mkdir(parents=True, exist_ok=True)
    with runner.locked_session(WORK, False), runner.locked_session(work, args.resume):
        run(inputs, work, args.arm, args.session_minutes)


if __name__ == "__main__":
    main()
