"""Transfer validation-calibrated postprocessing to the six additional matches."""

import argparse
from pathlib import Path
import tomllib

import numpy as np
import torch

from evaluate_sai19_validation_postprocessing import (
    HEAD, RADIUS, ROOT, RUN, VARIANTS, calibrate_threshold, digest,
    load_split, make_candidates, match_ranked, read, summarize,
)
from prepare_sai_quality_scale import WORK, identity
from run_sai19 import frozen_json
from video_event_highlights.data.protocol import normalise_events


def validation_annotations(path, grouped, classes):
    truth = {name: {} for name in classes}
    seen = set()
    for item in read(path)["data"]:
        video = item["inputs"][0]["path"]
        if video not in grouped:
            continue
        seen.add(video)
        events, _ = normalise_events(item["events"], grouped[video][0]["duration_ms"])
        for event in events:
            label = event["label"]
            if event["head"] == "action" and label in truth:
                truth[label].setdefault(video, []).append(event["position_ms"])
    if seen != grouped.keys():
        raise ValueError("Missing annotations for additional validation")
    return truth


def score_matrix(path, grouped, classes):
    matrix = torch.load(path, weights_only=True, map_location="cpu").numpy().astype(np.float64)
    shape = (sum(map(len, grouped.values())), len(classes))
    if matrix.shape != shape or not np.isfinite(matrix).all() or (matrix < 0).any() or (matrix > 1).any():
        raise ValueError(f"Invalid score matrix: {path}")
    return matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORK / "additional-validation-postprocessing.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    task = tomllib.loads((ROOT / "configs/task.toml").read_text(encoding="utf-8"))
    orig_path = RUN / "train-valid-plan.json"
    extra_path = WORK / "additional-validation-plan.json"
    orig_plan = read(orig_path)
    extra_plan = read(extra_path)
    scale_plan = read(WORK / "scale-plan.json")
    recipe = read(RUN / "spotting-v1/frozen-recipe.json")
    report = read(WORK / "additional-validation.json")
    classes = orig_plan["classes"]
    if (classes != scale_plan["classes"] or classes != recipe["classes"]
            or digest(orig_path) != recipe["validation_plan_sha256"]
            or RADIUS != recipe["radius_ms"] or recipe["nms_ms"] != VARIANTS["baseline"]["nms_ms"]
            or report["identity"] != identity(read(WORK / "run-plan.json"))
            or extra_plan["identity"] != identity([report["identity"], extra_plan["chunks"]])):
        raise ValueError("Validation plan or recipe differs from the frozen inputs")
    grouped, truth, orig_id = load_split("valid", orig_plan, task)
    extra_grouped = {}
    for block in extra_plan["chunks"]:
        extra_grouped.setdefault(block[0]["video_path"], []).extend(block)
    match_by_video = {video: rows[0]["match_id"] for video, rows in extra_grouped.items()}
    if set(match_by_video.values()) != set(scale_plan["additional_valid_matches"]):
        raise ValueError("Additional validation match IDs differ")
    if set(match_by_video.values()) & {rows[0]["match_id"] for rows in grouped.values()}:
        raise ValueError("Calibration and measurement matches overlap")
    labels = ROOT / task["dataset"]["root"] / task["dataset"]["validation_manifest"]
    extra_truth = validation_annotations(labels, extra_grouped, classes)
    deltas = recipe["delta_grids_seconds"][0]
    support = {label: sum(map(len, truth[label].values())) for label in classes}
    results = {}
    for size, folder, plan_id in (("4096", RUN / "heads" / HEAD, orig_id),
                                  ("8192", WORK / "heads" / HEAD, report["identity"])):
        if read(folder / "validation.json")["identity"] != plan_id:
            raise ValueError(f"Validation score provenance differs for {size}")
        orig_scores = folder / "valid-scores.pt"
        extra_scores = WORK / f"additional-valid-{size}-scores.pt"
        if size == "4096" and digest(orig_scores) != recipe["heads"][HEAD]["validation_scores_sha256"]:
            raise ValueError("Historical validation scores differ from the frozen recipe")
        first = score_matrix(orig_scores, grouped, classes)
        second = score_matrix(extra_scores, extra_grouped, classes)
        variants = {}
        for name in ("baseline", "smooth_5", "local_peak_3"):
            variant = VARIANTS[name]
            predictions = make_candidates(grouped, classes, first, **variant)
            thresholds = {label: calibrate_threshold(*match_ranked(predictions[label], truth[label], RADIUS),
                                                     support[label]) for label in classes}
            measured = make_candidates(extra_grouped, classes, second, **variant)
            variants[name] = {"settings": variant, **summarize(measured, extra_truth, thresholds,
                                                                  deltas, match_by_video)}
        results[size] = {"calibration_scores_sha256": digest(orig_scores),
                         "additional_scores_sha256": digest(extra_scores), "variants": variants}
    payload = {"calibration": "maximum event F1 on the two original validation matches",
               "measurement": "six additional validation matches, unchanged calibration thresholds",
               "radius_ms": RADIUS, "tight_delta_seconds": deltas, "validation_labels_sha256": digest(labels),
               "calibration_plan_sha256": digest(orig_path), "additional_plan_sha256": digest(extra_path),
               "script_sha256": digest(Path(__file__)), "results": results}
    frozen_json(args.output, payload)
    print(args.output)


if __name__ == "__main__":
    main()
