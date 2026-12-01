"""Compare both SlowFast Goal label recipes with leave-one-match-out thresholds."""

from pathlib import Path

import torch

from evaluate_quality_scale_postprocessing import score_matrix
from evaluate_quality_threshold_transfer import evaluate, fit, make_candidates
from run_sai_goal_centered import CONTROL, WORK, extractors, prepare, runner


def main():
    torch.set_num_threads(1)
    inputs, control, _, _, counts = prepare()
    centered = runner.read_json(WORK / "comparison.json")
    if (centered["identity"] != extractors.identity(runner.read_json(WORK / "plan.json"))
            or centered["label_counts"] != counts or centered["original"] != control["goal"]):
        raise ValueError("Centered comparison does not match the frozen inputs")
    grouped = inputs["extra_grouped"]
    match_by_video = {video: rows[0]["match_id"] for video, rows in grouped.items()}
    matches = sorted(set(match_by_video.values()))
    if len(matches) != 6:
        raise ValueError("Expected six development matches")
    truth = inputs["extra_truth"]["Goal"]
    result = {}
    for arm, folder, reference in (("original", CONTROL, control), ("centered", WORK, centered)):
        path = folder / "assessment-scores.pt"
        score_hash = runner.digest(path)
        if score_hash != reference["scores_sha256"][1]:
            raise ValueError(f"Assessment scores changed: {arm}")
        candidates = make_candidates(grouped, ["Goal"], score_matrix(path, grouped, ["Goal"]),
                                     4000, smooth_radius=2)["Goal"]
        folds = {}
        for match in matches:
            train = [row for row in candidates if match_by_video[row["video"]] != match]
            heldout = [row for row in candidates if match_by_video[row["video"]] == match]
            train_truth = {v: points for v, points in truth.items() if match_by_video[v] != match}
            heldout_truth = {v: points for v, points in truth.items() if match_by_video[v] == match}
            thresholds = fit(train, train_truth, len(matches) - 1)
            folds[match] = {key: {"threshold": threshold, **evaluate(heldout, heldout_truth, threshold)}
                            for key, threshold in thresholds.items()}
        totals = {policy: {key: sum(fold[policy][key] for fold in folds.values()) for key in ("tp", "fp", "fn")}
                  for policy in next(iter(folds.values()))}
        if any(values["tp"] + values["fn"] != 16 for values in totals.values()):
            raise ValueError("Unexpected Goal support")
        result[arm] = {"scores_sha256": score_hash, "totals": totals, "folds": folds}
        print(arm, totals, flush=True)
    runner.frozen_json(WORK / "threshold-transfer-lomo.json",
                       {"script_sha256": runner.digest(Path(__file__)), "radius_ms": 2500, "nms_ms": 4000,
                        "smooth_windows": 5, "assessment_matches": len(matches), "results": result})


if __name__ == "__main__":
    main()
