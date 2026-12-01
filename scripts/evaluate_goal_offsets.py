"""Keep frozen class scores and change timestamps before the existing hard NMS."""

import statistics

import numpy as np

import run_sai_goal_audio as audio
from video_event_highlights.evaluation.spotting import match_ranked
from video_event_highlights.inference.events import select_events


def candidates(group, scores, offsets_ms, available=None):
    count = sum(map(len, group.values()))
    if scores.shape != (count, 1) or offsets_ms.shape != (count, 1):
        raise ValueError("Scores and offsets must follow the frozen window order")
    if not np.isfinite(scores).all() or not np.isfinite(offsets_ms).all():
        raise ValueError("Nonfinite scores or offsets")
    if (np.abs(offsets_ms) > 2500.001).any():
        raise ValueError("Offset exceeds the fixed 2500 ms radius")
    if available is not None and available.shape != scores.shape:
        raise ValueError("Availability must follow the frozen window order")
    result, index = [], 0
    for video, windows in group.items():
        values = audio.transform_scores(scores[index:index + len(windows)], smooth_radius=1)
        if available is not None:
            values = np.where(available[index:index + len(windows)], values, -1.)
        shifted = []
        for i, (row, score) in enumerate(zip(windows, values.tolist(), strict=True)):
            timestamp = (row["start_ms"] + row["end_ms"]) / 2 + float(offsets_ms[index + i, 0])
            timestamp = max(0., min(timestamp, row["duration_ms"] - 1.))
            shifted.append({"start_ms": timestamp, "end_ms": timestamp, "scores": score})
        result.extend({**row, "video": video} for row in select_events(shifted, ["Goal"], [0.], 4000))
        index += len(windows)
    return result


def error_details(predictions, truth, by_video, folds):
    selected = [row for row in predictions
                if row["score"] >= folds[by_video[row["video"]]]["max_f1"]["threshold"]]
    ranked, matches = match_ranked(selected, truth, 2500)
    events = []
    for row, match in zip(ranked, matches, strict=True):
        if match is not None:
            video, index = match
            target = truth[video][index]
            events.append({"video": video, "target_ms": target, "prediction_ms": row["timestamp_ms"],
                           "absolute_error_ms": abs(target - row["timestamp_ms"])})
    errors = [row["absolute_error_ms"] for row in events]
    return {"matched_events": len(events), "selected_events": len(selected),
            "mean_absolute_error_ms": statistics.mean(errors) if errors else None,
            "median_absolute_error_ms": statistics.median(errors) if errors else None,
            "events": events}


def compare(inputs, video, sound, usable, offsets_ms):
    group, truth = inputs["extra_grouped"], inputs["extra_truth"]["Goal"]
    by_video = {video: rows[0]["match_id"] for video, rows in group.items()}
    matches = sorted(set(by_video.values()))
    zero = np.zeros_like(offsets_ms)
    video_candidates = candidates(group, video, offsets_ms)
    results = audio.baseline.comparison(inputs, {
        "video_only": video_candidates, "audio_only": candidates(group, sound, zero, usable)})
    mixed = {0.: video_candidates}
    if usable.any():
        mixed.update({weight: candidates(group, np.where(usable, (1 - weight) * video + weight * sound, video),
                                         offsets_ms) for weight in audio.AUDIO_WEIGHTS[1:]})
    folds, heldout_candidates = {}, []
    for match in matches:
        fit_truth = {name: points for name, points in truth.items() if by_video[name] != match}
        hold_truth = {name: points for name, points in truth.items() if by_video[name] == match}
        options = []
        for weight, predictions in mixed.items():
            fit_predictions = [row for row in predictions if by_video[row["video"]] != match]
            thresholds = audio.fit(fit_predictions, fit_truth, len(matches) - 1)
            counts = audio.evaluate(fit_predictions, fit_truth, thresholds[audio.PRIMARY])
            options.append((counts["tp"], -counts["fp"], -weight, thresholds))
        _, _, negative_weight, thresholds = max(options, key=lambda option: option[:3])
        weight = -negative_weight or 0.
        held = [row for row in mixed[weight] if by_video[row["video"]] == match]
        heldout_candidates.extend(held)
        folds[match] = {"audio_weight": weight, **{
            key: {"threshold": threshold, **audio.evaluate(held, hold_truth, threshold)}
            for key, threshold in thresholds.items()}}
    totals = {policy: {key: sum(fold[policy][key] for fold in folds.values()) for key in ("tp", "fp", "fn")}
              for policy in results["video_only"]["totals"]}
    ap = audio.summarize({"Goal": heldout_candidates}, {"Goal": truth}, {"Goal": 2.}, inputs["deltas"], by_video)
    results["video_plus_audio"] = {"totals": totals, "folds": folds,
                                   "local_tight_ap": ap["local_tight_average_map"]}
    timing = {mode: error_details(predictions, truth, by_video, results[mode]["folds"])
              for mode, predictions in (("video_only", video_candidates), ("video_plus_audio", heldout_candidates))}
    return {"results": results, "timing": timing}


def common_event_errors(control, shifted):
    result = {}
    for mode in ("video_only", "video_plus_audio"):
        def mapping(report):
            return {(row["video"], row["target_ms"]): row["absolute_error_ms"]
                    for row in report["timing"][mode]["events"]}
        left, right = mapping(control), mapping(shifted)
        common = sorted(left.keys() & right.keys())
        result[mode] = {"common_true_positives": len(common),
            "center_mean_absolute_error_ms": statistics.mean(left[key] for key in common) if common else None,
            "offset_mean_absolute_error_ms": statistics.mean(right[key] for key in common) if common else None}
    return result
