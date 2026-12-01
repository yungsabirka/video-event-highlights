"""Local event diagnostics using one-to-one matching within each video half."""

import numpy as np


def match_ranked(predictions, truth, radius_ms):
    """Rank by confidence and match the closest available event in the same half."""
    ranked = sorted(predictions, key=lambda row: (-row["score"], row["video"], row["timestamp_ms"]))
    used = set()
    matches = []
    for prediction in ranked:
        video = prediction["video"]
        point = prediction["timestamp_ms"]
        options = [
            (abs(point - target), index)
            for index, target in enumerate(truth.get(video, []))
            if (video, index) not in used and abs(point - target) <= radius_ms
        ]
        match = None
        if options:
            _, index = min(options)
            match = (video, index)
            used.add(match)
        matches.append(match)
    return ranked, matches


def calibrate_threshold(ranked, matches, support):
    """Maximum event F1, preferring the higher threshold at a tie."""
    best = 0.0
    threshold = 2.0  # Disable this class when validation has no matched event.
    tp = 0
    for i, (row, match) in enumerate(zip(ranked, matches), start=1):
        tp += match is not None
        if i < len(ranked) and row["score"] == ranked[i]["score"]:
            continue
        f1 = 2 * tp / (support + i)
        if f1 > best:
            best, threshold = f1, row["score"]
    return threshold


def interpolated_ap(ranked, matches, support):
    if not support:
        return None
    if not ranked:
        return 0.0
    tp = np.cumsum([match is not None for match in matches])
    scores = np.array([row["score"] for row in ranked])
    ends = np.r_[scores[:-1] != scores[1:], True]
    recall = tp[ends] / support
    precision = (tp / np.arange(1, len(tp) + 1))[ends]
    return float(np.mean([max(precision[recall >= level], default=0.)
                          for level in np.linspace(0., 1., 11)]))
