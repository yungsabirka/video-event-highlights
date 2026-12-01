"""Turn per-window class scores into ranked event candidates.

Moved from ``scripts/evaluate_sai19_validation_postprocessing.py`` so the
demo pipeline and the evaluation code share one implementation.
"""

from __future__ import annotations

import numpy as np

from .events import select_events

NOT_A_PEAK = -1.0


def smooth_scores(values: np.ndarray, radius: int) -> np.ndarray:
    """Moving average over ``2 * radius + 1`` windows, truncated at the edges."""
    values = np.asarray(values, dtype=np.float64)
    if radius <= 0 or len(values) == 0:
        return values
    return np.array([values[max(0, i - radius):i + radius + 1].mean(axis=0) for i in range(len(values))])


def keep_local_peaks(values: np.ndarray, radius: int) -> np.ndarray:
    """Keep scores that are local maxima within ``radius`` windows; mark the rest ``-1``.

    On a plateau the earliest window wins: a peak must be strictly greater
    than earlier neighbours and at least as large as later ones.
    """
    values = np.asarray(values, dtype=np.float64)
    if radius <= 0 or len(values) == 0:
        return values
    peaks = np.ones(values.shape, dtype=bool)
    for offset in range(1, min(radius + 1, len(values))):
        peaks[offset:] &= values[offset:] > values[:-offset]
        peaks[:-offset] &= values[:-offset] >= values[offset:]
    return np.where(peaks, values, NOT_A_PEAK)


def transform_scores(values: np.ndarray, smooth_radius: int = 0, peak_radius: int = 0) -> np.ndarray:
    """Optionally smooth, then optionally keep local peaks."""
    return keep_local_peaks(smooth_scores(values, smooth_radius), peak_radius)


def video_candidates(windows: list[dict], scores: np.ndarray, classes: list[str], nms_ms: float,
                     smooth_radius: int = 0, peak_radius: int = 0) -> list[dict]:
    """All candidates of one video, after score transforms and per-class suppression.

    ``windows`` are dicts with ``start_ms``/``end_ms``; ``scores`` has one row
    per window and one column per class. No threshold is applied, so the result
    can be ranked for AP or thresholded later.
    """
    if len(windows) != len(scores):
        raise ValueError("Need exactly one score row per window")
    values = transform_scores(scores, smooth_radius, peak_radius)
    rows = [{**window, "scores": row} for window, row in zip(windows, values.tolist())]
    return select_events(rows, classes, [0.0] * len(classes), nms_ms)


def precision_threshold(ranked: list[dict], matched: list, minimum_tp: int, fallback: float) -> float:
    """Lowest score cut-off with the best precision among those keeping ``minimum_tp`` hits.

    ``ranked`` is sorted by descending ``score``; ``matched[i]`` is ``None`` for
    a false positive. Cuts are only placed between different scores, so tied
    candidates are always kept or dropped together.
    """
    if not minimum_tp:
        return fallback
    best = (0.0, 0, fallback)
    tp = 0
    for i, (row, match) in enumerate(zip(ranked, matched), start=1):
        tp += match is not None
        if tp < minimum_tp or (i < len(ranked) and row["score"] == ranked[i]["score"]):
            continue
        best = max(best, (tp / i, tp, row["score"]))
    return best[-1]
