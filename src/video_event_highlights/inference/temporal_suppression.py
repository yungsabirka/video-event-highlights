"""Deterministic temporal hard/linear-soft suppression for offline ablations."""
import numpy as np


def suppress(timestamps, scores, radius_ms=4000., method="hard", check=None):
    times, values = np.asarray(timestamps, dtype=np.float64), np.asarray(scores, dtype=np.float64).copy()
    if (times.ndim != 1 or values.shape != times.shape or not np.isfinite(times).all()
            or not np.isfinite(values).all() or np.any(np.diff(times) <= 0)
            or not np.isfinite(radius_ms) or radius_ms <= 0 or method not in ("hard", "linear_soft")):
        raise ValueError("Invalid ordered suppression inputs")
    if (((values < 0) & (values != -1)) | (values > 1)).any():
        raise ValueError("Expected probabilities or -1 for unavailable/nonpeak slots")
    selected = []
    if method == "hard":
        active = values >= 0
        for number, index in enumerate(np.lexsort((times, -values))):
            if check is not None and number % 128 == 0:
                check()
            if active[index]:
                selected.append((int(index), float(values[index])))
                active[np.abs(times - times[index]) < radius_ms] = False
    else:
        # Soares & Shah, arXiv:2206.07846v2 §5: f=min(distance/(w/2),1).
        # radius_ms is w/2; reselect the largest decayed confidence each iteration.
        values[values < 0] = 0
        while len(values):
            if check is not None and len(selected) % 128 == 0:
                check()
            index = int(np.argmax(values))  # Ordered input breaks ties by earlier time.
            score = float(values[index])
            if score <= 0:
                break
            selected.append((index, score))
            values[index] = 0
            values *= np.minimum(np.abs(times - times[index]) / radius_ms, 1.)
    return selected
