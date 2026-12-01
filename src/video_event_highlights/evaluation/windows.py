"""Diagnostic window metrics; these are not event-spotting average-mAP."""

import numpy as np
import torch
from sklearn.metrics import average_precision_score


def window_metrics(target: torch.Tensor, scores: torch.Tensor, classes: list[str], threshold=0.5):
    truth, probability = target.cpu().numpy(), scores.cpu().numpy()
    if truth.shape != probability.shape or truth.ndim != 2 or truth.shape[1] != len(classes):
        raise ValueError("Metric shape mismatch")
    if not np.isfinite(probability).all() or not np.isin(truth, [0, 1]).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("Invalid metric targets or probabilities")
    prediction = probability >= threshold
    result = {}
    for k, name in enumerate(classes):
        positive = truth[:, k].astype(bool)
        tp = int((prediction[:, k] & positive).sum())
        fp = int((prediction[:, k] & ~positive).sum())
        fn = int((~prediction[:, k] & positive).sum())
        precision = tp / (tp+fp) if tp+fp else 0.0
        recall = tp / (tp+fn) if tp+fn else 0.0
        f1 = 2*tp / (2*tp+fp+fn) if 2*tp+fp+fn else 0.0
        result[name] = {"support": int(positive.sum()), "tp": tp, "fp": fp, "fn": fn,
                        "precision": precision, "recall": recall, "f1": f1,
                        "ap": float(average_precision_score(positive, probability[:, k])) if positive.any() else None}
    ap = [row["ap"] for row in result.values() if row["ap"] is not None]
    return {"macro_f1": float(np.mean([row["f1"] for row in result.values()])),
            "window_map": float(np.mean(ap)) if ap else None, "threshold": threshold, "per_class": result}
