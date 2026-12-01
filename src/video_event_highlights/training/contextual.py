"""A small distance-weighted BCE adaptation, not the original CALF objective."""

import math

import torch
from torch.nn import functional as F


def context_weights(distances_ms, labels, positive_radius_ms=2500, outer_radius_ms=8000):
    if not (math.isfinite(positive_radius_ms) and math.isfinite(outer_radius_ms)
            and 0 <= positive_radius_ms < outer_radius_ms):
        raise ValueError("Expected finite, increasing context radii")
    if distances_ms.shape != labels.shape or labels.ndim != 2 or labels.shape[1] != 1:
        raise ValueError("Distances and labels must be aligned single-output columns")
    if (torch.isnan(distances_ms).any() or (distances_ms < 0).any()
            or not ((labels == 0) | (labels == 1)).all()):
        raise ValueError("Expected nonnegative distances and binary labels")
    if not torch.equal(distances_ms <= positive_radius_ms, labels.bool()):
        raise ValueError("Distances disagree with the existing centered labels")
    transition = ((distances_ms - positive_radius_ms) / (outer_radius_ms - positive_radius_ms)).clamp(0, 1)
    return torch.where(labels.bool(), torch.ones_like(labels), transition.to(labels.dtype))


def weighted_bce(logits, labels, weights):
    if logits.shape != labels.shape or weights.shape != labels.shape:
        raise ValueError("Logits, labels and weights must have the same shape")
    if not torch.isfinite(weights).all() or (weights < 0).any() or (weights > 1).any():
        raise ValueError("Loss weights must be finite values in [0, 1]")
    values = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    return (values * weights).sum() / weights.sum().clamp_min(torch.finfo(logits.dtype).eps)
