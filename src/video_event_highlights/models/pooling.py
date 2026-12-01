"""Multi-label linear head on a temporal mean of frozen frame embeddings."""

import torch
from torch import nn


def temporal_mean(features: torch.Tensor, padded: torch.Tensor) -> torch.Tensor:
    valid = (~padded).to(features.dtype)
    if features.ndim != 3 or padded.shape != features.shape[:2] or (valid.sum(1) == 0).any():
        raise ValueError("Expected BTD features with at least one valid frame per window")
    return (features * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)


class PoolingHead(nn.Module):
    def __init__(self, input_dim=512, num_outputs=4):
        super().__init__()
        self.classifier = nn.Linear(input_dim, num_outputs)

    def forward(self, pooled):
        return self.classifier(pooled)
