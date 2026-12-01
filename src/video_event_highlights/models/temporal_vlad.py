"""Small masked past/future NetVLAD adapter for cached video descriptors."""

import torch
from torch import nn
from torch.nn import functional as F


class MaskedNetVLAD(nn.Module):
    """Soft assignment and independent centers, with intra/global L2 normalization."""

    def __init__(self, dimensions: int, clusters: int):
        super().__init__()
        self.assignment = nn.Linear(dimensions, clusters)
        self.centers = nn.Parameter(F.normalize(torch.randn(clusters, dimensions), dim=-1))

    def forward(self, descriptors, padded):
        # Remove masked values before assignment as well as aggregation.
        descriptors = descriptors.masked_fill(padded.unsqueeze(-1), 0)
        weights = self.assignment(descriptors).softmax(-1)
        weights = weights.masked_fill(padded.unsqueeze(-1), 0)
        residuals = weights.transpose(1, 2).bmm(descriptors)
        residuals = residuals - weights.sum(1).unsqueeze(-1) * self.centers
        normalized = F.normalize(residuals, dim=-1).flatten(1)
        return F.normalize(normalized, dim=-1)


class TemporalVLADAdapter(nn.Module):
    """Keep the trained pooling head and add a zero-initialized VLAD correction.

    Tokens must be time ordered, with equal counts before/after the candidate.
    This compact residual adaptation is not the authors' complete NetVLAD++.
    """

    def __init__(self, base: nn.Module, input_dim: int, projected_dim: int = 32, clusters: int = 4):
        super().__init__()
        if min(input_dim, projected_dim, clusters) <= 0:
            raise ValueError("Dimensions and cluster count must be positive")
        self.base = base
        self.projection = nn.Linear(input_dim, projected_dim)
        self.before = MaskedNetVLAD(projected_dim, clusters)
        self.after = MaskedNetVLAD(projected_dim, clusters)
        self.correction = nn.Linear(2 * clusters * projected_dim, 1, bias=False)
        nn.init.zeros_(self.correction.weight)

    def aggregate(self, features, padded):
        if features.ndim != 3 or features.shape[1] < 2 or features.shape[1] % 2:
            raise ValueError("Expected an even, nonempty sequence of before/after tokens")
        if padded.shape != features.shape[:2] or padded.dtype != torch.bool:
            raise ValueError("Expected a boolean padding mask matching the tokens")
        midpoint = features.shape[1] // 2
        clean = features.masked_fill(padded.unsqueeze(-1), 0)
        projected = F.normalize(self.projection(clean), dim=-1)
        return torch.cat((self.before(projected[:, :midpoint], padded[:, :midpoint]),
                          self.after(projected[:, midpoint:], padded[:, midpoint:])), dim=-1)

    def forward(self, features, padded):
        return self.base(features, padded) + self.correction(self.aggregate(features, padded))
