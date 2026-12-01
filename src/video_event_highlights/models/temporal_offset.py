"""An independently trained bounded temporal correction on frozen descriptors."""

import torch
from torch import nn
from torch.nn import functional as F


class TemporalOffset(nn.Module):
    def __init__(self, input_dim, tokens, projected_dim=32, hidden_dim=64, radius_ms=2500):
        super().__init__()
        if min(input_dim, tokens, projected_dim, hidden_dim, radius_ms) <= 0:
            raise ValueError("Dimensions, token count and radius must be positive")
        self.tokens, self.radius_ms = tokens, radius_ms
        self.project = nn.Linear(input_dim, projected_dim)
        self.hidden = nn.Linear(tokens * (projected_dim + 1), hidden_dim)
        self.output = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features, padded):
        if features.ndim != 3 or features.shape[1] != self.tokens:
            raise ValueError("Unexpected ordered feature sequence")
        if padded.shape != features.shape[:2] or padded.dtype != torch.bool:
            raise ValueError("Expected a boolean token padding mask")
        clean = features.masked_fill(padded.unsqueeze(-1), 0)
        projected = F.gelu(self.project(F.normalize(clean, dim=-1)))
        projected = projected.masked_fill(padded.unsqueeze(-1), 0)
        # Flattening preserves token position; explicit validity distinguishes missing from zero features.
        ordered = torch.cat((projected.flatten(1), (~padded).to(features.dtype)), dim=-1)
        return self.radius_ms * torch.tanh(self.output(F.gelu(self.hidden(ordered))))
