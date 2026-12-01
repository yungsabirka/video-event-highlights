"""Small late-fusion gates on frozen probabilities, with exact video fallback."""

import math

import torch
from torch import nn


def pack_inputs(video, audio, usable):
    video, audio = video.double(), audio.double()
    usable = usable.reshape(-1, 1)
    if video.ndim != 2 or video.shape[1] != 1 or audio.shape != video.shape or usable.shape != video.shape:
        raise ValueError("Expected aligned single-output expert probabilities")
    if usable.dtype != torch.bool:
        raise ValueError("Audio availability must be boolean")
    if not torch.isfinite(video).all() or not ((video >= 0) & (video <= 1)).all():
        raise ValueError("Invalid video probabilities")
    valid_audio = audio[usable]
    if not torch.isfinite(valid_audio).all() or not ((valid_audio >= 0) & (valid_audio <= 1)).all():
        raise ValueError("Invalid available audio probabilities")
    clean_audio = torch.where(usable, audio, video)
    return torch.cat((video, clean_audio, usable.double()), dim=1).unsqueeze(1)


class ScoreFusion(nn.Module):
    """Learn a constant or confidence-dependent weight bounded by the old grid's 0.75."""

    def __init__(self, mode, hidden_dim=8):
        super().__init__()
        self.mode = mode
        if mode == "learned-constant":
            self.raw_weight = nn.Parameter(torch.tensor(math.log(2), dtype=torch.float64))
        elif mode == "conditional-gate":
            self.hidden = nn.Linear(4, hidden_dim, dtype=torch.float64)
            self.output = nn.Linear(hidden_dim, 1, dtype=torch.float64)
            nn.init.zeros_(self.output.weight)
            nn.init.constant_(self.output.bias, math.log(2))
        else:
            raise ValueError(f"Unknown fusion mode: {mode}")

    def mix(self, features):
        if features.ndim != 3 or features.shape[1:] != (1, 3):
            raise ValueError("Expected probability/availability features [B,1,3]")
        values = features[:, 0]
        video, audio, available = values[:, :1], values[:, 1:2], values[:, 2:3].bool()
        audio = torch.where(available, audio, video)
        if self.mode == "learned-constant":
            raw = self.raw_weight.expand_as(video)
        else:
            confidence = torch.cat((video, audio, (video - audio).abs(), video * audio), dim=1)
            raw = self.output(torch.nn.functional.gelu(self.hidden(confidence)))
        weight = torch.where(available, .75 * raw.sigmoid(), 0.)
        mixture = torch.where(available, (1 - weight) * video + weight * audio, video)
        return mixture, weight

    def forward(self, features, _padded=None):
        mixture, _ = self.mix(features)
        # Training uses finite logits; saved inference uses mix() directly, including exact fallback.
        return torch.logit(mixture.clamp(1e-9, 1 - 1e-9))
