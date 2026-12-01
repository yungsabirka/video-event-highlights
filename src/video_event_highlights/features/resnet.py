"""Frozen ImageNet ResNet-18 retaining one embedding per input frame."""

from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet18

from ..data.protocol import sha256


class FrozenResNet18(nn.Module):
    def __init__(self, weights_path: Path, expected_sha256: str):
        super().__init__()
        if sha256(weights_path) != expected_sha256:
            raise ValueError("Pretrained weight checksum mismatch")
        self.backbone = resnet18(weights=None)
        self.backbone.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        self.backbone.fc = nn.Identity()
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        # BatchNorm must never update its statistics, even if a caller enables train mode.
        return super().train(False)

    @torch.inference_mode()
    def forward(self, frames: torch.Tensor, frame_batch_size: int = 8) -> torch.Tensor:
        if frames.ndim != 4 or frames.shape[1] != 3 or frame_batch_size <= 0 or len(frames) == 0:
            raise ValueError("Expected nonempty TCHW RGB input and a positive frame batch")
        device = next(self.backbone.parameters()).device
        chunks = [self.backbone(batch.to(device)).cpu() for batch in frames.split(frame_batch_size)]
        return torch.cat(chunks).contiguous()
