"""Frozen Kinetics video extractors with explicit native-duration multi-clip inputs."""

from pathlib import Path

import torch
from torch import nn
from pytorchvideo.models.hub import x3d_s, slowfast_r50
from pytorchvideo.transforms import ShortSideScale
from torchvision.transforms.functional import center_crop

from ..data.protocol import sha256


def subclip_bounds(start, end, recipe, count=4):
    duration = round(1000*recipe["frames"]*recipe["sampling_rate"]/recipe["reference_fps"])
    if count < 1 or end <= start:
        raise ValueError("Invalid subclip bounds/count")
    available = max(0, end-start-duration)
    starts = torch.linspace(start, start+available, count).round().long().tolist()
    return [(a,a+duration) for a in starts]


def pack_pathway(frames, alpha=4):
    if frames.ndim != 4 or alpha <= 0 or frames.shape[1] < alpha:
        raise ValueError("Expected CTHW input for SlowFast")
    indices = torch.linspace(0,frames.shape[1]-1,frames.shape[1]//alpha).long()
    return [frames.index_select(1,indices), frames]


def prepare_video_input(rgb, config, family):
    recipe = config[family]
    if len(rgb) != recipe["frames"]:
        raise ValueError("Native recipe frame count mismatch")
    x=torch.from_numpy(rgb).permute(3,0,1,2).float()/255
    mean=torch.tensor(config["mean"])[:,None,None,None]
    std=torch.tensor(config["std"])[:,None,None,None]
    x=ShortSideScale(recipe["crop"])((x-mean)/std)
    x=center_crop(x,[recipe["crop"],recipe["crop"]])
    return pack_pathway(x,recipe["alpha"]) if family=="slowfast_r50" else x


class FrozenVideoExtractor(nn.Module):
    def __init__(self, family: str, weights_path: Path, digest: str):
        super().__init__()
        if family not in ("x3d_s","slowfast_r50") or sha256(weights_path)!=digest:
            raise ValueError("Unsupported family or weight checksum mismatch")
        self.family=family
        self.backbone=(x3d_s if family=="x3d_s" else slowfast_r50)(pretrained=False)
        state=torch.load(weights_path,map_location="cpu",weights_only=True)
        self.backbone.load_state_dict(state["model_state"],strict=True)
        self.feature_dim=self.backbone.blocks[-1].proj.in_features
        self.backbone.blocks[-1].proj=nn.Identity()
        self.requires_grad_(False)
        self.eval()

    def train(self,mode=True):
        return super().train(False)

    @torch.inference_mode()
    def forward(self,inputs):
        device=next(self.parameters()).device
        batch=[x.unsqueeze(0).to(device) for x in inputs] if isinstance(inputs,list) else inputs.unsqueeze(0).to(device)
        result=self.backbone(batch)
        if result.shape!=(1,self.feature_dim) or not torch.isfinite(result).all():
            raise ValueError("Invalid video embedding")
        return result.cpu()
