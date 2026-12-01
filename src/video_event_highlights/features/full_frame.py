"""Square full-frame inputs, preserving aspect ratio and recipe operation order."""

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from .video_models import pack_pathway


def fitted_shape(height, width, size):
    if min(height, width, size) <= 0:
        raise ValueError("Expected positive frame/canvas dimensions")
    scale = size / max(height, width)
    return max(1, min(size, round(height * scale))), max(1, min(size, round(width * scale)))


def _check(rgb):
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[-1] != 3 or not rgb.size:
        raise ValueError("Expected nonempty RGB uint8 THWC frames")


def _pad(x, size):
    height, width = x.shape[-2:]
    top, left = (size - height) // 2, (size - width) // 2
    # Zero after normalization represents the recipe mean, not black pixels.
    return F.pad(x, (left, size - width - left, top, size - height - top)).contiguous()


def resnet_full_frame(rgb, config):
    _check(rgb)
    if (config["layout"] != "TCHW" or config["colour"] != "RGB"
            or config["interpolation"] != "bilinear"):
        raise ValueError("Unsupported ResNet input recipe")
    size = config["crop_size"]
    shape = fitted_shape(*rgb.shape[1:3], size)
    # Match the crop control: uint8 resize, then float conversion and normalization.
    x = torch.from_numpy(rgb).permute(0, 3, 1, 2)
    x = TF.resize(x, list(shape), InterpolationMode.BILINEAR, antialias=config["antialias"])
    x = TF.convert_image_dtype(x, torch.float32)
    return _pad(TF.normalize(x, config["mean"], config["std"]), size)


def video_full_frame(rgb, config, family):
    _check(rgb)
    recipe = config[family]
    if len(rgb) != recipe["frames"]:
        raise ValueError("Native recipe frame count mismatch")
    x = torch.from_numpy(rgb).permute(3, 0, 1, 2).float() / 255
    mean = x.new_tensor(config["mean"])[:, None, None, None]
    std = x.new_tensor(config["std"])[:, None, None, None]
    # Match ShortSideScale's float normalization -> bilinear (no antialias) order.
    x = F.interpolate((x - mean) / std, fitted_shape(*rgb.shape[1:3], recipe["crop"]),
                      mode="bilinear", align_corners=False)
    x = _pad(x, recipe["crop"])
    return pack_pathway(x, recipe["alpha"]) if family == "slowfast_r50" else x
