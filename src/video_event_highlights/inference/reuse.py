"""Bounded per-frame feature reuse for deterministic frozen 2D extractors."""

import time

import numpy as np
import torch

from ..data.clips import transform_frames


class ResNetFrameReuse:
    def __init__(self, extractor, inputs, frame_batch_size):
        self.extractor, self.inputs, self.frame_batch_size = extractor, inputs, frame_batch_size
        self.cache = {}
        self.extracted_frames = 0
        self.reused_frames = 0
        self.seconds = {"transform": 0., "extract": 0.}

    def __call__(self, clip):
        keys = clip.actual_ms
        missing = list(dict.fromkeys(k for k in keys if k not in self.cache))
        self.reused_frames += len(keys)-len(missing)
        if missing:
            positions = {k: i for i, k in enumerate(keys)}
            started = time.perf_counter()
            frames = transform_frames(np.stack([clip.frames[positions[k]] for k in missing]), self.inputs)
            self.seconds["transform"] += time.perf_counter()-started
            started = time.perf_counter()
            features = self.extractor(frames, self.frame_batch_size)
            # FrozenResNet18 returns CPU tensors: CUDA work has completed here.
            self.seconds["extract"] += time.perf_counter()-started
            self.cache.update(zip(missing, features))
            self.extracted_frames += len(missing)
        result = torch.stack([self.cache[k] for k in keys])
        # One window of CPU embeddings; never retain full-video frames/features.
        self.cache = {k: self.cache[k] for k in set(keys)}
        return result
