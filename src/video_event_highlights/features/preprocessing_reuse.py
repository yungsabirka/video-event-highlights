"""Bounded FP32 spatial-frame reuse for one video's ordered native subclips."""

from collections import OrderedDict
from copy import deepcopy

import numpy as np
import torch
from pytorchvideo.transforms import ShortSideScale
from torchvision.transforms.functional import center_crop

from .video_models import pack_pathway


class SpatialFrameReuse:
    def __init__(self, config, family, max_bytes=64*1024**2):
        self.config, self.family = deepcopy(config), family
        self.recipe = self.config[family]
        self.max_bytes = max_bytes
        if max_bytes < 3*self.recipe['crop']**2*4:
            raise ValueError('Cache must hold at least one FP32 frame')
        self.cache = OrderedDict()
        self.cached_bytes = self.peak_cached_bytes = 0
        self.transformed_frames = self.reused_frames = 0
        self.previous_start = float('-inf')

    def __call__(self, clip):
        keys = clip.actual_ms
        if len(keys) != self.recipe['frames'] or len(clip.frames) != len(keys):
            raise ValueError('Native recipe frame count mismatch')
        if keys[0] < self.previous_start or any(a>b for a,b in zip(keys,keys[1:])):
            raise ValueError('Spatial reuse requires ordered subclips/PTS')
        self.previous_start = keys[0]
        for key in list(self.cache):
            if key < keys[0]:
                self.cached_bytes -= self.cache.pop(key).numel()*4
        current = {key:self.cache[key] for key in set(keys) if key in self.cache}
        missing = list(dict.fromkeys(key for key in keys if key not in current))
        self.reused_frames += len(keys)-len(missing)
        if missing:
            positions = {key:i for i,key in enumerate(keys)}
            rgb = np.stack([clip.frames[positions[key]] for key in missing])
            # Preserve the reference operation order; only the temporal batch differs.
            x = torch.from_numpy(rgb).permute(3,0,1,2).float()/255
            mean = torch.tensor(self.config['mean'])[:,None,None,None]
            std = torch.tensor(self.config['std'])[:,None,None,None]
            x = ShortSideScale(self.recipe['crop'])((x-mean)/std)
            x = center_crop(x,[self.recipe['crop']]*2)
            # Independent storage avoids retaining entire expired temporal batches.
            current.update((key,x[:,i].clone()) for i,key in enumerate(missing))
            self.transformed_frames += len(missing)
        result = torch.stack([current[key] for key in keys],dim=1)
        for key in dict.fromkeys(keys):
            value = current[key]
            if key not in self.cache:
                size = value.numel()*value.element_size()
                while self.cache and self.cached_bytes+size > self.max_bytes:
                    _,old = self.cache.popitem(last=False)
                    self.cached_bytes -= old.numel()*old.element_size()
                self.cache[key] = value
                self.cached_bytes += size
            self.cache.move_to_end(key)
        self.peak_cached_bytes = max(self.peak_cached_bytes,self.cached_bytes)
        return pack_pathway(result,self.recipe['alpha']) if self.family=='slowfast_r50' else result
