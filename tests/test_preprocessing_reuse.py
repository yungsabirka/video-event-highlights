"""Reference parity, cache bounds and ordering for spatial reuse."""

import tomllib
import unittest
from pathlib import Path

import numpy as np
import torch

from video_event_highlights.features.preprocessing_reuse import SpatialFrameReuse
from video_event_highlights.features.video_models import prepare_video_input
from video_event_highlights.video.decoder import DecodedClip


class SpatialReuseTests(unittest.TestCase):
    def test_reference_parity_and_eviction(self):
        root=Path(__file__).resolve().parents[1]
        config=tomllib.loads((root/'configs/video-extractors.toml').read_text())
        previous=torch.get_num_threads();torch.set_num_threads(2)
        try:
            frames=np.random.default_rng(42).integers(0,256,(48,90,160,3),dtype=np.uint8)
            for family in ('x3d_s','slowfast_r50'):
                count=config[family]['frames'];size=3*config[family]['crop']**2*4
                for budget in (size,size*40):
                    cache=SpatialFrameReuse(config,family,max_bytes=budget)
                    for offset in (0,4,8,16,40):
                        indices=[min(offset+i,47) for i in range(count)]
                        clip=DecodedClip(frames[indices], [40.*i for i in indices], [40.*i for i in indices], [False]*count,0)
                        expected=prepare_video_input(clip.frames,config,family)
                        actual=cache(clip)
                        expected=expected if isinstance(expected,list) else [expected]
                        actual=actual if isinstance(actual,list) else [actual]
                        for a,b in zip(actual,expected):
                            self.assertTrue(torch.equal(a,b),f'{family} preprocessing changed')
                        self.assertLessEqual(cache.cached_bytes,budget)
                    self.assertGreater(cache.reused_frames,0)
        finally:torch.set_num_threads(previous)

    def test_invalid_order_or_budget(self):
        config={'mean':[.45]*3,'std':[.225]*3,'x3d_s':{'frames':2,'crop':16}}
        with self.assertRaises(ValueError):SpatialFrameReuse(config,'x3d_s',1)
        cache=SpatialFrameReuse(config,'x3d_s')
        x=np.zeros((2,10,20,3),dtype=np.uint8)
        cache(DecodedClip(x,[10.,20.],[10.,20.],[False]*2,0))
        with self.assertRaises(ValueError):cache(DecodedClip(x,[0.,5.],[0.,5.],[False]*2,0))
