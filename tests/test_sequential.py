"""Equivalence against independent seeks, including off-grid tails and padding."""

import tempfile
import math
import tomllib
import unittest
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch

from video_event_highlights.video.decoder import decode_clip, DecodeError
from video_event_highlights.video.sequential import SequentialWindows
from video_event_highlights.inference.reuse import ResNetFrameReuse
from video_event_highlights.data.clips import transform_frames


class SequentialTests(unittest.TestCase):
    def test_pixels_pts_padding_and_feature_reuse(self):
        root = Path(__file__).resolve().parents[1]
        parent = root/'.cache/test-sequential'; parent.mkdir(parents=True, exist_ok=True)
        inputs = tomllib.loads((root/'configs/resnet18-input.toml').read_text())
        old_threads = torch.get_num_threads(); torch.set_num_threads(2)
        try:
            with tempfile.TemporaryDirectory(dir=parent) as directory:
                source = Path(directory)/'offset.mkv'
                with av.open(str(source), 'w') as container:
                    stream = container.add_stream('ffv1', rate=10)
                    stream.width, stream.height, stream.pix_fmt = 64, 48, 'bgr0'
                    for i in range(125):
                        image = np.random.default_rng(i).integers(0,256,(48,64,3),dtype=np.uint8)
                        frame = av.VideoFrame.from_ndarray(image, format='rgb24')
                        frame.pts, frame.time_base = i+50, Fraction(1,10)
                        for packet in stream.encode(frame): container.mux(packet)
                    for packet in stream.encode(): container.mux(packet)
                # Nonzero start, regular overlap, off-grid tail, repeated padded tail.
                cases = [[(1000,9000),(2000,10000),(3333,11333),(4500,12500)], [(5000,21000)]]
                for intervals, count in [(intervals,count) for count in (13,16,32) for intervals in cases]:
                    duration = 12500
                    reuse = ResNetFrameReuse(lambda x, batch: x.mean(dim=(2,3)), inputs, 8)
                    with SequentialWindows(source, intervals, duration, count=count) as sequential:
                        for (a,b), actual in zip(intervals, sequential):
                            expected = decode_clip(source,a,b,duration,count=count)
                            self.assertEqual(actual.actual_ms, expected.actual_ms)
                            self.assertEqual(actual.requested_ms, expected.requested_ms)
                            self.assertEqual(actual.padded, expected.padded)
                            np.testing.assert_array_equal(actual.frames,expected.frames)
                            torch.testing.assert_close(reuse(actual), transform_frames(expected.frames,inputs).mean(dim=(2,3)))
                        # Different off-grid timestamp sets coexist within a window.
                        # Bound by temporal overlap density, not a fixed two windows.
                        stride = min((b[0]-a[0] for a,b in zip(intervals,intervals[1:])),default=None)
                        overlap = 1+math.ceil(max(b-a for a,b in intervals)/stride) if stride else 1
                        self.assertLessEqual(sequential.peak_retained_frames,overlap*count)
                        self.assertLessEqual(len(reuse.cache),count)
                    self.assertGreater(reuse.reused_frames,0)
                with SequentialWindows(source,[(0,16000)],20000) as sequential:
                    with self.assertRaises(DecodeError): list(sequential)
        finally:
            torch.set_num_threads(old_threads)

    def test_rejects_unordered_windows(self):
        with self.assertRaises(ValueError):
            SequentialWindows('unused',[(1000,9000),(0,8000)],10000)
