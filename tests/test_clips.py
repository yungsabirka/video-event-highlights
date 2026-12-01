"""Real synthetic-video tests for PTS selection, padding, corrupt inputs and tensors."""

import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
import torch
from torchvision.models import ResNet18_Weights

from video_event_highlights.data.clips import SoccerNetClips, VideoRecord, transform_frames
from video_event_highlights.video.decoder import DecodeError, decode_clip, frame_centres


class ClipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tomllib
        cls.root = Path(__file__).resolve().parents[1]
        parent = cls.root / ".cache/test-clips"
        parent.mkdir(parents=True, exist_ok=True)
        cls.temp = tempfile.TemporaryDirectory(dir=parent)
        cls.folder = Path(cls.temp.name)
        cls.video = cls.folder / "colours.mkv"
        cls.config = tomllib.loads((cls.root / "configs/resnet18-input.toml").read_text(encoding="utf-8"))
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        with av.open(str(cls.video), "w") as output:
            stream = output.add_stream("ffv1", rate=10)
            stream.width, stream.height, stream.pix_fmt = 64, 48, "bgr0"
            for i in range(20):
                # Lossless frames encode the frame index in all RGB channels.
                frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), i * 10, dtype=np.uint8), format="rgb24")
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)
        cls.temp.cleanup()

    def test_pts_and_pixels_match_at_start_middle_and_end(self):
        for start, end in ((0, 500), (700, 1300), (1500, 2000)):
            clip = decode_clip(self.video, start, end, 2000, count=4)
            for requested, actual, image in zip(clip.requested_ms, clip.actual_ms, clip.frames):
                self.assertLessEqual(abs(requested - actual), 100.001)
                self.assertTrue(np.all(image == round(actual / 100) * 10))
            self.assertEqual(clip.frames.shape, (4, 48, 64, 3))

    def test_short_video_repeats_only_tail(self):
        clip = decode_clip(self.video, 0, 8000, 2000)
        self.assertEqual(sum(clip.padded), 12)
        self.assertTrue(np.all(clip.frames[-1] == 190))
        self.assertEqual(clip.actual_ms[-1], 1900)

    def test_nonzero_stream_origin_is_removed(self):
        path = self.folder / "offset.mkv"
        with av.open(str(path), "w") as output:
            stream = output.add_stream("ffv1", rate=10)
            stream.width, stream.height, stream.pix_fmt = 64, 48, "bgr0"
            for i in range(20):
                frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), i * 10, dtype=np.uint8), format="rgb24")
                frame.pts, frame.time_base = 50 + i, Fraction(1, 10)
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
        with av.open(str(path)) as source:
            self.assertGreater(source.streams.video[0].start_time, 0)
        clip = decode_clip(path, 500, 1500, 2000, count=4)
        for actual, image in zip(clip.actual_ms, clip.frames):
            self.assertTrue(np.all(image == round(actual / 100) * 10))
            self.assertLess(actual, 2000)

    def test_premature_eof_is_not_silently_padded(self):
        with self.assertRaises(DecodeError):
            decode_clip(self.video, 0, 8000, 10000)

    def test_corrupt_file_raises(self):
        corrupt = self.folder / "broken.mkv"
        corrupt.write_bytes(b"invalid video")
        with self.assertRaises(DecodeError):
            decode_clip(corrupt, 0, 1000, 1000)

    def test_boundaries_and_forbidden_test_split(self):
        self.assertEqual(frame_centres(0, 8000, 16), [250 + 500 * k for k in range(16)])
        for start, end, count in ((-1, 1, 1), (0, 0, 1), (0, 1, 0)):
            with self.assertRaises(ValueError):
                frame_centres(start, end, count)
        with self.assertRaises(ValueError):
            decode_clip(self.video, 2000, 3000, 2000)
        with self.assertRaisesRegex(ValueError, "never test"):
            SoccerNetClips(self.root, "test")

    def test_preprocessing_matches_official_weights_recipe(self):
        frames = np.random.default_rng(42).integers(0, 256, size=(2, 48, 64, 3), dtype=np.uint8)
        result = transform_frames(frames, self.config)
        reference = ResNet18_Weights.IMAGENET1K_V1.transforms()(torch.from_numpy(frames).permute(0, 3, 1, 2))
        self.assertTrue(torch.equal(result, reference))
        self.assertEqual(result.dtype, torch.float32)
        self.assertEqual(tuple(result.shape), (2, 3, 224, 224))

    def test_decode_error_logged_without_sample_replacement(self):
        dataset = SoccerNetClips.__new__(SoccerNetClips)
        dataset.split, dataset.config, dataset.dataset_root = "train", self.config, self.folder
        dataset.error_log = self.folder / "errors.jsonl"
        dataset.windows = [{"video_path": "colours.mkv", "start_ms": 0, "end_ms": 1000, "target": [0]*4}]
        dataset.videos = {"colours.mkv": VideoRecord("v", "m", "colours.mkv", "train", 10, 2000)}
        with patch("video_event_highlights.data.clips.decode_clip", side_effect=DecodeError("broken")):
            with self.assertRaises(DecodeError):
                dataset[0]
        record = json.loads(dataset.error_log.read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual(record["index"], 0)
        self.assertEqual(record["error"], "broken")


if __name__ == "__main__":
    unittest.main()
