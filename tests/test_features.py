"""Frozen model behaviour and cache corruption/compatibility guards, offline."""

import tempfile
import unittest
from pathlib import Path

import torch
from torchvision.models import resnet18

from video_event_highlights.features.resnet import FrozenResNet18
from video_event_highlights.features.cache import FeatureCache, fingerprint
from video_event_highlights.data.protocol import sha256, write_json


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent = Path(__file__).resolve().parents[1] / ".cache/test-features"
        parent.mkdir(parents=True, exist_ok=True)
        cls.temp = tempfile.TemporaryDirectory(dir=parent)
        cls.folder = Path(cls.temp.name)
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)
        cls.temp.cleanup()

    def test_frozen_eval_no_graph_and_frame_order(self):
        weights = self.folder / "random-test-only.pth"
        torch.save(resnet18(weights=None).state_dict(), weights)
        model = FrozenResNet18(weights, sha256(weights))
        model.train()
        self.assertFalse(any(m.training for m in model.modules()))
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        before = {k: v.clone() for k, v in model.named_buffers()}
        frames = torch.rand(3, 3, 64, 64, requires_grad=True)
        a = model(frames, 2)
        b = model(frames.flip(0), 2).flip(0)
        self.assertEqual(tuple(a.shape), (3, 512))
        self.assertFalse(a.requires_grad)
        self.assertIsNone(a.grad_fn)
        self.assertTrue(torch.allclose(a, b, atol=1e-5, rtol=1e-5))
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in model.named_buffers()))
        with self.assertRaisesRegex(ValueError, "checksum"):
            FrozenResNet18(weights, "incorrect")

    def fixture(self):
        identity = {"shape": [2, 512], "max_timestamp_error_ms": 120, "weights_sha256": "test"}
        key = fingerprint(identity)
        window = {"start_ms": 0, "end_ms": 1000, "target": [1, 0, 0, 0]}
        item = {"key": key, "window": window, "features": torch.ones(2, 512),
                "target": torch.tensor(window["target"], dtype=torch.float32),
                "requested_ms": torch.tensor([250, 750], dtype=torch.float64),
                "actual_ms": torch.tensor([240, 760], dtype=torch.float64), "padded": torch.zeros(2, dtype=torch.bool)}
        torch.save(item, self.folder / "one.pt")
        entry = {"split": "train", "file": "one.pt", "window": window, "sha256": sha256(self.folder / "one.pt")}
        index = {"identity": identity, "key": key, "entries": [entry]}
        write_json(self.folder / "index.json", index)
        return identity, item, index

    def test_reject_incompatible_cache_and_corrupt_shard(self):
        identity, _, _ = self.fixture()
        self.assertEqual(tuple(FeatureCache(self.folder, identity, "train")[0]["features"].shape), (2, 512))
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            FeatureCache(self.folder, {**identity, "weights_sha256": "changed"}, "train")
        with (self.folder / "one.pt").open("ab") as file:
            file.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum"):
            FeatureCache(self.folder, identity, "train")[0]

    def test_reject_bad_timestamps_even_with_updated_file_hash(self):
        identity, item, index = self.fixture()
        item["actual_ms"][0] = 999
        torch.save(item, self.folder / "one.pt")
        index["entries"][0]["sha256"] = sha256(self.folder / "one.pt")
        write_json(self.folder / "index.json", index)
        with self.assertRaisesRegex(ValueError, "timestamps"):
            FeatureCache(self.folder, identity, "train")[0]
