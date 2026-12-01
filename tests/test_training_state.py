"""Configuration guards and deterministic checkpoint continuation, without videos."""

import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from video_event_highlights.training.config import load_run_config, local_path
from video_event_highlights.training.smoke import make_model, make_optimizer, optimise
from video_event_highlights.training.state import load_checkpoint, save_checkpoint, seed_everything


class TrainingStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        parent = cls.root / ".cache/test-training"
        parent.mkdir(parents=True, exist_ok=True)
        cls.temp = tempfile.TemporaryDirectory(dir=parent)
        cls.folder = Path(cls.temp.name)
        cls.model_config = {"dropout": 0.2, "input_features": 3, "num_outputs": 4}
        cls.optimizer_config = {"learning_rate": 0.01, "momentum": 0.9}

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_seed_repeats_python_numpy_torch(self):
        seed_everything(42)
        a = random.random(), np.random.rand(), torch.rand(4)
        seed_everything(42)
        b = random.random(), np.random.rand(), torch.rand(4)
        self.assertEqual(a[:2], b[:2])
        self.assertTrue(torch.equal(a[2], b[2]))

    def test_checkpoint_restores_dropout_optimizer_and_all_rng(self):
        seed_everything(42)
        model = make_model(self.model_config)
        optimizer = make_optimizer(model, self.optimizer_config)
        x, y = torch.randn(2, 3), torch.ones(2, 4)
        optimise(model, optimizer, x, y)
        path = self.folder / "resume.pt"
        save_checkpoint(path, model, optimizer, 1, "config-hash")
        random_values = random.random(), np.random.rand()
        expected_loss = optimise(model, optimizer, x, y)
        expected = {k: v.clone() for k, v in model.state_dict().items()}
        restored = make_model(self.model_config)
        restored_optimizer = make_optimizer(restored, self.optimizer_config)
        self.assertEqual(load_checkpoint(path, restored, restored_optimizer, "config-hash"), 1)
        self.assertEqual(random_values, (random.random(), np.random.rand()))
        self.assertEqual(expected_loss, optimise(restored, restored_optimizer, x, y))
        for key, value in expected.items():
            self.assertTrue(torch.equal(value, restored.state_dict()[key]))
        with self.assertRaisesRegex(ValueError, "configuration mismatch"):
            load_checkpoint(path, restored, restored_optimizer, "other-hash")

    def test_run_configuration_rejects_paths_outside_project(self):
        with self.assertRaisesRegex(ValueError, "inside the project"):
            local_path(self.root, "../outside")

    def test_run_configuration_resolves_all_inputs(self):
        config, resolved = load_run_config(self.root, self.root / "configs/runs/tracking-smoke.toml")
        self.assertEqual(config["seed"], 42)
        self.assertEqual(len(resolved["input_sha256"]), 8)
        self.assertFalse(config["metrics"]["quality_claims"])


if __name__ == "__main__":
    unittest.main()
