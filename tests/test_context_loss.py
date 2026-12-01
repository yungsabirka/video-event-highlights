"""Context weights, paired training, calibration selection and checkpoint safety."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_sai_goal_context_loss as experiment
from video_event_highlights.training.contextual import context_weights, weighted_bce


class Guard:
    def check(self, **kwargs):
        pass


class ToyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(3, 5), nn.ReLU(), nn.Dropout(.2), nn.Linear(5, 1))

    def forward(self, features, padded):
        return self.hidden(features[:, 0])


class ContextLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        experiment.runner.torch = torch
        cls.scratch = ROOT / ".cache/test-context-loss"
        cls.scratch.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(42)

    def data(self):
        return torch.randn(6, 2, 3), torch.zeros(6, 2, dtype=torch.bool), torch.tensor([[1.], [0.], [0.]] * 2)

    def budget(self):
        return {"seed": 42, "head_batch_size": 2, "max_epochs": 4, "patience": 15, "learning_rate": .001}

    def test_weights_preserve_positives_and_only_attenuate_neighbor_negatives(self):
        distances = torch.tensor([[0.], [2500.], [2501.], [3000.], [5250.], [8000.], [9000.], [float("inf")]])
        labels = torch.tensor([[1.], [1.], [0.], [0.], [0.], [0.], [0.], [0.]])
        before = labels.clone()
        weights = context_weights(distances, labels)
        expected = torch.tensor([[1.], [1.], [1/5500], [500/5500], [.5], [1.], [1.], [1.]])
        torch.testing.assert_close(weights, expected)
        self.assertTrue(torch.equal(labels, before))
        self.assertTrue(torch.isfinite(weights).all())

    def test_distance_alignment_uses_only_the_same_video_and_nearest_event(self):
        rows = [{"video_path": video, "start_ms": 0, "end_ms": 8000} for video in ("a", "b", "c")]
        distances = experiment.distances_for_rows(rows, {"a": [1000, 5000], "b": [15000]})
        torch.testing.assert_close(distances, torch.tensor([[1000.], [11000.], [float("inf")]]))

    def test_invalid_radii_labels_and_weights_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "radii"):
            context_weights(torch.zeros(1, 1), torch.ones(1, 1), 2500, 2000)
        with self.assertRaisesRegex(ValueError, "disagree"):
            context_weights(torch.tensor([[2000.]]), torch.zeros(1, 1))
        with self.assertRaisesRegex(ValueError, "distances"):
            context_weights(torch.tensor([[float("nan")]]), torch.zeros(1, 1))
        with self.assertRaisesRegex(ValueError, "weights"):
            weighted_bce(torch.zeros(1, 1), torch.zeros(1, 1), torch.tensor([[-1.]]))

    def test_unit_weights_reproduce_bce_value_and_gradients(self):
        logits = torch.randn(8, 1, dtype=torch.float64, requires_grad=True)
        labels = torch.randint(0, 2, logits.shape).double()
        reference = F.binary_cross_entropy_with_logits(logits, labels)
        actual = weighted_bce(logits, labels, torch.ones_like(labels))
        torch.testing.assert_close(actual, reference)
        torch.testing.assert_close(torch.autograd.grad(actual, logits, retain_graph=True)[0],
                                   torch.autograd.grad(reference, logits)[0])

    def test_weighted_bce_has_the_documented_relative_gradient_and_safe_empty_case(self):
        logits = torch.zeros(3, 1, requires_grad=True)
        labels, weights = torch.zeros(3, 1), torch.tensor([[.1], [.5], [1.]])
        loss = weighted_bce(logits, labels, weights)
        torch.testing.assert_close(torch.autograd.grad(loss, logits)[0], .5 * weights / weights.sum())
        extreme = torch.tensor([[-1000.], [1000.]], requires_grad=True)
        empty = weighted_bce(extreme, torch.tensor([[1.], [0.]]), torch.zeros(2, 1))
        self.assertEqual(empty.item(), 0)
        self.assertEqual(torch.autograd.grad(empty, extreme)[0].abs().sum().item(), 0)

    def test_fresh_pair_states_and_outputs_are_identical_for_all_models(self):
        for name in experiment.MODELS:
            with self.subTest(model=name):
                experiment.seed_everything(42)
                left = experiment.make_head(name).eval()
                experiment.seed_everything(42)
                right = experiment.make_head(name).eval()
                self.assertEqual(experiment.state_digest(left), experiment.state_digest(right))
                dim = 2304 if name == "slowfast" else 2048 if name == "x3d" else 512
                x = torch.randn(2, 32 if name.startswith("resnet") else 6, dim)
                mask = torch.zeros(x.shape[:2], dtype=torch.bool)
                torch.testing.assert_close(left(x, mask), right(x, mask), atol=0, rtol=0)

    def test_resume_restores_dropout_rng_and_uses_common_unweighted_calibration(self):
        class PauseAfterEpochOne(Guard):
            boundaries = 0

            def check(self, boundary=False):
                if boundary:
                    self.boundaries += 1
                    if self.boundaries == 2:
                        raise experiment.runner.StopRun("Saved epoch one")

        data, weights = self.data(), torch.tensor([[1.], [.1], [1.]] * 2)
        original_labels = data[2].clone()
        initial = ToyHead().state_dict()
        results = []
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            for name in ("full", "resumed"):
                folder = Path(temporary) / name
                folder.mkdir()
                model = ToyHead()
                model.load_state_dict(initial)
                optimizer = torch.optim.Adam(model.parameters(), lr=.001)
                experiment.seed_everything(42)
                if name == "resumed":
                    with self.assertRaises(experiment.runner.StopRun):
                        experiment.fit(model, optimizer, data, data, weights, PauseAfterEpochOne(),
                                       folder, "fixture", self.budget())
                    self.assertEqual(experiment.runner.load_tensor(folder / "last.pt")["epoch"], 1)
                    model, optimizer = ToyHead(), None
                    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
                experiment.fit(model, optimizer, data, data, weights, Guard(), folder, "fixture", self.budget())
                state = experiment.runner.load_tensor(folder / "last.pt")
                self.assertEqual(experiment.predict(model, data, 2, Guard())[0], state["best_loss"])
                results.append(state)
            self.assertEqual(results[0]["history"], results[1]["history"])
            for key, value in results[0]["model"].items():
                torch.testing.assert_close(value, results[1]["model"][key], atol=0, rtol=0)
        self.assertTrue(torch.equal(data[2], original_labels))

    def test_initial_epoch_remains_eligible(self):
        data = self.data()
        model = ToyHead()
        optimizer = torch.optim.Adam(model.parameters(), lr=0)
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            epoch = experiment.fit(model, optimizer, data, data, torch.ones_like(data[2]), Guard(), Path(temporary),
                                   "fixture", {**self.budget(), "patience": 2})
            self.assertEqual(epoch, 0)

    def test_stage_routes_both_losses_and_saves_and_skips_artifacts(self):
        data, weights = self.data(), torch.tensor([[1.], [.1], [1.]] * 2)
        experiment.seed_everything(42)
        initial = experiment.state_digest(ToyHead())
        plan = {"budget": {**self.budget(), "max_epochs": 2}, "initial_state_sha256": {"resnet-pooling": initial},
                "parameters": {"resnet-pooling": 26}}
        sound = {"scores": torch.full((6, 1), .5), "usable": torch.ones(6, dtype=torch.bool)}
        routed = []
        real_fit = experiment.fit

        def record_fit(model, optimizer, train, calibration, actual_weights, *args):
            routed.append(actual_weights.clone())
            return real_fit(model, optimizer, train, calibration, actual_weights, *args)

        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            with (
                patch.object(experiment, "WORK", Path(temporary)),
                patch.object(experiment, "make_head", side_effect=lambda *_: ToyHead()),
                patch.object(experiment, "fit", side_effect=record_fit),
                patch.object(experiment.previous.cache_source, "load_data", return_value=data),
                patch.object(experiment.audio, "compare", return_value={"fixture": True}),
                patch.object(torch.nn.Module, "cuda", lambda x: x),
                patch.object(torch.cuda, "empty_cache"), patch.object(torch.cuda, "reset_peak_memory_stats"),
                patch.object(torch.cuda, "max_memory_allocated", return_value=0),
            ):
                for arm in experiment.ARMS:
                    for _ in range(2):
                        experiment.stage((None,), sound, weights, plan, "resnet-pooling", arm, Guard(), "fixture")
                experiment.summary(plan, "fixture")
            torch.testing.assert_close(routed[0], torch.ones_like(weights))
            torch.testing.assert_close(routed[1], weights)
            summary = experiment.runner.read_json(Path(temporary) / "summary.json")
            self.assertEqual(len(summary["completed"]), 2)
            self.assertFalse(summary["all_stages_complete"])
            for arm in experiment.ARMS:
                folder = Path(temporary) / "resnet-pooling" / arm
                report = experiment.runner.read_json(folder / "comparison.json")
                self.assertEqual(report["scores_sha256"], experiment.runner.digest(folder / "assessment-scores.pt"))

    def test_cli_acquires_and_releases_all_six_locks_before_work(self):
        class StopBeforeWork(Guard):
            closed = False

            def check(self, **kwargs):
                raise experiment.runner.StopRun("Entry check complete")

            def close(self):
                self.closed = True

        guard = StopBeforeWork()
        plan = {"environment": {"gpu": "fixture", "torch": str(torch.__version__), "packages": {}}, "budget": {}}
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            folders = [root / name for name in ("runs/sai-goal-test", "matched", "h01", "h02", "h03", "h04")]
            for folder in folders:
                folder.mkdir(parents=True)
            with (
                patch.object(experiment, "ROOT", root), patch.object(experiment, "WORK", folders[5]),
                patch.object(experiment.previous.matched, "WORK", folders[1]),
                patch.object(experiment.context32, "WORK", folders[2]),
                patch.object(experiment.previous.cache_source, "WORK", folders[3]),
                patch.object(experiment.previous, "WORK", folders[4]),
                patch.object(experiment, "prepare", return_value=(None, None, None, plan)),
                patch.object(experiment.runner, "Budget", return_value=guard),
                patch.object(experiment, "stage", side_effect=AssertionError("Training must not start")),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "get_device_name", return_value="fixture"),
                patch.object(sys, "argv", ["run_sai_goal_context_loss.py", "--session-minutes", "30"]),
            ):
                experiment.main()
            self.assertTrue(guard.closed)
            for folder in folders:
                self.assertTrue((folder / "session.lock").is_file())
                with experiment.runner.locked_session(folder, False):
                    pass


if __name__ == "__main__":
    unittest.main()
