"""VLAD math, mask semantics, paired initialization and resumable CLI entry."""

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
import run_sai_goal_vlad as experiment
from video_event_highlights.models.temporal_vlad import MaskedNetVLAD, TemporalVLADAdapter


class MeanHead(nn.Module):
    def __init__(self, dimensions=4):
        super().__init__()
        self.output = nn.Linear(dimensions, 1)

    def forward(self, features, padded):
        valid = (~padded).unsqueeze(-1)
        return self.output(features.masked_fill(~valid, 0).sum(1) / valid.sum(1).clamp_min(1))


class Guard:
    def check(self, **kwargs):
        pass


class TemporalVLADTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        experiment.runner.torch = torch

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(42)

    def test_efficient_formula_matches_explicit_residuals_and_gradients(self):
        layer = MaskedNetVLAD(5, 3).double()
        x = F.normalize(torch.randn(2, 6, 5, dtype=torch.float64), dim=-1).requires_grad_()
        mask = torch.tensor([[False, True, False, False, True, False], [True] * 6])
        weights = layer.assignment(x).softmax(-1).masked_fill(mask.unsqueeze(-1), 0)
        residuals = (weights.unsqueeze(-1) * (x.unsqueeze(2) - layer.centers)).sum(1)
        expected = F.normalize(F.normalize(residuals, dim=-1).flatten(1), dim=-1)
        actual = layer(x, mask)
        torch.testing.assert_close(actual, expected)
        gradients = torch.autograd.grad(actual.square().sum() + actual[:, 0].sum(), (x, *layer.parameters()),
                                        retain_graph=True)
        reference = torch.autograd.grad(expected.square().sum() + expected[:, 0].sum(), (x, *layer.parameters()))
        for a, b in zip(gradients, reference, strict=True):
            torch.testing.assert_close(a, b)
            self.assertTrue(torch.isfinite(a).all())
        self.assertEqual(actual[1].abs().sum().item(), 0)

    def test_padding_batch_independence_and_order_within_halves(self):
        model = TemporalVLADAdapter(MeanHead(), 4, 3, 2)
        x = torch.randn(3, 8, 4)
        mask = torch.zeros(3, 8, dtype=torch.bool)
        mask[0, [0, 6]] = True
        mask[1, :4] = True
        mask[2] = True
        result = model.aggregate(x, mask)
        changed = x.clone()
        changed[mask] = float("nan")
        torch.testing.assert_close(model.aggregate(changed, mask), result)
        permutation = [3, 0, 2, 1, 7, 4, 6, 5]
        torch.testing.assert_close(model.aggregate(x[:, permutation], mask[:, permutation]), result)
        torch.testing.assert_close(model.aggregate(x[:1], mask[:1]), result[:1])
        self.assertEqual(result[1, :6].abs().sum().item(), 0)
        self.assertEqual(result[2].abs().sum().item(), 0)
        swapped = model.aggregate(x[:1].roll(4, 1), mask[:1].roll(4, 1))
        self.assertFalse(torch.allclose(swapped, result[:1]))

    def test_initial_logits_match_and_both_vocabularies_learn(self):
        base = MeanHead()
        model = TemporalVLADAdapter(base, 4, 3, 2)
        x, mask = torch.randn(5, 8, 4), torch.zeros(5, 8, dtype=torch.bool)
        torch.testing.assert_close(base(x, mask), model(x, mask), atol=0, rtol=0)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        target = torch.tensor([[0.], [1.], [0.], [1.], [1.]])
        for step in range(2):
            optimizer.zero_grad()
            F.binary_cross_entropy_with_logits(model(x, mask), target).backward()
            if step == 1:
                for parameter in (model.projection.weight, model.before.assignment.weight,
                                  model.after.assignment.weight, model.before.centers, model.after.centers):
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                    self.assertGreater(parameter.grad.abs().sum().item(), 0)
            optimizer.step()

    def test_resume_matches_uninterrupted_training(self):
        class PauseAfterEpochOne(Guard):
            boundaries = 0

            def check(self, boundary=False):
                if boundary:
                    self.boundaries += 1
                    if self.boundaries == 2:
                        raise experiment.runner.StopRun("Saved one epoch")

        scratch = ROOT / ".cache/test-temporal-vlad"
        scratch.mkdir(parents=True, exist_ok=True)
        budget = {"head_batch_size": 2, "max_epochs": 3, "patience": 15}
        data = torch.randn(6, 6, 4), torch.zeros(6, 6, dtype=torch.bool), torch.tensor([[0.], [1.]] * 3)
        with tempfile.TemporaryDirectory(dir=scratch) as temporary, patch.object(torch.Tensor, "cuda", lambda x: x):
            folders = [Path(temporary) / name for name in ("full", "resumed")]
            initial = TemporalVLADAdapter(MeanHead(), 4, 3, 2).state_dict()
            results = []
            for folder in folders:
                folder.mkdir()
                experiment.seed_everything(42)
                model = TemporalVLADAdapter(MeanHead(), 4, 3, 2)
                model.load_state_dict(initial)
                optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
                if folder == folders[1]:
                    with self.assertRaises(experiment.runner.StopRun):
                        experiment.context32.fit_warm(model, optimizer, data, data, PauseAfterEpochOne(),
                                                       folder, "fixture", budget)
                    self.assertEqual(experiment.runner.load_tensor(folder / "last.pt")["epoch"], 1)
                    # Construct a fresh model/optimizer to exercise restoration of both states.
                    model = TemporalVLADAdapter(MeanHead(), 4, 3, 2)
                    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
                experiment.context32.fit_warm(model, optimizer, data, data, Guard(), folder, "fixture", budget)
                results.append(experiment.runner.load_tensor(folder / "last.pt"))
            self.assertEqual(results[0]["history"], results[1]["history"])
            for key, value in results[0]["model"].items():
                torch.testing.assert_close(value, results[1]["model"][key], atol=0, rtol=0)

    def test_missing_source_cache_fails_before_extraction(self):
        scratch = ROOT / ".cache/test-temporal-vlad"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temporary:
            parts = [(None, None, [], None)] * 3
            with (
                patch.object(experiment.context32, "WORK", Path(temporary)),
                patch.object(experiment.context32, "parts_for", return_value=parts),
                patch.object(experiment.context32, "far_plan", return_value=([], [[(0, 10, None), None]])),
                patch.object(experiment.context32, "read_data", side_effect=AssertionError("No extractor may run")),
            ):
                with self.assertRaisesRegex(FileNotFoundError, "Restore"):
                    experiment.load_data(None, "x3d", 0, Guard(), {})

    def test_stage_saves_scores_report_and_skips_completed_work(self):
        scratch = ROOT / ".cache/test-temporal-vlad"
        scratch.mkdir(parents=True, exist_ok=True)
        data = torch.randn(6, 6, 4), torch.zeros(6, 6, dtype=torch.bool), torch.tensor([[0.], [1.]] * 3)
        sound = {"scores": torch.full((6, 1), 0.5), "usable": torch.ones(6, dtype=torch.bool)}
        plan = {"budget": {"seed": 42, "head_batch_size": 2, "learning_rate": 0.001,
                            "max_epochs": 2, "patience": 15},
                "sources": {"resnet-pooling": {}}, "parameters": {"resnet-pooling": {"vlad-adapter": 99}}}
        with tempfile.TemporaryDirectory(dir=scratch) as temporary:
            work = Path(temporary)
            with (
                patch.object(experiment, "WORK", work),
                patch.object(experiment, "make_head", side_effect=lambda *_: TemporalVLADAdapter(MeanHead(), 4, 3, 2)),
                patch.object(experiment, "load_data", return_value=data),
                patch.object(experiment.audio, "compare", return_value={"fixture": True}) as compare,
                patch.object(torch.Tensor, "cuda", lambda x: x),
                patch.object(torch.nn.Module, "cuda", lambda x: x),
                patch.object(torch.cuda, "empty_cache"),
                patch.object(torch.cuda, "reset_peak_memory_stats"),
                patch.object(torch.cuda, "max_memory_allocated", return_value=0),
            ):
                for _ in range(2):
                    experiment.stage((None,), sound, plan, "resnet-pooling", "vlad-adapter", Guard(), "fixture")
                self.assertEqual(compare.call_count, 1)
                folder = work / "resnet-pooling/vlad-adapter"
                report = experiment.runner.read_json(folder / "comparison.json")
                scores = experiment.runner.load_tensor(folder / "assessment-scores.pt")
                self.assertEqual(report["identity"], scores["identity"])
                self.assertEqual(report["scores_sha256"], experiment.runner.digest(folder / "assessment-scores.pt"))
                self.assertEqual(scores["scores"].shape, (6, 1))
                self.assertEqual(report["runtime"]["attempts"], 1)
                experiment.summary(plan, "fixture")
                summary = experiment.runner.read_json(work / "summary.json")
                self.assertFalse(summary["all_stages_complete"])
                self.assertEqual(len(summary["completed"]), 1)

    def test_main_acquires_all_four_locks_before_work(self):
        class StopAtBoundary(Guard):
            closed = False

            def check(self, **kwargs):
                raise experiment.runner.StopRun("Entry check finished")

            def close(self):
                self.closed = True

        guard = StopAtBoundary()
        plan = {"environment": {"gpu": "fixture", "torch": str(torch.__version__), "packages": {}}, "budget": {}}
        scratch = ROOT / ".cache/test-temporal-vlad"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temporary:
            root = Path(temporary)
            folders = [root / name for name in ("runs/sai-goal-test", "matched", "h01", "h02")]
            for folder in folders:
                folder.mkdir(parents=True)
            with (
                patch.object(experiment, "ROOT", root),
                patch.object(experiment, "WORK", folders[3]),
                patch.object(experiment.matched, "WORK", folders[1]),
                patch.object(experiment.context32, "WORK", folders[2]),
                patch.object(experiment, "prepare", return_value=(None, None, plan)),
                patch.object(experiment.runner, "Budget", return_value=guard),
                patch.object(experiment, "stage", side_effect=AssertionError("Training must not run")),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "get_device_name", return_value="fixture"),
                patch.object(sys, "argv", ["run_sai_goal_vlad.py", "--session-minutes", "30"]),
            ):
                experiment.main()
            self.assertTrue(guard.closed)
            for folder in folders:
                self.assertTrue((folder / "session.lock").is_file())
                with experiment.runner.locked_session(folder, False):
                    pass


if __name__ == "__main__":
    unittest.main()
