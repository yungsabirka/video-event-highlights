"""Offset target alignment, isolated timing changes and resumable regression."""

import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_sai_goal_offset as experiment
from video_event_highlights.models.temporal_offset import TemporalOffset


class Guard:
    def check(self, **kwargs):
        pass


class OffsetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        experiment.runner.torch = torch
        cls.scratch = ROOT / ".cache/test-temporal-offset"
        cls.scratch.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(42)

    def budget(self):
        return {"head_batch_size": 2, "max_epochs": 4, "patience": 15, "seed": 42, "learning_rate": .001,
                "projected_dim": 3, "hidden_dim": 5, "radius_ms": 2500}

    def test_targets_use_signed_nearest_event_and_validate_labels(self):
        rows = [{"video_path": "a", "start_ms": start, "end_ms": start + 8000} for start in (0, 1000, 10000)]
        labels = torch.tensor([[1.], [1.], [0.]])
        target = experiment.targets_for_rows(rows, {"a": [1500, 6500]}, labels)
        torch.testing.assert_close(target, torch.tensor([[-2500.], [1500.], [0.]]))
        with self.assertRaisesRegex(ValueError, "differs"):
            experiment.targets_for_rows(rows, {"a": [6500]}, torch.zeros_like(labels))
        with self.assertRaisesRegex(ValueError, "shape"):
            experiment.targets_for_rows(rows, {"a": []}, labels[:2])
        # A point exactly at the exclusive end cannot supervise that window.
        short = [{"video_path": "a", "start_ms": 0, "end_ms": 4000}]
        self.assertEqual(experiment.targets_for_rows(short, {"a": [4000]}, torch.zeros(1, 1)).item(), 0)

    def test_model_zero_start_bounds_masks_and_trainable_order(self):
        model = TemporalOffset(4, 6, 3, 5)
        x, mask = torch.randn(3, 6, 4), torch.zeros(3, 6, dtype=torch.bool)
        mask[0, 1] = True
        self.assertEqual(torch.count_nonzero(model(x, mask)), 0)
        optimizer = torch.optim.Adam(model.parameters(), lr=.01)
        target = torch.tensor([[-1000.], [500.], [1700.]])
        for _ in range(2):
            optimizer.zero_grad()
            ((model(x, mask) - target) / 2500).square().mean().backward()
            optimizer.step()
        self.assertGreater(model.project.weight.grad.abs().sum().item(), 0)
        changed = x.clone()
        changed[mask] = float("nan")
        torch.testing.assert_close(model(changed, mask), model(x, mask))
        torch.testing.assert_close(model(x[:1], mask[:1]), model(x, mask)[:1])
        self.assertFalse(torch.allclose(model(x.flip(1), mask.flip(1)), model(x, mask)))
        with torch.no_grad():
            model.output.bias.fill_(1e6)
        self.assertLessEqual(model(x, mask).abs().max().item(), 2500)

    def test_zero_offsets_reproduce_candidates_including_audio_gaps(self):
        group = {"a": [{"start_ms": i * 1000, "end_ms": i * 1000 + 8000, "duration_ms": 20000}
                       for i in range(10)],
                 "b": [{"start_ms": 0, "end_ms": 8000, "duration_ms": 10000}]}
        scores = np.random.default_rng(42).random((11, 1)).astype(np.float32)
        for available in (None, np.ones((11, 1), dtype=bool), np.arange(11)[:, None] % 3 != 0):
            expected = experiment.audio.candidates(group, scores, available)
            actual = experiment.evaluation.candidates(group, scores, np.zeros_like(scores), available)
            self.assertEqual(actual, expected)

    def test_shift_happens_before_nms_and_clips_to_half_bounds(self):
        group = {"a": [{"start_ms": start, "end_ms": start + 8000, "duration_ms": 20000}
                       for start in (0, 3000)]}
        scores = np.full((2, 1), .8)
        self.assertEqual(len(experiment.evaluation.candidates(group, scores, np.zeros((2, 1)))), 1)
        shifted = experiment.evaluation.candidates(group, scores, np.array([[-2000.], [2000.]]))
        self.assertEqual([row["timestamp_ms"] for row in shifted], [2000, 9000])
        self.assertEqual([row["score"] for row in shifted], [.8, .8])
        short = {"a": [{"start_ms": 0, "end_ms": 200, "duration_ms": 1000}]}
        self.assertEqual(experiment.evaluation.candidates(short, scores[:1], np.array([[-2500.]]))[0]["timestamp_ms"], 0)
        self.assertEqual(experiment.evaluation.candidates(short, scores[:1], np.array([[2500.]]))[0]["timestamp_ms"], 999)
        with self.assertRaisesRegex(ValueError, "radius"):
            experiment.evaluation.candidates(group, scores, np.full((2, 1), 2501.))

    def fixture(self):
        group = {f"v{i}": [{"start_ms": start, "end_ms": start + 8000, "duration_ms": 20000,
                            "match_id": f"m{i}"} for start in (0, 1000, 2000, 3000)] for i in range(6)}
        inputs = {"extra_grouped": group, "extra_truth": {"Goal": {video: [6000] for video in group}},
                  "deltas": [1., 2., 3., 4., 5.]}
        scores = np.linspace(.1, .9, 24)[:, None]
        sound = scores[::-1].astype(np.float32).copy()
        return inputs, scores, sound, np.ones_like(scores, dtype=bool)

    def test_zero_comparison_exactly_reproduces_previous_protocol(self):
        inputs, scores, sound, usable = self.fixture()
        reference = experiment.audio.compare(inputs, scores, sound, usable)
        result = experiment.evaluation.compare(inputs, scores, sound, usable, np.zeros_like(scores))
        self.assertEqual(reference, result["results"])
        errors = experiment.evaluation.common_event_errors(result, result)
        for mode in errors.values():
            self.assertEqual(mode["center_mean_absolute_error_ms"], mode["offset_mean_absolute_error_ms"])

    def test_heldout_labels_do_not_choose_its_threshold_or_audio_weight(self):
        inputs, scores, sound, usable = self.fixture()
        offsets = np.full_like(scores, 1000.)
        before = experiment.evaluation.compare(inputs, scores, sound, usable, offsets)
        changed = copy.deepcopy(inputs)
        changed["extra_truth"]["Goal"]["v0"] = [15000, 18000]
        after = experiment.evaluation.compare(changed, scores, sound, usable, offsets)
        for mode in ("video_only", "audio_only", "video_plus_audio"):
            left, right = (report["results"][mode]["folds"]["m0"] for report in (before, after))
            for policy in ("max_f1", "max_1_fp_per_match", "max_2_fp_per_match", "max_4_fp_per_match"):
                self.assertEqual(left[policy]["threshold"], right[policy]["threshold"])
            if mode == "video_plus_audio":
                self.assertEqual(left["audio_weight"], right["audio_weight"])

    def test_resume_matches_uninterrupted_regression(self):
        class PauseAfterEpochOne(Guard):
            boundaries = 0

            def check(self, boundary=False):
                if boundary:
                    self.boundaries += 1
                    if self.boundaries == 2:
                        raise experiment.runner.StopRun("Saved epoch one")

        data = torch.randn(6, 6, 4), torch.zeros(6, 6, dtype=torch.bool), torch.tensor([[-900.], [1200.]] * 3)
        initial = TemporalOffset(4, 6, 3, 5).state_dict()
        results = []
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            for name in ("full", "resumed"):
                folder = Path(temporary) / name
                folder.mkdir()
                model = TemporalOffset(4, 6, 3, 5)
                model.load_state_dict(initial)
                optimizer = torch.optim.Adam(model.parameters(), lr=.001)
                experiment.seed_everything(42)
                if name == "resumed":
                    with self.assertRaises(experiment.runner.StopRun):
                        experiment.fit(model, optimizer, data, data, PauseAfterEpochOne(), folder, "fixture", self.budget())
                    self.assertEqual(experiment.runner.load_tensor(folder / "last.pt")["epoch"], 1)
                    model = TemporalOffset(4, 6, 3, 5)
                    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
                experiment.fit(model, optimizer, data, data, Guard(), folder, "fixture", self.budget())
                results.append(experiment.runner.load_tensor(folder / "last.pt"))
            self.assertEqual(results[0]["history"], results[1]["history"])
            for key, value in results[0]["model"].items():
                torch.testing.assert_close(value, results[1]["model"][key], atol=0, rtol=0)

    def test_epoch_zero_remains_eligible(self):
        data = torch.randn(4, 6, 4), torch.zeros(4, 6, dtype=torch.bool), torch.zeros(4, 1)
        model = TemporalOffset(4, 6, 3, 5)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            epoch = experiment.fit(model, optimizer, data, data, Guard(), Path(temporary), "fixture",
                                   {**self.budget(), "patience": 2})
            self.assertEqual(epoch, 0)
            self.assertEqual(torch.count_nonzero(model(*data[:2])), 0)

    def test_family_trains_only_positive_windows_and_saves_offsets(self):
        labels = torch.tensor([[1.], [0.], [1.], [0.]])
        data = torch.randn(4, 6, 4), torch.zeros(4, 6, dtype=torch.bool), labels
        targets = [torch.tensor([[-900.], [0.], [1200.], [0.]])] * 3
        plan = {"budget": {**self.budget(), "max_epochs": 2},
                "support": [{"positive_windows": 2, "center_mae_ms": 1050.}] * 3,
                "parameters": {"x3d_s": 99}}
        real_fit = experiment.fit

        def positive_fit(model, optimizer, train, calibration, *args):
            self.assertEqual(len(train[0]), 2)
            self.assertEqual(len(calibration[0]), 2)
            torch.testing.assert_close(train[2], torch.tensor([[-900.], [1200.]]))
            return real_fit(model, optimizer, train, calibration, *args)

        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            with (
                patch.object(experiment, "WORK", Path(temporary)),
                patch.object(experiment, "make_head", side_effect=lambda *_: TemporalOffset(4, 6, 3, 5)),
                patch.object(experiment, "fit", side_effect=positive_fit),
                patch.object(experiment.cache_source, "load_data", return_value=data) as read,
                patch.object(torch.nn.Module, "cuda", lambda x: x),
                patch.object(torch.cuda, "empty_cache"),
                patch.object(torch.cuda, "reset_peak_memory_stats"),
                patch.object(torch.cuda, "max_memory_allocated", return_value=0),
            ):
                for _ in range(2):
                    experiment.train_family((None, None, [labels] * 3), targets, plan, "x3d_s", Guard(), "fixture")
                self.assertEqual(read.call_count, 3)
            folder = Path(temporary) / "x3d_s"
            saved = experiment.runner.load_tensor(folder / "assessment-offsets.pt")
            report = experiment.runner.read_json(folder / "complete.json")
            self.assertEqual(saved["identity"], report["identity"])
            self.assertEqual(saved["offsets_ms"].shape, (4, 1))
            self.assertEqual(report["offsets_sha256"], experiment.runner.digest(folder / "assessment-offsets.pt"))

    def test_cli_enters_and_releases_all_five_locks(self):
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
            folders = [root / name for name in ("runs/sai-goal-test", "matched", "h01", "h02", "h03")]
            for folder in folders:
                folder.mkdir(parents=True)
            with (
                patch.object(experiment, "ROOT", root), patch.object(experiment, "WORK", folders[4]),
                patch.object(experiment.matched, "WORK", folders[1]),
                patch.object(experiment.context32, "WORK", folders[2]),
                patch.object(experiment.cache_source, "WORK", folders[3]),
                patch.object(experiment, "prepare", return_value=(None, None, None, plan)),
                patch.object(experiment.runner, "Budget", return_value=guard),
                patch.object(experiment, "train_family", side_effect=AssertionError("Training must not start")),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "get_device_name", return_value="fixture"),
                patch.object(sys, "argv", ["run_sai_goal_offset.py", "--session-minutes", "30"]),
            ):
                experiment.main()
            self.assertTrue(guard.closed)
            for folder in folders:
                self.assertTrue((folder / "session.lock").is_file())
                with experiment.runner.locked_session(folder, False):
                    pass


if __name__ == "__main__":
    unittest.main()
