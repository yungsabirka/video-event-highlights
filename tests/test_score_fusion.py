"""Fusion initialization, absent audio, frozen input caching and exact resume."""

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
import run_sai_goal_fusion as experiment
from video_event_highlights.models.score_fusion import ScoreFusion, pack_inputs


class Guard:
    def check(self, **kwargs):
        pass

    def cache_write(self, path, value):
        experiment.runner.atomic_bytes(path, experiment.runner.tensor_bytes(value))


class FusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        experiment.runner.torch = torch
        cls.scratch = ROOT / ".cache/test-score-fusion"
        cls.scratch.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(42)

    def budget(self):
        return {"seed": 42, "hidden_dim": 8, "head_batch_size": 4, "expert_batch_size": 2,
                "learning_rate": .001, "max_epochs": 3, "patience": 15}

    def data(self, count=12):
        video = torch.linspace(.01, .99, count)[:, None]
        sound = video.flip(0)
        usable = torch.arange(count) % 4 != 0
        features = pack_inputs(video, sound, usable)
        labels = (torch.arange(count) % 3 == 0).double()[:, None]
        return features, torch.zeros(count, 1, dtype=torch.bool), labels

    def test_both_initial_models_are_exactly_half_mixtures_and_match_parameter_counts(self):
        data = self.data()
        expected = torch.where(data[0][:, 0, 2:3].bool(), .5 * data[0][:, 0, :1] + .5 * data[0][:, 0, 1:2],
                               data[0][:, 0, :1])
        for arm, count in zip(experiment.ARMS, (1, 49), strict=True):
            model = ScoreFusion(arm)
            values, weights = model.mix(data[0])
            torch.testing.assert_close(values, expected, atol=0, rtol=0)
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)
            self.assertEqual(set(weights.flatten().tolist()), {0., .5})

    def test_missing_audio_handles_nan_and_extremes_with_exact_fallback_and_zero_gradient(self):
        video = torch.tensor([[0.], [1.], [.1234567]])
        data = pack_inputs(video, torch.full_like(video, float("nan")), torch.zeros(3, dtype=torch.bool))
        for arm in experiment.ARMS:
            model = ScoreFusion(arm)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.fill_(100)
            values, weights = model.mix(data)
            self.assertTrue(torch.equal(values, video.double()))
            self.assertEqual(torch.count_nonzero(weights), 0)
            logits = model(data)
            self.assertTrue(torch.isfinite(logits).all())
            logits.sum().backward()
            self.assertEqual(sum(p.grad.abs().sum().item() for p in model.parameters()), 0)

    def test_gate_can_depend_on_confidence_while_scalar_stays_constant(self):
        features = pack_inputs(torch.tensor([[.1], [.9]]), torch.tensor([[.8], [.2]]), torch.ones(2, dtype=torch.bool))
        gate, constant = ScoreFusion("conditional-gate"), ScoreFusion("learned-constant")
        with torch.no_grad():
            gate.hidden.weight.zero_(); gate.hidden.bias.zero_()
            gate.hidden.weight[0, 0] = 2
            gate.output.weight.zero_(); gate.output.weight[0, 0] = 1
        weights = gate.mix(features)[1]
        self.assertNotEqual(weights[0].item(), weights[1].item())
        self.assertTrue(((weights >= 0) & (weights <= .75)).all())
        self.assertEqual(constant.mix(features)[1][0].item(), constant.mix(features)[1][1].item())

    def test_input_validation_and_minibatch_independence(self):
        with self.assertRaisesRegex(ValueError, "available audio"):
            pack_inputs(torch.zeros(1, 1), torch.tensor([[float("nan")]]), torch.ones(1, dtype=torch.bool))
        with self.assertRaisesRegex(ValueError, "video"):
            pack_inputs(torch.tensor([[1.1]]), torch.zeros(1, 1), torch.ones(1, dtype=torch.bool))
        with self.assertRaisesRegex(ValueError, "boolean"):
            pack_inputs(torch.zeros(1, 1), torch.zeros(1, 1), torch.ones(1))
        model, data = ScoreFusion("conditional-gate"), self.data()
        whole = experiment.score(model, data[0], 12, Guard())
        split = experiment.score(model, data[0], 2, Guard())
        for left, right in zip(whole, split, strict=True):
            torch.testing.assert_close(left, right, atol=0, rtol=0)

    def test_resume_matches_continuous_fusion_training(self):
        class PauseAfterEpochOne(Guard):
            boundaries = 0

            def check(self, boundary=False):
                if boundary:
                    self.boundaries += 1
                    if self.boundaries == 2:
                        raise experiment.runner.StopRun("Saved epoch one")

        data = self.data()
        initial = copy.deepcopy(ScoreFusion("conditional-gate").state_dict())
        results = []
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            for name in ("full", "resumed"):
                folder = Path(temporary) / name
                folder.mkdir()
                model = ScoreFusion("conditional-gate")
                model.load_state_dict(initial)
                optimizer = torch.optim.Adam(model.parameters(), lr=.001)
                experiment.seed_everything(42)
                if name == "resumed":
                    with self.assertRaises(experiment.runner.StopRun):
                        experiment.fit(model, optimizer, data, data, PauseAfterEpochOne(), folder, "fixture", self.budget())
                    model = ScoreFusion("conditional-gate")
                    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
                experiment.fit(model, optimizer, data, data, Guard(), folder, "fixture", self.budget())
                state = experiment.runner.load_tensor(folder / "last.pt")
                self.assertEqual(experiment.calibration_loss(model, data, 4, Guard()), state["best_loss"])
                results.append(state)
            self.assertEqual(results[0]["history"], results[1]["history"])
            for key, value in results[0]["model"].items():
                torch.testing.assert_close(value, results[1]["model"][key], atol=0, rtol=0)

    def test_epoch_zero_remains_eligible(self):
        data = self.data()
        model = ScoreFusion("learned-constant")
        optimizer = torch.optim.Adam(model.parameters(), lr=0)
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            epoch = experiment.fit(model, optimizer, data, data, Guard(), Path(temporary), "fixture",
                                   {**self.budget(), "patience": 2})
            self.assertEqual(epoch, 0)

    def test_audio_reader_is_cache_only_and_preserves_alignment(self):
        rows = [{"video_path": video} for video in ("b", "a", "b")]
        prepared = (None, [(None, None, [rows], None)])
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            paths = [Path(temporary) / f"{i}.pt" for i in (0, 1)]
            for path, video, value, size in zip(paths, ("b", "a"), (7, 11), (2, 1), strict=True):
                experiment.runner.atomic_bytes(path, experiment.runner.tensor_bytes({"identity": "audio-fixture", "video": video,
                    "spectra": torch.full((size, 40, 200), value, dtype=torch.uint8),
                    "usable": torch.ones(size, dtype=torch.bool)}))
            with (patch.object(experiment, "audio_cache_paths", return_value=paths),
                  patch.object(experiment.audio, "extract", side_effect=AssertionError("Decoding must never run"))):
                spectra, usable = experiment.read_audio_cache(prepared, 0, Guard(), "audio-fixture")
                self.assertEqual(spectra[:, 0, 0].tolist(), [7, 11, 7])
                self.assertTrue(usable.all())
                with self.assertRaisesRegex(ValueError, "audio cache"):
                    experiment.read_audio_cache(prepared, 0, Guard(), "different-id")
                paths[0].unlink()
                with self.assertRaises(FileNotFoundError):
                    experiment.read_audio_cache(prepared, 0, Guard(), "audio-fixture")

    def test_shared_audio_probability_cache_is_reused(self):
        labels = torch.tensor([[1.], [0.], [1.], [0.]])
        prepared = (None, None, [labels])
        model = experiment.audio.GoalAudio()
        usable = torch.tensor([True, True, False, False])
        plan = {"budget": self.budget(), "audio_coverage": {"train": {"usable": 2, "positive": 1}}}
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            source = root / "source"
            experiment.runner.atomic_bytes(source / "best.pt", experiment.runner.tensor_bytes({
                "identity": "audio-fixture", "model": model.state_dict()}))
            with (
                patch.object(experiment, "WORK", root / "fusion"), patch.object(experiment.audio, "WORK", source),
                patch.object(experiment, "read_audio_cache", return_value=(torch.zeros(4, 40, 200, dtype=torch.uint8), usable)),
                patch.object(experiment.audio, "score_audio", wraps=experiment.audio.score_audio) as score,
                patch.object(torch.nn.Module, "cuda", lambda x: x), patch.object(torch.cuda, "empty_cache"),
            ):
                first = experiment.cached_audio(prepared, {"identity": "audio-fixture"}, plan, 0, Guard(), "fixture")
                second = experiment.cached_audio(prepared, {"identity": "audio-fixture"}, plan, 0, Guard(), "fixture")
                self.assertEqual(score.call_count, 1)
                for left, right in zip(first, second, strict=True):
                    self.assertTrue(torch.equal(left, right))

    def test_video_input_scoring_uses_frozen_source_weights_and_reuses_probabilities(self):
        class ToyClassifier(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.output = torch.nn.Linear(3, 1)

            def forward(self, features, padded):
                return self.output(features[:, 0])

        data = torch.randn(6, 1, 3), torch.zeros(6, 1, dtype=torch.bool), torch.tensor([[1.], [0.]] * 3)
        prepared = (None, None, [data[2]])
        real_predict = experiment.previous.predict

        def frozen_predict(model, *args):
            self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))
            self.assertFalse(model.training)
            return real_predict(model, *args)

        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            source = root / "source"
            experiment.runner.atomic_bytes(source / "best.pt", experiment.runner.tensor_bytes({
                "identity": "H01-fixture", "model": ToyClassifier().state_dict()}))
            plan = {"budget": self.budget(), "sources": {"resnet-pooling": {
                "folder": source.relative_to(ROOT).as_posix(), "identity": "H01-fixture"}}}
            with (
                patch.object(experiment, "WORK", root / "fusion"),
                patch.object(experiment.previous.previous.cache_source, "load_data", return_value=data),
                patch.object(experiment.previous, "make_head", side_effect=lambda *_: ToyClassifier()),
                patch.object(experiment.previous, "predict", side_effect=frozen_predict) as predict,
                patch.object(torch.nn.Module, "cuda", lambda x: x), patch.object(torch.cuda, "empty_cache"),
            ):
                first = experiment.cached_video(prepared, plan, "resnet-pooling", 0, Guard(), "fixture")
                second = experiment.cached_video(prepared, plan, "resnet-pooling", 0, Guard(), "fixture")
                self.assertEqual(predict.call_count, 1)
                self.assertTrue(torch.equal(first, second))

    def test_stage_keeps_train_separate_and_evaluates_missing_audio(self):
        group = {f"v{i}": [{"start_ms": start, "end_ms": start + 8000, "duration_ms": 20000,
                            "match_id": f"m{i}"} for start in (0, 1000, 2000, 3000)] for i in range(6)}
        inputs = {"extra_grouped": group, "extra_truth": {"Goal": {video: [6000] for video in group}},
                  "deltas": [1., 2., 3., 4., 5.]}
        train, assessment = self.data(12), self.data(24)
        video = assessment[0][:, 0, :1].numpy()
        reference = experiment.audio.baseline.comparison(inputs, {"video_only": experiment.audio.candidates(group, video)})
        real_fit, used = experiment.fit, []

        def fit_spy(model, optimizer, a, b, *args):
            used.append((len(a[0]), len(b[0])))
            return real_fit(model, optimizer, a, b, *args)

        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            work = Path(temporary)
            source = work / "source"
            experiment.runner.atomic_json(source / "comparison.json", {"results": reference})
            plan = {"budget": {**self.budget(), "max_epochs": 2}, "parameters": {"learned-constant": 1, "conditional-gate": 49},
                    "sources": {"resnet-pooling": {"folder": source.relative_to(ROOT).as_posix()}}}
            with (
                patch.object(experiment, "WORK", work / "fusion"),
                patch.object(experiment, "load_inputs", side_effect=lambda *args: assessment if args[4] == 2 else train),
                patch.object(experiment, "input_provenance", return_value={"fixture": "frozen"}),
                patch.object(experiment, "fit", side_effect=fit_spy),
                patch.object(torch.cuda, "empty_cache"), patch.object(torch.cuda, "reset_peak_memory_stats"),
                patch.object(torch.cuda, "max_memory_allocated", return_value=0),
            ):
                for arm in experiment.ARMS:
                    for _ in range(2):
                        experiment.stage((inputs,), {"scores": torch.zeros(24, 1)}, plan, "resnet-pooling", arm, Guard(), "fixture")
                experiment.summary(plan, "fixture")
            self.assertEqual(used, [(12, 12), (12, 12)])
            for arm in experiment.ARMS:
                folder = work / "fusion/resnet-pooling" / arm
                report = experiment.runner.read_json(folder / "comparison.json")
                self.assertTrue(report["all_audio_missing_equals_video_exactly"])
                self.assertEqual(report["results"]["missing_audio"], reference["video_only"])
                self.assertEqual(report["scores_sha256"], experiment.runner.digest(folder / "assessment-scores.pt"))

    def test_cli_enters_and_releases_eight_locks_before_work(self):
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
            folders = [root / name for name in ("runs/sai-goal-test", "matched", "h01", "h02", "h03", "h04", "audio", "h05")]
            for folder in folders:
                folder.mkdir(parents=True)
            with (
                patch.object(experiment, "ROOT", root), patch.object(experiment, "WORK", folders[7]),
                patch.object(experiment.previous.previous.matched, "WORK", folders[1]),
                patch.object(experiment.context32, "WORK", folders[2]),
                patch.object(experiment.previous.previous.cache_source, "WORK", folders[3]),
                patch.object(experiment.previous.previous, "WORK", folders[4]),
                patch.object(experiment.previous, "WORK", folders[5]), patch.object(experiment.audio, "WORK", folders[6]),
                patch.object(experiment, "prepare", return_value=(None, None, plan)),
                patch.object(experiment.runner, "Budget", return_value=guard),
                patch.object(experiment, "stage", side_effect=AssertionError("Scoring/training must not start")),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "get_device_name", return_value="fixture"),
                patch.object(sys, "argv", ["run_sai_goal_fusion.py", "--session-minutes", "30"]),
            ):
                experiment.main()
            self.assertTrue(guard.closed)
            for folder in folders:
                self.assertTrue((folder / "session.lock").is_file())
                with experiment.runner.locked_session(folder, False):
                    pass


if __name__ == "__main__":
    unittest.main()
