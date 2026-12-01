"""H07 spatial coverage, paired data, calibration isolation and exact resume."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_sai_goal_frame_pilot as experiment
import cache_sai_goal_frame_pilot as cache
import prepare_sai_goal_frame_pilot as preparation
from video_event_highlights.features.full_frame import fitted_shape, resnet_full_frame, video_full_frame
from video_event_highlights.features.video_models import prepare_video_input


class Guard:
    def check(self, **kwargs):
        pass
    def cache_write(self, path, value):
        experiment.runner.atomic_bytes(path, experiment.runner.tensor_bytes(value))


class ToyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, 5), nn.ReLU(), nn.Dropout(.2), nn.Linear(5, 1))
    def forward(self, x, padded):
        return self.net(x[:, 0])


class FramePilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        experiment.runner.torch = torch
        cls.scratch = ROOT / ".cache/test-frame-pilot"
        cls.scratch.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(42)

    def data(self):
        return torch.randn(6, 2, 3), torch.zeros(6, 2, dtype=torch.bool), torch.tensor([[1.], [0.], [0.]] * 2)

    def budget(self):
        return {"seed": 42, "head_batch_size": 2, "max_epochs": 3, "patience": 15, "learning_rate": .001}

    def records(self, count=6):
        return [{"target": int(i % 3 == 0), "window": {"match_id": str(i % 2), "video_path": "a", "start_ms": i * 8000,
                 "end_ms": i * 8000 + 8000, "duration_ms": 100000}} for i in range(count)]

    def test_resnet_full_frame_keeps_both_edges_and_mean_padding_and_uint8_resize(self):
        rgb = np.zeros((2, 4, 8, 3), dtype=np.uint8)
        rgb[:, :, :2, 0], rgb[:, :, -2:, 2] = 255, 255
        config = {"crop_size": 8, "layout": "TCHW", "colour": "RGB", "interpolation": "bilinear",
                  "antialias": True, "mean": [.5] * 3, "std": [.25] * 3}
        result = resnet_full_frame(rgb, config)
        self.assertEqual(result.shape, (2, 3, 8, 8))
        self.assertEqual(result.dtype, torch.float32)
        self.assertFalse(result[:, :, :2].any())
        self.assertFalse(result[:, :, -2:].any())
        self.assertTrue((result[:, 0, 2:6, :2] == 2).all())
        self.assertTrue((result[:, 2, 2:6, -2:] == 2).all())
        rgb = np.random.default_rng(42).integers(0, 256, (2, 9, 17, 3), dtype=np.uint8)
        shape = fitted_shape(9, 17, 8)
        expected = TF.resize(torch.from_numpy(rgb).permute(0, 3, 1, 2), list(shape),
                             InterpolationMode.BILINEAR, antialias=True)
        expected = TF.normalize(TF.convert_image_dtype(expected, torch.float32), config["mean"], config["std"])
        actual = resnet_full_frame(rgb, config)
        top = (8 - shape[0]) // 2
        torch.testing.assert_close(actual[:, :, top:top + shape[0]], expected, atol=0, rtol=0)

    def test_native_square_matches_crop_recipe_and_slowfast_pathways_preserve_order(self):
        config = {"mean": [.45] * 3, "std": [.225] * 3,
                  "x3d_s": {"frames": 4, "crop": 8}, "slowfast_r50": {"frames": 4, "crop": 8, "alpha": 2}}
        rgb = np.random.default_rng(42).integers(0, 256, (4, 16, 16, 3), dtype=np.uint8)
        for family in ("x3d_s", "slowfast_r50"):
            actual, expected = video_full_frame(rgb, config, family), prepare_video_input(rgb, config, family)
            if family == "slowfast_r50":
                self.assertEqual(len(actual), 2)
                torch.testing.assert_close(actual[0], actual[1][:, [0, 3]], atol=0, rtol=0)
                for a, b in zip(actual, expected):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
            else:
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_portrait_extreme_aspect_and_invalid_frames(self):
        self.assertEqual(fitted_shape(16, 9, 32), (32, 18))
        self.assertEqual(fitted_shape(1, 10000, 32), (1, 32))
        with self.assertRaises(ValueError):
            fitted_shape(0, 1, 32)
        with self.assertRaisesRegex(ValueError, "uint8"):
            resnet_full_frame(np.zeros((1, 8, 8, 3), dtype=np.float32), {})
        with self.assertRaisesRegex(ValueError, "frame count"):
            video_full_frame(np.zeros((1, 8, 8, 3), dtype=np.uint8), {"x3d_s": {"frames": 4}}, "x3d_s")

    def selection_fixture(self):
        classes = ["Goal", "Substitution", "Corner", "Shots on target"]
        starts = [56000, 57000, 0, 8000, 16000, 72000]
        targets = [[1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 1], [0] * 4, [0] * 4]
        rows = [{"video_path": "a", "start_ms": start, "end_ms": start + 8000, "target": target}
                for start, target in zip(starts, targets)]
        labels = torch.tensor([[1.], [1.], [0.], [0.], [0.], [0.]])
        events = {"a": [{"head": "action", "label": "Goal", "position_ms": 60000}]}
        return rows, labels, events, classes

    def test_sampling_uses_annotations_not_predictions_and_deduplicates_nearest_targets(self):
        rows, labels, events, classes = self.selection_fixture()
        budget = {"selection_seed": 47, "negative_goal_exclusion_ms": 20000}
        actual = preparation.select(rows, labels, events, classes, (1, 1, 1), "train", budget)
        self.assertEqual(actual, preparation.select(rows, labels, events, classes, (1, 1, 1), "train", budget))
        self.assertEqual({item["stratum"] for item in actual}, {"goal", "shots", "background"})
        self.assertEqual(next(item for item in actual if item["stratum"] == "goal")["source_index"], 0)
        self.assertNotIn(5, [item["source_index"] for item in actual])
        # Calibration keeps all its positive windows, not just one per annotation.
        self.assertEqual(sum(item["target"] for item in preparation.select(rows, labels, events, classes,
            (2, 1, 1), "calibration", budget)), 2)
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            preparation.select(rows, labels, events, classes, (2, 1, 1), "train", budget)
        with self.assertRaisesRegex(ValueError, "centered labels"):
            preparation.select(rows, 1 - labels, events, classes, (1, 1, 1), "train", budget)

    def test_threshold_is_fit_only_on_calibration_and_metrics_are_window_level(self):
        labels = torch.tensor([[1.], [0.], [1.], [0.], [0.], [0.]])
        scores = torch.tensor([[.8], [.6], [.7], [.3], [.2], [.1]])
        result = experiment.evaluate(labels, scores, labels, scores, self.records())
        changed = experiment.evaluate(labels, scores, 1 - labels, 1 - scores, self.records())
        self.assertEqual(result["calibration_selected_threshold"], changed["calibration_selected_threshold"])
        self.assertTrue(result["selected_window_metrics_only"])
        self.assertEqual(result["assessment"]["per_class"]["Goal"]["tp"], 2)
        self.assertEqual(len(result["per_match"]), 2)
        with self.assertRaisesRegex(ValueError, "probabilities"):
            experiment.evaluate(labels, scores, labels, scores * float("nan"), self.records())

    def test_validation_grid_without_origin_is_audited_without_mutating_source(self):
        rows, labels, events, classes = self.selection_fixture()
        for row in rows:
            row.update(match_id="a", duration_ms=100000)
        records = preparation.select(rows, labels, events, classes, (1, 1, 1), "assessment",
                                     {"selection_seed": 47, "negative_goal_exclusion_ms": 20000})
        result = preparation.support(records, events, classes)
        self.assertEqual(result["positive_windows"], 1)
        self.assertEqual(result["origins"], {"validation_grid": 3})
        self.assertTrue(all("origin" not in row for row in rows))

    def test_one_decode_batch_serves_both_spatial_arms(self):
        rgb = np.zeros((2, 8, 12, 3), dtype=np.uint8)
        clips = [SimpleNamespace(frames=rgb, padded=[False, False], actual_ms=[0., 500.])]
        class Decoder:
            def __init__(self, *args):
                pass
            def __enter__(self):
                return iter(clips)
            def __exit__(self, *args):
                pass
        class Model:
            def __call__(self, x):
                return x.mean((2, 3))
        config = {"layout": "TCHW", "colour": "RGB", "interpolation": "bilinear", "antialias": True,
                  "mean": [.5] * 3, "std": [.25] * 3, "resize_short_side": 8, "crop_size": 8}
        with patch.object(cache, "SequentialWindows", Decoder) as decoder:
            result, timing = cache.group(Model(), "resnet18", None, [(0, 1000)], 1000, 2, config, {}, Guard())
        self.assertEqual(set(result), {"crop", "full_frame"})
        self.assertEqual(result["crop"].shape, result["full_frame"].shape)
        self.assertEqual(set(timing), {"decode_seconds", "crop_seconds", "full_frame_seconds"})

    def test_paired_row_uses_same_masks_and_never_hides_central_failure(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            (root / "a").touch()
            row = {**self.records(1)[0]["window"], "start_ms": 20000, "end_ms": 28000,
                   "source_mtime_ns": (root / "a").stat().st_mtime_ns}
            def group(*args):
                intervals = args[3]
                if intervals[0][0] == 8000:
                    raise cache.DecodeError("No frame within requested timestamp tolerance")
                count = 16 if intervals[0][0] == 20000 else 8
                return {"crop": torch.ones(count, 512), "full_frame": torch.full((count, 512), 2.)}, {
                    "decode_seconds": 1., "crop_seconds": 1., "full_frame_seconds": 1.}
            with patch.object(cache, "group", side_effect=group):
                values, mask, warnings, timing = cache.extract_pair(None, "resnet18", row, root, {"frames": 16}, {}, Guard())
            self.assertTrue(mask[:8].all())
            self.assertFalse(mask[8:].any())
            self.assertFalse(values["crop"][:8].any())
            self.assertFalse(values["full_frame"][:8].any())
            self.assertEqual(len(warnings), 1)
            self.assertTrue((values["full_frame"][8:] == 2).all())
            with patch.object(cache, "group", side_effect=cache.DecodeError("central gap")):
                with self.assertRaisesRegex(cache.DecodeError, "central gap"):
                    cache.extract_pair(None, "resnet18", row, root, {"frames": 16}, {}, Guard())

    def test_native_pairs_run_real_transforms_and_batch_pathways_on_same_decoded_frames(self):
        class Backbone(nn.Module):
            def forward(self, x):
                if isinstance(x, list):
                    x = x[-1]
                return x.mean((2, 3, 4))
        class Model(nn.Module):
            feature_dim = 3
            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(torch.zeros(1), requires_grad=False)
                self.backbone = Backbone()
                self.eval()
            def forward(self, x):
                return self.backbone([v[None] for v in x] if isinstance(x, list) else x[None])
        clips = [SimpleNamespace(frames=np.full((4, 8, 16, 3), 30 + i * 20, dtype=np.uint8),
                                 padded=[False] * 4, actual_ms=[i * 1000 + j * 200 for j in range(4)]) for i in range(4)]
        class Decoder:
            def __init__(self, *args):
                pass
            def __enter__(self):
                return iter(clips)
            def __exit__(self, *args):
                pass
        config = {"mean": [.45] * 3, "std": [.225] * 3,
                  "x3d_s": {"frames": 4, "crop": 8}, "slowfast_r50": {"frames": 4, "crop": 8, "alpha": 2}}
        profile = {"max_cache_bytes": 4096, "x3d_s": {"native_batch_size": 2}, "slowfast_r50": {"native_batch_size": 1}}
        for family in ("x3d_s", "slowfast_r50"):
            with patch.object(cache, "SequentialWindows", Decoder):
                result, _ = cache.group(Model(), family, None, [(i * 1000, i * 1000 + 800) for i in range(4)],
                                        10000, 4, config, profile, Guard())
            self.assertEqual(result["crop"].shape, (4, 3))
            self.assertEqual(result["full_frame"].shape, (4, 3))
            self.assertTrue((result["crop"][1:] > result["crop"][:-1]).all())
            torch.testing.assert_close(result["full_frame"], result["crop"] * .5, atol=1e-6, rtol=0)

    def test_central_decode_failure_records_error_without_publishing_either_arm(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            (root / "a").touch()
            records = self.records(1)
            records[0]["window"]["source_mtime_ns"] = (root / "a").stat().st_mtime_ns
            with (
                patch.object(preparation, "WORK", root), patch.object(cache, "make_extractor", return_value=object()),
                patch.object(cache, "extract_pair", side_effect=cache.DecodeError("central gap")),
            ):
                with self.assertRaisesRegex(cache.DecodeError, "central gap"):
                    cache.read_split(({"dataset": root},), {"samples": {"train": records}},
                                     "x3d_s", "train", Guard(), "fixture")
            self.assertEqual(experiment.runner.read_json(root / "decode-failure.json")["error"], "central gap")
            self.assertFalse((root / "cache/x3d_s/train/00000.pt").exists())

    def test_pair_cache_survives_pause_and_resumes_without_reextracting_first_row(self):
        class Pause(Guard):
            count = 0
            def check(self, **kwargs):
                self.count += 1
                if self.count == 2:
                    raise experiment.runner.StopRun("pause")
        plan = {"samples": {"train": self.records(2)}}
        def value(*args):
            return {arm: torch.ones(6, 2048) for arm in preparation.ARMS}, torch.zeros(6, dtype=torch.bool), [], {}
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            (root / "a").touch()
            for item in plan["samples"]["train"]:
                item["window"]["source_mtime_ns"] = (root / "a").stat().st_mtime_ns
            with (
                patch.object(preparation, "WORK", root), patch.object(cache, "make_extractor", return_value=object()),
                patch.object(cache, "extract_pair", side_effect=value) as extract, patch.object(torch.cuda, "empty_cache"),
            ):
                with self.assertRaises(experiment.runner.StopRun):
                    cache.read_split(({"dataset": root},), plan, "x3d_s", "train", Pause(), "fixture")
                self.assertTrue((root / "cache/x3d_s/train/00000.pt").is_file())
                result = cache.read_split(({"dataset": root},), plan, "x3d_s", "train", Guard(), "fixture")
                self.assertEqual(extract.call_count, 2)
                torch.testing.assert_close(result["crop"][1], result["full_frame"][1])
            saved = experiment.runner.load_tensor(root / "cache/x3d_s/train/00000.pt")
            self.assertEqual(set(saved["features"]), {"crop", "full_frame"})

    def test_fit_matches_h06_and_resume_restores_dropout_rng(self):
        class Pause(Guard):
            count = 0
            def check(self, boundary=False):
                if boundary:
                    self.count += 1
                    if self.count == 2:
                        raise experiment.runner.StopRun("pause")
        data, initial = self.data(), ToyHead().state_dict()
        states = []
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            for kind in ("h06", "h07", "resumed"):
                folder = Path(temporary) / kind
                folder.mkdir()
                model = ToyHead()
                model.load_state_dict(initial)
                optimizer = torch.optim.Adam(model.parameters(), lr=.001)
                experiment.seed_everything(42)
                if kind == "resumed":
                    with self.assertRaises(experiment.runner.StopRun):
                        experiment.fit(model, optimizer, data, data, Pause(), folder, "fixture", self.budget())
                    model = ToyHead()
                    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
                fit = experiment.previous.fit if kind == "h06" else experiment.fit
                fit(model, optimizer, data, data, Guard(), folder, "fixture", self.budget())
                states.append(experiment.runner.load_tensor(folder / "last.pt"))
            for state in states[1:]:
                self.assertEqual(states[0]["history"], state["history"])
                for key, value in states[0]["model"].items():
                    torch.testing.assert_close(value, state["model"][key], atol=0, rtol=0)

    def test_stages_save_and_skip_independent_arms_without_source_mutation(self):
        data = self.data()
        paired = {arm: tuple(value.clone() for value in data) for arm in preparation.ARMS}
        paired["full_frame"][0].mul_(.5)
        experiment.seed_everything(42)
        plan = {"budget": self.budget(), "initial_state_sha256": {"resnet-pooling": experiment.base.state_digest(ToyHead())},
                "samples": {split: self.records() for split in preparation.SPLITS}}
        seen, real_fit = [], experiment.fit
        def fit(model, optimizer, train, *args):
            seen.append(train[0].clone())
            return real_fit(model, optimizer, train, *args)
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            with (
                patch.object(experiment, "WORK", root), patch.object(experiment, "fit", side_effect=fit),
                patch.object(cache, "read_split", return_value=paired), patch.object(experiment.base, "make_head", side_effect=lambda _: ToyHead()),
                patch.object(nn.Module, "cuda", lambda x: x), patch.object(torch.cuda, "empty_cache"),
                patch.object(torch.cuda, "reset_peak_memory_stats"), patch.object(torch.cuda, "max_memory_allocated", return_value=0),
            ):
                for arm in preparation.ARMS:
                    for _ in range(2):
                        experiment.stage(None, plan, "resnet-pooling", arm, Guard(), "fixture")
                experiment.summary("fixture")
            self.assertEqual(len(seen), 2)
            torch.testing.assert_close(seen[1], seen[0] * .5)
            summary = experiment.runner.read_json(root / "summary.json")
            self.assertEqual(len(summary["completed"]), 2)
            self.assertFalse(summary["all_stages_complete"])
            self.assertFalse(summary["full_development_evaluation_complete"])

    def test_all_four_real_heads_have_identical_pair_initial_states(self):
        for name in preparation.MODELS:
            experiment.seed_everything(42)
            left = experiment.base.make_head(name).eval()
            experiment.seed_everything(42)
            right = experiment.base.make_head(name).eval()
            self.assertEqual(experiment.base.state_digest(left), experiment.base.state_digest(right))
            dim, count = (512, 32) if name.startswith("resnet") else (2048 if name == "x3d" else 2304, 6)
            x, mask = torch.randn(2, count, dim), torch.zeros(2, count, dtype=torch.bool)
            torch.testing.assert_close(left(x, mask), right(x, mask), atol=0, rtol=0)

    def test_cli_acquires_and_releases_all_nine_locks_before_work(self):
        class Stop(Guard):
            closed = False
            def check(self, **kwargs):
                raise experiment.runner.StopRun("entry check")
            def close(self):
                self.closed = True
        guard = Stop()
        plan = {"environment": {"gpu": "fixture", "torch": str(torch.__version__), "packages": {}}, "budget": {}}
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            folders = [root / name for name in ("runs/sai-goal-test", "matched", "h01", "h02", "h03", "h04", "h05", "h06", "h07")]
            for folder in folders:
                folder.mkdir(parents=True)
            with (
                patch.object(experiment, "ROOT", root), patch.object(experiment, "WORK", folders[8]),
                patch.object(experiment.base.previous.matched, "WORK", folders[1]),
                patch.object(experiment.previous.previous.context32, "WORK", folders[2]),
                patch.object(experiment.base.previous.cache_source, "WORK", folders[3]),
                patch.object(experiment.base.previous, "WORK", folders[4]), patch.object(experiment.base, "WORK", folders[5]),
                patch.object(experiment.previous.previous, "WORK", folders[6]), patch.object(experiment.previous, "WORK", folders[7]),
                patch.object(preparation, "prepare", return_value=(None, plan)),
                patch.object(experiment.runner, "Budget", return_value=guard),
                patch.object(experiment, "stage", side_effect=AssertionError("No training during entry test")),
                patch.object(torch.cuda, "is_available", return_value=True), patch.object(torch.cuda, "get_device_name", return_value="fixture"),
                patch.object(sys, "argv", ["run_sai_goal_frame_pilot.py", "--session-minutes", "30"]),
            ):
                experiment.main()
            self.assertTrue(guard.closed)
            for folder in folders:
                with experiment.runner.locked_session(folder, False):
                    pass


if __name__ == "__main__":
    unittest.main()
