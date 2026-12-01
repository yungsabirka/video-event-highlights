"""H06 data isolation, decoder checkpoints and paired-training reproducibility."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_sai_goal_data as experiment
import cache_sai_goal_data as cache
import prepare_sai_goal_data as preparation


class Guard:
    def check(self, **kwargs):
        pass

    def cache_write(self, path, value):
        experiment.runner.atomic_bytes(path, experiment.runner.tensor_bytes(value))


class ToyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(3, 5), nn.ReLU(), nn.Dropout(.2), nn.Linear(5, 1))

    def forward(self, features, padded):
        return self.hidden(features[:, 0])


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        experiment.runner.torch = torch
        cls.scratch = ROOT / ".cache/test-goal-data"
        cls.scratch.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(42)

    def budget(self):
        return {"seed": 42, "head_batch_size": 2, "max_epochs": 3, "patience": 15, "learning_rate": .001}

    def data(self, count=6):
        return torch.randn(count, 2, 3), torch.zeros(count, 2, dtype=torch.bool), (torch.arange(count) % 3 == 0).float()[:, None]

    def row(self, start, target=None, video="a"):
        target = target or [0, 0, 0, 0]
        return {"video_path": video, "start_ms": start, "end_ms": start + 8000,
                "duration_ms": 100000, "match_id": video, "split": "train", "target": target,
                "origin": "event" if any(target) else "uniform_background_rejection"}

    def mining_fixture(self):
        base = [self.row(t) for t in (8000, 16000, 24000)] + [self.row(56000, [1, 0, 0, 0])]
        extra = [self.row(0), self.row(1000), self.row(32000, [0, 0, 0, 1]),
                 self.row(56000, [1, 0, 0, 0]), self.row(0, video="b")]
        events = {"a": [{"head": "action", "label": "Goal", "position_ms": 60000}], "b": []}
        budget = {"hard_negatives": 2, "goal_exclusion_ms": 20000, "minimum_random_background": 1,
                  "maximum_mined_overlap_iou": .5}
        return base, extra, events, budget

    def test_annotation_timestamps_are_distinct_from_nearest_targets_and_diagnostic_groups(self):
        rows = [self.row(0, [1, 0, 0, 0])]
        events = {"a": [{"head": "action", "label": "Goal", "position_ms": t} for t in (4000, 4069, 4069)]}
        support = preparation.describe(rows, events, ["Goal", "Substitution", "Corner", "Shots on target"])
        self.assertEqual(support["covered_goal_timestamps"], 2)
        self.assertEqual(support["nearest_goal_target_ids"], 1)
        self.assertEqual(support["covered_close_groups_2000ms_diagnostic"], 1)
        self.assertEqual(len(events["a"]), 3)

    def test_mining_preserves_goal_support_video_counts_and_other_class_labels(self):
        base, extra, events, budget = self.mining_fixture()
        args = (base, extra, [.001, .002, .003, .9], [.9, .85, .8, .95, .99], events,
                ["Goal", "Substitution", "Corner", "Shots on target"], budget)
        result = preparation.mine(*args)
        self.assertEqual(result, preparation.mine(*args))
        self.assertEqual([pair["extra_index"] for pair in result["pairs"]], [0, 2])
        self.assertEqual(result["before"]["positive_windows"], result["after"]["positive_windows"])
        self.assertEqual(result["before"]["video_halves"], result["after"]["video_halves"])
        self.assertEqual(result["after"]["multiclass_positive_windows"]["Shots on target"], 1)
        self.assertGreaterEqual(result["after"]["random_background_windows"], 1)
        self.assertIn("Unverified", result["replay_status"])
        with self.assertRaisesRegex(ValueError, "no silent reduction"):
            preparation.mine(*args[:-1], {**budget, "hard_negatives": 3})

    def test_mining_rejects_nonfinite_scores_and_near_goal_negatives(self):
        base, extra, events, budget = self.mining_fixture()
        self.assertFalse(preparation.eligible(self.row(72000), events, 0, 20000))
        self.assertTrue(preparation.eligible(self.row(8000), events, 0, 20000))
        with self.assertRaisesRegex(ValueError, "confidence"):
            preparation.mine(base, extra, [float("nan")] * 4, [.5] * 5, events, ["Goal"], budget)

    def test_tensor_assembly_keeps_source_immutable_and_cannot_replace_positive(self):
        original, extra = self.data(), self.data(3)
        source = tuple(t.clone() for t in original)
        extra[2][1] = 0
        mining = {"pairs": [{"base_index": 1, "extra_index": 1}]}
        actual = experiment.assemble(original, extra, "hard4096", mining)
        self.assertEqual(len(experiment.assemble(original, extra, "expanded8192", mining)[0]), 9)
        torch.testing.assert_close(actual[0][1], extra[0][1])
        for a, b in zip(source, original):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        with self.assertRaisesRegex(ValueError, "Goal-positive"):
            experiment.assemble(original, extra, "hard4096", {"pairs": [{"base_index": 0, "extra_index": 1}]})

    def test_sparse_context_geometry_and_boundaries_match_h01(self):
        row = self.row(20000)
        left, central, right = cache.windows_for(row, "resnet18", {})
        self.assertEqual((left, central, right), ((8000, 12000), [(20000, 28000)], (36000, 40000)))
        config = preparation.previous.previous.previous.matched.toml("video-extractors.toml")
        for family in ("x3d_s", "slowfast_r50"):
            left, central, right = cache.windows_for(row, family, config)
            self.assertEqual(central, cache.subclip_bounds(20000, 28000, config[family], 4))
            self.assertEqual(left[0], 8000)
            self.assertEqual(right[1], 40000)
        self.assertIsNone(cache.windows_for(self.row(0), "resnet18", {})[0])
        self.assertIsNone(cache.windows_for(self.row(92000), "resnet18", {})[2])

    def test_resnet_central_features_survive_and_pts_flank_gap_is_explicit(self):
        class Decoder:
            def __init__(self, source, intervals, *args):
                self.interval = intervals[0]
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def __iter__(self):
                if self.interval[0] == 8000:
                    raise cache.DecodeError("No frame within requested timestamp tolerance")
                yield SimpleNamespace(frames=torch.ones(8, 512))

        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            (root / "a").touch()
            row = {**self.row(20000), "source_mtime_ns": (root / "a").stat().st_mtime_ns}
            central = torch.full((16, 512), 2.), torch.zeros(16, dtype=torch.bool)
            config = {"decoder_max_timestamp_error_ms": 50, "decoder_threads": 1}
            with patch.object(cache, "SequentialWindows", Decoder), patch.object(cache, "transform_frames", side_effect=lambda x, _: x):
                features, mask, warnings = cache.extract_row(nn.Identity(), "resnet18", row, root, config, {}, Guard(), central)
            torch.testing.assert_close(features[8:24], central[0])
            self.assertTrue(mask[:8].all())
            self.assertFalse(mask[8:].any())
            self.assertEqual(len(warnings), 1)
            self.assertEqual(warnings[0]["start_ms"], 8000)

    def test_native_decoding_is_batched_without_reordering_and_rejects_padding(self):
        intervals = [(1000 * i, 1000 * i + 800) for i in range(4)]
        clips = [SimpleNamespace(padded=[False], index=i) for i in range(4)]
        class Decoder:
            def __init__(self, *args):
                pass
            def __enter__(self):
                return iter(clips)
            def __exit__(self, *args):
                pass
        calls = []
        def extract(model, items):
            calls.append(items)
            return torch.tensor(items)[:, None]
        with (
            patch.object(cache, "SequentialWindows", Decoder),
            patch.object(cache, "SpatialFrameReuse", return_value=lambda c: c.index),
            patch.object(cache, "extract_native_batch", side_effect=extract),
        ):
            result = cache.native_group(None, None, intervals, 10000, {"x3d_s": {"frames": 13}}, "x3d_s",
                                        {"max_cache_bytes": 10, "x3d_s": {"native_batch_size": 2}}, Guard())
            self.assertEqual(calls, [[0, 1], [2, 3]])
            self.assertEqual(result.flatten().tolist(), [0, 1, 2, 3])
            clips[0].padded = [True]
            with self.assertRaisesRegex(cache.DecodeError, "padding"):
                cache.native_group(None, None, intervals, 10000, {"x3d_s": {"frames": 13}}, "x3d_s",
                                   {"max_cache_bytes": 10, "x3d_s": {"native_batch_size": 2}}, Guard())

    def test_extra_cache_resumes_at_next_row_and_central_failure_stops_without_replacement(self):
        class PauseAtSecond(Guard):
            count = 0
            def check(self, **kwargs):
                self.count += 1
                if self.count == 2:
                    raise experiment.runner.StopRun("pause")
        rows = [self.row(0), self.row(8000)]
        plan = {"samples": {"extra4096": rows}}
        prepared = ({"dataset": ROOT},)
        labels = torch.zeros(4098, 1)
        def value(*args):
            return torch.ones(6, 2048), torch.zeros(6, dtype=torch.bool), []
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            with (
                patch.object(preparation, "WORK", root), patch.object(cache, "make_extractor", return_value=None),
                patch.object(cache, "extract_row", side_effect=value) as extract,
                patch.object(torch.cuda, "empty_cache"),
            ):
                with self.assertRaises(experiment.runner.StopRun):
                    cache.read_extra(prepared, plan, "x3d_s", labels, PauseAtSecond(), "fixture")
                self.assertTrue((root / "cache/x3d_s/00000.pt").is_file())
                self.assertFalse((root / "cache/x3d_s/00001.pt").exists())
                result = cache.read_extra(prepared, plan, "x3d_s", labels, Guard(), "fixture")
                self.assertEqual(extract.call_count, 2)
                self.assertEqual(result[0].shape, (2, 6, 2048))
                self.assertEqual(len(result[2]), 2)
            with (
                patch.object(preparation, "WORK", root / "failed"),
                patch.object(cache, "make_extractor", return_value=None),
                patch.object(cache, "extract_row", side_effect=cache.DecodeError("central failure")),
            ):
                with self.assertRaisesRegex(cache.DecodeError, "central failure"):
                    cache.read_extra(prepared, plan, "x3d_s", labels, Guard(), "fixture")
            self.assertEqual(experiment.runner.read_json(root / "failed/decode-failure.json")["extra_index"], 0)
            self.assertFalse((root / "failed/cache/x3d_s/00000.pt").exists())

    def test_h06_matches_reused_h04_binary_training_bit_for_bit(self):
        data = self.data()
        initial = ToyHead().state_dict()
        results = []
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            for control in (True, False):
                folder = Path(temporary) / str(control)
                folder.mkdir()
                model = ToyHead()
                model.load_state_dict(initial)
                optimizer = torch.optim.Adam(model.parameters(), lr=.001)
                experiment.seed_everything(42)
                if control:
                    experiment.base.fit(model, optimizer, data, data, torch.ones_like(data[2]), Guard(), folder, "fixture", self.budget())
                else:
                    experiment.fit(model, optimizer, data, data, Guard(), folder, "fixture", self.budget())
                results.append(experiment.runner.load_tensor(folder / "last.pt"))
            self.assertEqual(results[0]["history"], results[1]["history"])
            for key, tensor in results[0]["model"].items():
                torch.testing.assert_close(tensor, results[1]["model"][key], atol=0, rtol=0)

    def test_head_resume_restores_dropout_and_epoch_zero_remains_eligible(self):
        class PauseAfterEpochOne(Guard):
            count = 0
            def check(self, boundary=False):
                if boundary:
                    self.count += 1
                    if self.count == 2:
                        raise experiment.runner.StopRun("pause")
        data = self.data()
        initial = ToyHead().state_dict()
        states = []
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            for paused in (False, True):
                folder = Path(temporary) / str(paused)
                folder.mkdir()
                model = ToyHead()
                model.load_state_dict(initial)
                optimizer = torch.optim.Adam(model.parameters(), lr=.001)
                experiment.seed_everything(42)
                if paused:
                    with self.assertRaises(experiment.runner.StopRun):
                        experiment.fit(model, optimizer, data, data, PauseAfterEpochOne(), folder, "fixture", self.budget())
                    self.assertEqual(experiment.runner.load_tensor(folder / "last.pt")["epoch"], 1)
                    model = ToyHead()
                    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
                experiment.fit(model, optimizer, data, data, Guard(), folder, "fixture", self.budget())
                states.append(experiment.runner.load_tensor(folder / "last.pt"))
            self.assertEqual(states[0]["history"], states[1]["history"])
            for key, tensor in states[0]["model"].items():
                torch.testing.assert_close(tensor, states[1]["model"][key], atol=0, rtol=0)
            folder = Path(temporary) / "zero"
            folder.mkdir()
            model = ToyHead()
            optimizer = torch.optim.Adam(model.parameters(), lr=0)
            self.assertEqual(experiment.fit(model, optimizer, data, data, Guard(), folder, "fixture", self.budget()), 0)

    def test_stages_use_distinct_data_and_save_then_skip_validated_artifacts(self):
        original, extra, calibration = self.data(), self.data(3), self.data()
        extra[2][1] = 0
        mining = {"pairs": [{"base_index": 1, "extra_index": 1}], "after": {"windows": 6}}
        experiment.seed_everything(42)
        plan = {"budget": self.budget(), "initial_state_sha256": {"resnet-pooling": experiment.base.state_digest(ToyHead())},
                "support": {"expanded8192": {"windows": 9}}}
        sound = {"scores": torch.full((6, 1), .5), "usable": torch.ones(6, dtype=torch.bool)}
        train_sizes, actual_fit = [], experiment.fit
        def fit(model, optimizer, train, *args):
            train_sizes.append(len(train[0]))
            return actual_fit(model, optimizer, train, *args)
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            experiment.runner.atomic_json(root / "mining-plan.json", mining)
            with (
                patch.object(experiment, "WORK", root), patch.object(experiment, "fit", side_effect=fit),
                patch.object(experiment.base, "make_head", side_effect=lambda *_: ToyHead()),
                patch.object(experiment, "base_data", side_effect=lambda p, q, n, i, g: original if i == 0 else calibration),
                patch.object(cache, "read_extra", return_value=extra),
                patch.object(experiment.audio, "compare", return_value={"fixture": True}),
                patch.object(nn.Module, "cuda", lambda x: x), patch.object(torch.cuda, "empty_cache"),
                patch.object(torch.cuda, "reset_peak_memory_stats"), patch.object(torch.cuda, "max_memory_allocated", return_value=0),
            ):
                for arm in preparation.ARMS[1:]:
                    for _ in range(2):
                        experiment.stage((None,), sound, None, plan, mining, "resnet-pooling", arm, Guard(), "fixture")
                experiment.summary(plan, "fixture")
            self.assertEqual(train_sizes, [9, 6])
            summary = experiment.runner.read_json(root / "summary.json")
            self.assertEqual(summary["new_training_count"], 2)
            self.assertEqual(summary["reused_control_count"], 0)
            self.assertFalse(summary["all_stages_complete"])
            for arm in preparation.ARMS[1:]:
                folder = root / "resnet-pooling" / arm
                report = experiment.runner.read_json(folder / "comparison.json")
                self.assertEqual(report["scores_sha256"], experiment.runner.digest(folder / "assessment-scores.pt"))

    def test_cli_acquires_and_releases_all_eight_locks_before_work(self):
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
            folders = [root / name for name in ("runs/sai-goal-test", "matched", "h01", "h02", "h03", "h04", "h05", "h06")]
            for folder in folders:
                folder.mkdir(parents=True)
            with (
                patch.object(experiment, "ROOT", root), patch.object(experiment, "WORK", folders[7]),
                patch.object(experiment.base.previous.matched, "WORK", folders[1]),
                patch.object(experiment.previous.context32, "WORK", folders[2]),
                patch.object(experiment.base.previous.cache_source, "WORK", folders[3]),
                patch.object(experiment.base.previous, "WORK", folders[4]),
                patch.object(experiment.base, "WORK", folders[5]), patch.object(experiment.previous, "WORK", folders[6]),
                patch.object(preparation, "prepare", return_value=(None, None, None, None, plan)),
                patch.object(experiment.runner, "Budget", return_value=guard),
                patch.object(experiment, "ensure_mining", side_effect=AssertionError("Inference must not start")),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "get_device_name", return_value="fixture"),
                patch.object(sys, "argv", ["run_sai_goal_data.py", "--session-minutes", "30"]),
            ):
                experiment.main()
            self.assertTrue(guard.closed)
            for folder in folders:
                self.assertTrue((folder / "session.lock").is_file())
                with experiment.runner.locked_session(folder, False):
                    pass

    def test_frozen_mining_resume_revalidates_scores_and_selected_windows_without_inference(self):
        base, extra, events, budget = self.mining_fixture()
        classes = ["Goal", "Substitution", "Corner", "Shots on target"]
        original_scores, extra_scores = [.001, .002, .003, .9], [.9, .85, .8, .95, .99]
        mined = preparation.mine(base, extra, original_scores, extra_scores, events, classes, budget)
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            original_path = root / "base.pt"
            experiment.runner.atomic_bytes(original_path, experiment.runner.tensor_bytes({"identity": "base-id", "scores": torch.tensor(original_scores)[:, None]}))
            scores_path = root / "mining-extra-scores.pt"
            experiment.runner.atomic_bytes(scores_path, experiment.runner.tensor_bytes({
                "identity": experiment.audio.baseline.extractors.identity(["fixture", "mining-extra"]),
                "scores": torch.tensor(extra_scores, dtype=torch.float64)[:, None]}))
            # Use exactly the serialized precision for the immutable selection.
            original_scores = experiment.runner.load_tensor(original_path)["scores"].flatten().tolist()
            mined = preparation.mine(base, extra, original_scores, extra_scores, events, classes, budget)
            saved = {"identity": "fixture", **mined, "extra_scores_sha256": experiment.runner.digest(scores_path)}
            experiment.runner.atomic_json(root / "mining-plan.json", saved)
            plan = {"mining_base_scores": original_path.relative_to(ROOT).as_posix(), "base_score_identity": "base-id",
                    "samples": {"base4096": base, "extra4096": extra}, "budget": budget}
            with patch.object(experiment, "WORK", root), patch.object(cache, "read_extra", side_effect=AssertionError("No inference on resume")):
                actual = experiment.ensure_mining(({"classes": classes},), events, None, plan, Guard(), "fixture")
                self.assertEqual(actual, saved)
                saved["pairs"][0]["extra_index"] = 1
                experiment.runner.atomic_json(root / "mining-plan.json", saved)
                with self.assertRaisesRegex(ValueError, "selection changed"):
                    experiment.ensure_mining(({"classes": classes},), events, None, plan, Guard(), "fixture")

    def test_register_control_reuses_report_without_copying_weights(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            experiment.runner.atomic_json(source / "comparison.json", {"results": {"fixture": True}, "best_epoch": 2,
                                                                        "runtime": {"active_seconds": 12.}})
            plan = {"controls": {"resnet-pooling": {"folder": source.relative_to(ROOT).as_posix()}}}
            with patch.object(experiment, "WORK", root / "new"):
                experiment.register_control(plan, "resnet-pooling", "fixture")
                experiment.register_control(plan, "resnet-pooling", "fixture")
                experiment.summary(plan, "fixture")
            folder = root / "new/resnet-pooling/base4096"
            self.assertTrue((folder / "comparison.json").is_file())
            self.assertFalse((folder / "best.pt").exists())
            summary = experiment.runner.read_json(root / "new/summary.json")
            self.assertEqual(summary["reused_control_count"], 1)
            self.assertEqual(summary["new_training_count"], 0)


if __name__ == "__main__":
    unittest.main()
