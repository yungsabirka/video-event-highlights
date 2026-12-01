"""Full H07 token-bank parity, checkpoint boundaries, pairing and CLI safety."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_sai_goal_frame_full as experiment
import cache_sai_goal_frame_full as cache
from video_event_highlights.features.full_frame import video_full_frame
from video_event_highlights.features.full_frame_reuse import FullFrameReuse
from video_event_highlights.video.decoder import DecodeError


class Guard:
    def check(self, **kwargs):
        pass
    def cache_write(self, path, value):
        experiment.runner.atomic_bytes(path, experiment.runner.tensor_bytes(value))


class ToyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, 5), nn.ReLU(), nn.Dropout(.2), nn.Linear(5, 1))
    def forward(self, x, mask):
        return self.net(x[:, 0])


class FrameFullTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        experiment.runner.torch = torch
        cls.scratch = ROOT / ".cache/test-frame-full"
        cls.scratch.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(42)

    def row(self, start, mtime=0):
        return {"video_path": "a", "source_mtime_ns": mtime, "start_ms": start, "end_ms": start + 8000,
                "duration_ms": 100000, "match_id": "fixture", "target": [0, 0, 0, 0]}

    def data(self, count=6):
        return torch.randn(count, 2, 3), torch.zeros(count, 2, dtype=torch.bool), (torch.arange(count) % 3 == 0).float()[:, None]

    def test_full_frame_reuse_is_bitwise_identical_for_both_native_pathways_and_bounded(self):
        config = {"mean": [.45] * 3, "std": [.225] * 3,
                  "x3d_s": {"frames": 4, "crop": 8}, "slowfast_r50": {"frames": 4, "crop": 8, "alpha": 2}}
        frames = np.random.default_rng(42).integers(0, 256, (7, 9, 16, 3), dtype=np.uint8)
        for family in config.keys() - {"mean", "std"}:
            for bound in (3 * 8 * 8 * 4, 100000):
                reuse = FullFrameReuse(config, family, bound)
                for indices in ((0, 1, 2, 3), (2, 3, 4, 5), (4, 5, 5, 6)):
                    clip = SimpleNamespace(frames=frames[list(indices)], actual_ms=list(indices))
                    actual, expected = reuse(clip), video_full_frame(clip.frames, config, family)
                    actual = actual if isinstance(actual, list) else [actual]
                    expected = expected if isinstance(expected, list) else [expected]
                    for a, b in zip(actual, expected):
                        torch.testing.assert_close(a, b, atol=0, rtol=0)
                    self.assertLessEqual(reuse.peak_cached_bytes, bound)
                with self.assertRaisesRegex(ValueError, "ordered"):
                    reuse(SimpleNamespace(frames=frames[:4], actual_ms=[0, 1, 2, 3]))

    def test_deduplication_preserves_every_original_token_and_boundary_mask(self):
        rows = [self.row(i * 1000) for i in range(40)]
        for family in ("resnet18", "slowfast_r50"):
            config, _ = cache.configs(family)
            keys, indices = cache.layout(rows, family, config)
            self.assertLess(len(keys), indices.numel())
            for row, ids in zip(rows, indices):
                restored = [None if i == 0 else keys[i - 1] for i in ids.tolist()]
                self.assertEqual(restored, cache.row_keys(row, family, config))
            self.assertTrue((indices[0, :8 if family == "resnet18" else 1] == 0).all())
        with self.assertRaisesRegex(ValueError, "one video"):
            cache.layout([rows[0], {**rows[1], "video_path": "b"}], "resnet18", {})

    def test_bank_checkpoint_resume_preserves_token_order_and_masks_whole_flank(self):
        class Pause(Guard):
            count = 0
            def check(self, **kwargs):
                self.count += 1
                if self.count == 2:
                    raise experiment.runner.StopRun("pause")
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            (root / "a").touch()
            rows = [self.row(0, (root / "a").stat().st_mtime_ns), self.row(1000, (root / "a").stat().st_mtime_ns)]
            plan = {"budget": {"bank_chunk_size": 4}}
            calls = []
            def chunk(model, family, source, keys, *args):
                calls.extend(keys)
                values = torch.tensor(keys, dtype=torch.float32)[:, None].expand(-1, 512).clone()
                ok = torch.tensor([k != 16250 for k in keys])
                values[~ok] = 0
                return values, ok, []
            with patch.object(cache, "WORK", root / "work"), patch.object(cache, "make_extractor", return_value=object()), \
                    patch.object(cache, "bank_chunk", side_effect=chunk), patch.object(torch.cuda, "empty_cache"):
                with self.assertRaises(experiment.runner.StopRun):
                    cache.half_data(({"dataset": root},), plan, "resnet18", "assessment", 0, rows, Pause(), "fixture")
                self.assertEqual(len(calls), 4)
                x, mask = cache.half_data(({"dataset": root},), plan, "resnet18", "assessment", 0, rows, Guard(), "fixture")
            keys, ids = cache.layout(rows, "resnet18", cache.configs("resnet18")[0])
            self.assertEqual(len(calls), len(keys))
            self.assertTrue(mask[0, :8].all())
            self.assertTrue(mask[0, -8:].all())
            self.assertFalse(mask[:, 8:24].any())
            self.assertEqual(x[0, 8, 0].item(), 250)
            self.assertFalse(x[mask].any())

    def test_central_gap_stops_without_removing_any_validation_window(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            (root / "a").touch()
            rows = [self.row(0, (root / "a").stat().st_mtime_ns)]
            def chunk(model, family, source, keys, *args):
                ok = torch.tensor([k != 250 for k in keys])
                return torch.zeros(len(keys), 512), ok, []
            with patch.object(cache, "WORK", root / "work"), patch.object(cache, "make_extractor", return_value=object()), \
                    patch.object(cache, "bank_chunk", side_effect=chunk), patch.object(torch.cuda, "empty_cache"):
                with self.assertRaisesRegex(DecodeError, "no windows removed"):
                    cache.half_data(({"dataset": root},), {"budget": {"bank_chunk_size": 128}}, "resnet18", "assessment", 0, rows, Guard(), "fixture")
            self.assertTrue((root / "work/decode-failure.json").is_file())
            self.assertEqual(len(rows), 1)

    def test_bank_decoder_isolates_individual_missing_timestamp_and_keeps_position(self):
        class Decoder:
            def __init__(self, path, intervals, *args):
                self.intervals = intervals
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def __iter__(self):
                for interval in self.intervals:
                    point = sum(interval) / 2
                    if point == 1250:
                        raise DecodeError("No frame within requested timestamp tolerance")
                    yield SimpleNamespace(frames=np.full((1, 8, 12, 3), 128, dtype=np.uint8), padded=[False])
        class Model:
            def __call__(self, x):
                return x.mean((1, 2, 3))[:, None].expand(-1, 512).clone()
        config = {"layout": "TCHW", "colour": "RGB", "interpolation": "bilinear", "crop_size": 8,
                  "antialias": True, "mean": [.5] * 3, "std": [.25] * 3}
        with patch.object(cache, "SequentialWindows", Decoder):
            values, ok, failures = cache.bank_chunk(Model(), "resnet18", None, [250, 1250, 2250], 3000, config, {}, Guard())
        self.assertEqual(ok.tolist(), [True, False, True])
        self.assertFalse(values[1].any())
        self.assertEqual(failures[0]["index"], 1)

    def test_verified_pilot_train_rows_are_reused_and_changed_source_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            (root / "a").touch()
            rows = [self.row(20000, (root / "a").stat().st_mtime_ns), self.row(30000, (root / "a").stat().st_mtime_ns)]
            source = root / "pilot.pt"
            experiment.runner.atomic_bytes(source, experiment.runner.tensor_bytes({"identity": "pilot", "row_key": ["a", 20000, 28000],
                "features": {"full_frame": torch.ones(32, 512)}, "padded": torch.zeros(32, dtype=torch.bool)}))
            plan = {"train_rows": rows, "pilot_train_reuse": {"resnet18": {"0": {"path": source.relative_to(ROOT).as_posix(),
                "sha256": experiment.runner.digest(source), "identity": "pilot"}}}}
            prepared = ({"dataset": root}, None, (torch.zeros(2, 1),))
            with patch.object(cache, "WORK", root / "work"), patch.object(cache, "make_extractor", return_value=object()), \
                    patch.object(cache, "extract_row", return_value=(torch.full((32, 512), 2.), torch.zeros(32, dtype=torch.bool), [])) as extract, \
                    patch.object(torch.cuda, "empty_cache"):
                result = cache.train_data(prepared, plan, "resnet18", Guard(), "fixture")
                cache.train_data(prepared, plan, "resnet18", Guard(), "fixture")
                self.assertEqual(extract.call_count, 1)
                self.assertEqual(result[0][:, 0, 0].tolist(), [1., 2.])
                rows[0]["source_mtime_ns"] += 1
                with self.assertRaisesRegex(ValueError, "source changed"):
                    cache.train_data(prepared, plan, "resnet18", Guard(), "fixture")

    def test_full_stage_trains_scores_each_half_and_skips_validated_completed_outputs(self):
        train, calibration, assessment = self.data(), self.data(), self.data()
        experiment.pilot.seed_everything(42)
        plan = {"budget": {"seed": 42, "head_batch_size": 2, "max_epochs": 2, "patience": 15, "learning_rate": .001},
            "initial_state_sha256": {"resnet-pooling": experiment.pilot.base.state_digest(ToyHead())},
            "validation_rows": {"assessment": {"a": [self.row(0)] * 3, "b": [{**self.row(0), "video_path": "b"}] * 3}}}
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            with (
                patch.object(experiment, "WORK", root), patch.object(experiment.pilot.base, "make_head", side_effect=lambda _: ToyHead()),
                patch.object(cache, "train_data", return_value=train), patch.object(cache, "calibration_data", return_value=calibration),
                patch.object(cache, "half_data", side_effect=lambda p, q, f, s, i, *args: (assessment[0][i * 3:(i + 1) * 3], assessment[1][:3])),
                patch.object(nn.Module, "cuda", lambda x: x), patch.object(torch.cuda, "empty_cache"),
                patch.object(torch.cuda, "reset_peak_memory_stats"), patch.object(torch.cuda, "max_memory_allocated", return_value=0),
                patch.object(experiment.audio, "compare", return_value={"fixture": True}),
            ):
                sound = {"scores": torch.zeros(6, 1), "usable": torch.ones(6, dtype=torch.bool)}
                experiment.stage((None,), sound, plan, "resnet-pooling", Guard(), "fixture")
                experiment.stage((None,), sound, plan, "resnet-pooling", Guard(), "fixture")
                experiment.summary("fixture")
            summary = experiment.runner.read_json(root / "summary.json")
            self.assertEqual(len(summary["completed"]), 1)
            self.assertFalse(summary["full_development_evaluation_complete"])
            scores = experiment.runner.load_tensor(root / "resnet-pooling/full_frame/assessment-scores.pt")
            self.assertEqual(scores["scores"].shape, (6, 1))
            self.assertEqual(len(list((root / "cache/scores/resnet-pooling").glob("*.pt"))), 2)

    def test_cli_acquires_and_releases_ten_locks_before_any_gpu_work(self):
        class Stop(Guard):
            closed = False
            def check(self, **kwargs):
                raise experiment.runner.StopRun("entry check")
            def close(self):
                self.closed = True
        guard = Stop()
        plan = {"environment": {"gpu": "fixture", "torch": str(torch.__version__), "packages": {}}, "budget": {},
                "audio_scores_sha256": "fixture", "audio_identity": "fixture"}
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            folders = [root / p for p in ("runs/sai-goal-test", "matched", "h01", "h02", "h03", "h04", "h05", "h06", "h07", "full")]
            for folder in folders:
                folder.mkdir(parents=True)
            base, previous = experiment.pilot.base, experiment.pilot.previous
            with (
                patch.object(experiment, "ROOT", root), patch.object(experiment, "WORK", folders[9]),
                patch.object(base.previous.matched, "WORK", folders[1]), patch.object(previous.previous.context32, "WORK", folders[2]),
                patch.object(base.previous.cache_source, "WORK", folders[3]), patch.object(base.previous, "WORK", folders[4]),
                patch.object(base, "WORK", folders[5]), patch.object(previous.previous, "WORK", folders[6]),
                patch.object(previous, "WORK", folders[7]), patch.object(experiment.pilot, "WORK", folders[8]),
                patch.object(experiment.preparation, "prepare", return_value=(None, plan)),
                patch.object(experiment.runner, "load_tensor", return_value={"identity": "fixture"}),
                patch.object(experiment.runner, "digest", return_value="fixture"), patch.object(experiment.runner, "Budget", return_value=guard),
                patch.object(experiment, "control", side_effect=AssertionError("Must stop before work")),
                patch.object(torch.cuda, "is_available", return_value=True), patch.object(torch.cuda, "get_device_name", return_value="fixture"),
                patch.object(sys, "argv", ["run_sai_goal_frame_full.py", "--session-minutes", "30"]),
            ):
                experiment.main()
            self.assertTrue(guard.closed)
            for folder in folders:
                with experiment.runner.locked_session(folder, False):
                    pass

    def test_crop_control_is_reused_exactly_without_copying_source_weights(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            report = {"best_epoch": 4, "results": {"fixture": True}, "runtime": {"active_seconds": 90.}}
            experiment.runner.atomic_json(source / "comparison.json", report)
            plan = {"controls": {"resnet-pooling": {"folder": source.relative_to(ROOT).as_posix()}}}
            with patch.object(experiment, "WORK", root / "full"):
                experiment.control(plan, "resnet-pooling", "fixture")
                experiment.control(plan, "resnet-pooling", "fixture")
                experiment.summary("fixture")
            folder = root / "full/resnet-pooling/crop"
            saved = experiment.runner.read_json(folder / "comparison.json")
            self.assertEqual(saved["results"], report["results"])
            self.assertTrue(saved["reused_control"])
            self.assertFalse((folder / "best.pt").exists())


if __name__ == "__main__":
    unittest.main()
