"""CPU parity, resumable banks, score provenance and transfer-threshold isolation."""
from contextlib import ExitStack
from copy import deepcopy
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
import run_sai_backbone_full as experiment
import cache_sai_backbone_full as cache
from video_event_highlights.video.decoder import DecodeError, frame_centres


class Guard:
    def check(self, **kwargs):
        pass
    def cache_write(self, path, value):
        experiment.runner.atomic_bytes(path, experiment.runner.tensor_bytes(value))


class Decoder:
    missing = set()
    def __init__(self, path, intervals, duration, count=16, *args):
        self.intervals, self.count = intervals, count
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass
    def __iter__(self):
        for start, end in self.intervals:
            points = frame_centres(start, end, self.count)
            if any(point in self.missing for point in points):
                raise DecodeError("No frame within requested timestamp tolerance")
            frames = np.stack([np.full((9, 16, 3), int(point) % 253, dtype=np.uint8) for point in points])
            yield SimpleNamespace(frames=frames, padded=[False] * len(points))


class Body(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift
    def forward(self, x):
        return (x.mean((1, 2, 3))[:, None] + self.shift).expand(-1, 512).clone()


class Extractor(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.backbone = Body(shift)
    def forward(self, x, frame_batch_size):
        return torch.cat([self.backbone(chunk) for chunk in x.split(frame_batch_size)])


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))
    def forward(self, x, mask):
        valid = (~mask).unsqueeze(-1)
        return (x * valid).sum((1, 2))[:, None] / valid.sum((1, 2))[:, None] / 512 * self.scale


class FullBackboneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        experiment.runner.torch = torch
        cls.scratch = ROOT / ".cache/test-backbone-full"
        cls.scratch.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        Decoder.missing = set()

    def config(self):
        return {"layout": "TCHW", "colour": "RGB", "interpolation": "bilinear", "resize_short_side": 10,
            "crop_size": 8, "antialias": True, "mean": [.485, .456, .406], "std": [.229, .224, .225],
            "decoder_max_timestamp_error_ms": 120, "decoder_threads": 1}

    def models(self):
        return {arm: (Extractor(i / 10).eval(), Head().eval()) for i, arm in enumerate(cache.ARMS)}

    def row(self, start, mtime, duration=100000):
        return {"video_path": "a", "source_mtime_ns": mtime, "start_ms": start, "end_ms": start + 8000,
            "duration_ms": duration, "match_id": "fixture", "target": [0] * 4, "split": "valid"}

    def test_unique_banks_match_direct_pilot_windows_with_crop_for_both_arms_and_boundaries(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            (root / "a").touch()
            rows = [self.row(start, (root / "a").stat().st_mtime_ns) for start in (0, 21000, 92000)]
            plan = {"validation_rows": {"calibration": {"a": rows}}, "half_order": {"calibration": ["a"]},
                "input_config": self.config(), "budget": {"frame_batch_size": 8},
                "parity": {"feature_rtol": 1e-4, "feature_atol": 1e-5, "score_rtol": 1e-5, "score_atol": 1e-6}}
            with patch.object(experiment, "WORK", root), patch.object(cache, "SequentialWindows", Decoder), \
                 patch.object(experiment.pilot.probe, "SequentialWindows", Decoder), \
                 patch.object(experiment.pilot.probe.isolated.previous.cache, "configs", return_value=(self.config(), {})):
                experiment.parity(({"dataset": root},), plan, self.models(), Guard(), "fixture")
            saved = experiment.runner.read_json(root / "parity.json")
            self.assertTrue(saved["passed"])
            for item in saved["cases"]:
                for errors in item["errors"].values():
                    self.assertEqual(errors, {"feature_max_abs": 0., "probability_max_abs": 0.})

    def test_resume_keeps_completed_chunks_and_rejects_changed_weight_identity(self):
        class Pause(Guard):
            boundaries = 0
            def check(self, boundary=False):
                self.boundaries += int(boundary)
                if self.boundaries == 3:
                    raise experiment.runner.StopRun("fixture pause")
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            (root / "a").touch()
            rows = [self.row(start, (root / "a").stat().st_mtime_ns) for start in (21000, 22000, 23000)]
            plan = {"input_config": self.config(), "budget": {"bank_chunk_size": 8, "frame_batch_size": 8},
                "validation_rows": {"assessment": {"a": rows}}}
            with patch.object(cache, "WORK", root / "work"), patch.object(cache, "SequentialWindows", Decoder), \
                 patch.object(cache, "bank_chunk", wraps=cache.bank_chunk) as chunk:
                with self.assertRaises(experiment.runner.StopRun):
                    cache.read_half(plan, root, self.models, "assessment", 0, rows, Pause(), "fixture")
                self.assertEqual(chunk.call_count, 2)
                before = {p: experiment.runner.digest(p) for p in (root / "work").rglob("*.pt")}
                banks, indices, masks, manifests = cache.read_half(plan, root, self.models, "assessment", 0, rows, Guard(), "fixture")
                self.assertEqual(chunk.call_count, len(manifests))
                self.assertTrue(all(experiment.runner.digest(p) == digest for p, digest in before.items()))
                logits = cache.predict_banks(self.models(), banks, indices, masks, 2, Guard())
                self.assertEqual(logits["adapt"].shape, (3, 1))
                self.assertTrue((logits["adapt"] > logits["frozen"]).all())
                with self.assertRaisesRegex(ValueError, "weights/protocol"):
                    cache.read_half(plan, root, self.models, "assessment", 0, rows, Guard(), "changed-weights")

    def test_missing_pts_shared_by_arms_masks_whole_flank_but_central_gap_stops(self):
        Decoder.missing = {1250}
        with patch.object(cache, "SequentialWindows", Decoder):
            features, usable, failures, _ = cache.bank_chunk(self.models(), None, [250, 1250, 2250], 5000,
                self.config(), {"frame_batch_size": 8}, Guard())
        self.assertEqual(usable.tolist(), [True, False, True])
        self.assertEqual(failures[0]["key"], 1250)
        self.assertTrue(all(not features[arm][1].any() for arm in cache.ARMS))
        slots = torch.ones(33, dtype=torch.bool)
        slots[0] = False
        slots[2] = False
        indices = torch.arange(1, 33)[None]
        mask = cache.window_masks(slots, indices)
        self.assertTrue(mask[0, :8].all())
        self.assertFalse(mask[0, 8:].any())
        slots[12] = False
        with self.assertRaisesRegex(DecodeError, "no windows"):
            cache.window_masks(slots, indices)

    def test_score_checkpoints_validate_order_and_bank_hashes(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            path = root / "bank.pt"
            path.write_bytes(b"fixture")
            rows = [self.row(21000, 0)]
            saved = {"identity": "fixture", "split": "assessment", "half_index": 0, "video": "a",
                "rows_sha256": experiment.pilot.identity(rows), "logits": {arm: torch.zeros(1, 1) for arm in cache.ARMS},
                "banks": [{"path": path.relative_to(ROOT).as_posix(), "sha256": experiment.runner.digest(path)}]}
            experiment.validate_scores(saved, "fixture", "assessment", 0, rows)
            with self.assertRaisesRegex(ValueError, "identity/order"):
                experiment.validate_scores(saved, "fixture", "assessment", 0, [{**rows[0], "start_ms": 22000}])
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "bank changed"):
                experiment.validate_scores(saved, "fixture", "assessment", 0, rows)

    def test_calibration_transfer_thresholds_do_not_use_assessment_scores_and_json_order_is_explicit(self):
        groups, truth = {}, {}
        for split, count in (("calibration", 2), ("assessment", 6)):
            # Deliberately nonlexical order to catch accidental sorting of JSON keys.
            videos = [f"v-{count - i}" for i in range(count)]
            groups[split] = {v: [{"video_path": v, "match_id": v, "start_ms": i * 1000, "end_ms": i * 1000 + 8000} for i in range(9)] for v in videos}
            truth[split] = {v: [8000] for v in videos}
        plan = {"validation_rows": groups, "half_order": {s: list(g) for s, g in groups.items()}, "truth": truth, "deltas": [.5, 1., 1.5, 2., 2.5]}
        pattern = torch.tensor([-3., -3., -2., 0., 3., 0., -2., -3., -3.])[:, None]
        scores = {s: {arm: pattern.repeat(len(g), 1) for arm in cache.ARMS} for s, g in groups.items()}
        sound = {"scores": torch.zeros(54, 1), "usable": torch.zeros(54, dtype=torch.bool)}
        reference = experiment.evaluate(plan, scores, sound)
        changed = deepcopy(scores)
        changed["assessment"] = {arm: torch.flip(value, dims=[0]) / 2 for arm, value in changed["assessment"].items()}
        # Equivalent to a saved/reloaded sorted JSON object, retaining explicit half_order.
        plan["validation_rows"] = {s: dict(sorted(g.items())) for s, g in groups.items()}
        candidate = experiment.evaluate(plan, changed, sound)
        for arm in cache.ARMS:
            for policy in reference[arm]["calibration_transfer"]:
                self.assertEqual(reference[arm]["calibration_transfer"][policy]["threshold"], candidate[arm]["calibration_transfer"][policy]["threshold"])

    def test_prepare_cli_never_calls_cuda_or_inference_or_creates_budget(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            for path in (root / "runs/sai-goal-test", root / "pilot"):
                path.mkdir(parents=True)
            with ExitStack() as stack:
                stack.enter_context(patch.object(experiment, "ROOT", root))
                stack.enter_context(patch.object(experiment, "WORK", root / "work"))
                stack.enter_context(patch.object(experiment.pilot, "WORK", root / "pilot"))
                stack.enter_context(patch.object(experiment, "prepare", return_value=(None, {"fixture": True})))
                stack.enter_context(patch.object(experiment, "make_models", side_effect=AssertionError("No inference")))
                stack.enter_context(patch.object(torch.cuda, "is_available", side_effect=AssertionError("No CUDA")))
                stack.enter_context(patch.object(experiment.runner, "Budget", side_effect=AssertionError("No budget")))
                stack.enter_context(patch.object(sys, "argv", ["full", "--prepare"]))
                experiment.main()
            self.assertTrue((root / "work/plan.json").exists())
            self.assertFalse((root / "work/budget-ledger.json").exists())


if __name__ == "__main__":
    unittest.main()
