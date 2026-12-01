"""Meaningful CPU checks of H09 suppression, control parity and heldout isolation."""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_sai_goal_postprocessing as experiment
from video_event_highlights.inference.temporal_suppression import suppress


class Guard:
    def check(self, **kwargs):
        pass
    def cache_write(self, path, value):
        experiment.runner.atomic_bytes(path, experiment.runner.tensor_bytes(value))


class PostprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        experiment.runner.torch = torch
        cls.scratch = ROOT / ".cache/test-goal-postprocessing"
        cls.scratch.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def grouped(self):
        return {name: [{"start_ms": i * 1000, "end_ms": i * 1000 + 8000, "match_id": name}
            for i in range(12)] for name in ("video-b", "video-a")}

    def control(self):
        return {"smooth_radius": 1, "peak_radius": 0, "radius_ms": 4000, "method": "hard"}

    def test_vector_hard_nms_is_exactly_the_old_recipe_with_ties_boundaries_and_availability(self):
        group = self.grouped()
        # Off-grid final window, deterministic ties, zero scores and unavailable slots.
        for rows in group.values():
            rows[-1] = {**rows[-1], "start_ms": 10750, "end_ms": 18750}
        for seed in range(4):
            scores = np.random.default_rng(seed).integers(0, 4, (24, 1)) / 4
            for available in (None, np.ones((24, 1), dtype=bool), (np.arange(24) % 5 != 0)[:, None]):
                expected = experiment.audio.candidates(group, scores, available)
                actual = experiment.candidates(group, scores, self.control(), available)
                key = lambda row: (row["video"], row["timestamp_ms"])
                self.assertEqual(sorted(actual, key=key), sorted(expected, key=key))
        # Equality at radius is retained, not accidentally suppressed.
        self.assertEqual(suppress([0, 4000, 8000], [.9, .8, .7]), [(0, .9), (1, .8), (2, .7)])

    def test_linear_soft_reselects_decayed_scores_uses_radius_not_full_width_and_does_not_mutate(self):
        values = np.array([.9, .8, .7])
        original = values.copy()
        actual = suppress([0, 1000, 5000], values, 4000, "linear_soft")
        self.assertEqual([i for i, _ in actual], [0, 2, 1])
        np.testing.assert_allclose([s for _, s in actual], [.9, .7, .2], rtol=0, atol=1e-15)
        np.testing.assert_array_equal(values, original)
        self.assertEqual(suppress([0, 1000], [0, 0], 4000, "linear_soft"), [])
        self.assertEqual([i for i, _ in suppress([0, 1000], [.8, .8], 4000, "linear_soft")], [0, 1])

    def test_soft_retains_a_nearby_second_event_and_diagnostics_distinguish_duplicate_from_background(self):
        times, scores = [1000, 2500], [.9, .8]
        self.assertEqual(len(suppress(times, scores, 4000, "hard")), 1)
        soft = suppress(times, scores, 4000, "linear_soft")
        self.assertEqual(len(soft), 2)
        predictions = [{"video": "a", "timestamp_ms": times[i], "score": score} for i, score in soft]
        self.assertEqual(experiment.audio.evaluate(predictions, {"a": times}, .1), {"tp": 2, "fp": 0, "fn": 0})
        diagnostic = experiment.diagnostic([
            {"video": "a", "timestamp_ms": 1000, "score": .9},
            {"video": "a", "timestamp_ms": 1500, "score": .8},
            {"video": "a", "timestamp_ms": 20000, "score": .7}], {"a": [1000]}, .1)
        self.assertEqual(diagnostic["near_reference_duplicate_fp"], 1)
        self.assertEqual(diagnostic["other_fp"], 1)

    def test_suppression_rejects_bad_order_nonfinite_and_negative_probabilities(self):
        for times, scores, radius in (([1, 0], [.5, .6], 4), ([0, 0], [.5, .6], 4),
            ([0], [float("nan")], 4), ([0], [-.2], 4), ([0], [.5], 0)):
            with self.assertRaises(ValueError):
                suppress(times, scores, radius)

    def plan(self):
        grouped = {f"m{i}": [{"start_ms": j * 1000, "end_ms": j * 1000 + 8000, "match_id": f"m{i}"}
            for j in range(9)] for i in range(6)}
        return {"grouped": grouped, "half_order": list(grouped), "truth": {v: [8000] for v in grouped},
                "deltas": [1, 2, 3, 4, 5]}

    def test_lomo_fit_excludes_the_heldout_match_and_fixed_fusion_weights_are_preserved(self):
        plan = self.plan()
        group = plan["grouped"]
        scores = np.tile(np.array([.01, .01, .1, .3, .9, .3, .1, .01, .01])[:, None], (6, 1))
        original = experiment.candidates(group, scores, self.control())
        changed = [{**row, "score": row["score"] / 10} if row["video"] == "m0" else row for row in original]
        weights = dict.fromkeys(group, .25)
        baseline = experiment.evaluate_mode(plan, {.25: original}, weights)
        candidate = experiment.evaluate_mode(plan, {.25: changed}, weights)
        for policy in baseline["totals"]:
            self.assertEqual(baseline["folds"]["m0"][policy]["threshold"], candidate["folds"]["m0"][policy]["threshold"])
        expected = experiment.audio.baseline.comparison({"extra_grouped": group, "extra_truth": {"Goal": plan["truth"]},
            "deltas": plan["deltas"]}, {"video_only": original})["video_only"]
        experiment.validate_control(baseline, expected)
        broken = deepcopy(expected)
        broken["totals"]["max_f1"]["fp"] += 1
        with self.assertRaisesRegex(ValueError, "baseline"):
            experiment.validate_control(baseline, broken)

    def test_case_resume_loads_completed_results_without_regenerating_candidates_and_rejects_identity(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            plan = self.plan()
            plan["budget"] = {"variants": {"control": self.control()}}
            sound = {"scores": torch.tensor(np.tile(np.array([.01, .01, .1, .3, .9, .3, .1, .01, .01])[:, None], (6, 1))),
                "usable": torch.ones(54, dtype=torch.bool)}
            old = experiment.audio.candidates(plan["grouped"], sound["scores"].numpy())
            plan["audio_reference"] = experiment.audio.baseline.comparison({"extra_grouped": plan["grouped"],
                "extra_truth": {"Goal": plan["truth"]}, "deltas": plan["deltas"]}, {"audio_only": old})["audio_only"]
            with patch.object(experiment, "WORK", root):
                expected = experiment.run_case(plan, "audio-only", "control", sound, Guard(), "fixture")
                with patch.object(experiment, "candidates", side_effect=AssertionError("No recompute")):
                    self.assertEqual(experiment.run_case(plan, "audio-only", "control", sound, Guard(), "fixture"), expected)
                with self.assertRaisesRegex(ValueError, "identity"):
                    experiment.run_case(plan, "audio-only", "control", sound, Guard(), "other")

    def test_variants_change_one_component_and_prepare_never_executes_sweep_or_cuda(self):
        budget = experiment.runner.read_json(experiment.BUDGET)
        for name, variant in budget["variants"].items():
            differences = sum(value != budget["variants"]["control"][key] for key, value in variant.items())
            self.assertEqual(differences, 0 if name == "control" else 1)
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            for work in (root / "runs/sai-goal-test", root / "audio"):
                work.mkdir(parents=True)
            with ExitStack() as stack:
                stack.enter_context(patch.object(experiment, "ROOT", root))
                stack.enter_context(patch.object(experiment, "WORK", root / "work"))
                stack.enter_context(patch.object(experiment.audio, "WORK", root / "audio"))
                stack.enter_context(patch.object(experiment, "prepare", return_value={"fixture": True}))
                stack.enter_context(patch.object(experiment, "run_case", side_effect=AssertionError("No sweep")))
                stack.enter_context(patch.object(torch.cuda, "is_available", side_effect=AssertionError("No CUDA")))
                stack.enter_context(patch.object(experiment.runner, "Budget", side_effect=AssertionError("No budget")))
                stack.enter_context(patch.object(sys, "argv", ["h09", "--prepare"]))
                experiment.main()
            self.assertTrue((root / "work/plan.json").exists())
            self.assertFalse((root / "work/budget-ledger.json").exists())


if __name__ == "__main__":
    unittest.main()
