"""CPU integration checks for resumable paired suffix quality training."""
from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_sai_backbone_quality_pilot as pilot


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.prefix = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4))
        self.layer4 = nn.Linear(4, 512)

    def forward(self, value):
        return self.layer4(self.prefix(value))


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(512, 4), nn.GELU(), nn.Dropout(.25), nn.Linear(4, 1))

    def forward(self, value, padded):
        valid = (~padded).unsqueeze(-1)
        return self.net((value * valid).sum(1) / valid.sum(1))


class Guard:
    def check(self, **kwargs):
        pass


class QualityPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        pilot.runner.torch = torch
        cls.scratch = ROOT / ".cache/test-backbone-quality-pilot"
        cls.scratch.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def model_fixture(self, plan, family, adapt):
        torch.manual_seed(plan["budget"]["seed"])
        body = Body()
        parameters = pilot.probe.isolated.configure(body, "resnet18", adapt)
        head = Head()
        optimizer = torch.optim.Adam([{"params": head.parameters(), "lr": .001},
                                       {"params": parameters, "lr": .0001}])
        return head, body, body.layer4, optimizer, body

    def plan(self, epochs=2):
        def rows(split, count):
            return [{"target": i % 2, "window": {"match_id": split, "index": i}} for i in range(count)]
        return {"budget": {"seed": 42, "max_epochs": epochs, "accumulation_steps": 2,
            "evaluation_checkpoint_windows": 2, "artifact_cap_bytes": 128 * 2**20},
            "samples": {"train": rows("train", 5), "calibration": rows("cal", 4), "assessment": rows("assessment", 4)}}

    def decode_fixture(self, prepared, record, family):
        value = torch.arange(12, dtype=torch.float32).reshape(4, 3) / 20 + record["row"]["index"] / 10
        return [(0, 2, value[:2]), (2, 4, value[2:])], torch.tensor([False] * 4 + [True]), []

    def assert_tree_equal(self, a, b):
        if isinstance(a, torch.Tensor):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                self.assert_tree_equal(a[key], b[key])
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assert_tree_equal(x, y)
        else:
            self.assertEqual(a, b)

    def test_resume_after_saved_step_or_partial_group_matches_uninterrupted_with_dropout(self):
        for adapt in (False, True):
            for partial in (False, True):
                with self.subTest(adapt=adapt, partial=partial), tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
                    work = Path(temporary)
                    complete, resumed = work / "complete", work / "resumed"
                    complete.mkdir()
                    resumed.mkdir()
                    plan = self.plan()
                    with patch.object(pilot, "WORK", work), patch.object(pilot, "models", side_effect=self.model_fixture), patch.object(pilot.probe, "decode_jobs", side_effect=self.decode_fixture):
                        expected = pilot.fit_case(None, plan, "resnet18", adapt, Guard(), complete, "fixture")
                        class Pause:
                            checks_in_group = 0
                            def check(inner, boundary=False):
                                path = resumed / "last.pt"
                                if path.exists():
                                    state = pilot.runner.load_tensor(path)
                                    if state["phase"] == "train" and state["epoch"] == 1 and state["cursor"] == 2:
                                        if not partial and boundary:
                                            raise pilot.runner.StopRun("fixture saved boundary")
                                        if partial and not boundary:
                                            inner.checks_in_group += 1
                                            if inner.checks_in_group == 2:
                                                raise pilot.runner.StopRun("fixture partially accumulated group")
                        with self.assertRaises(pilot.runner.StopRun):
                            pilot.fit_case(None, plan, "resnet18", adapt, Pause(), resumed, "fixture")
                        stopped = pilot.runner.load_tensor(resumed / "last.pt")
                        self.assertEqual((stopped["phase"], stopped["epoch"], stopped["cursor"]), ("train", 1, 2))
                        actual = pilot.fit_case(None, plan, "resnet18", adapt, Guard(), resumed, "fixture")
                    expected_state = pilot.runner.load_tensor(complete / "last.pt")
                    actual_state = pilot.runner.load_tensor(resumed / "last.pt")
                    for key in ("weights", "optimizer", "history", "calibration_logits", "assessment_logits", "rng", "best_epoch"):
                        self.assert_tree_equal(expected_state[key], actual_state[key])
                    self.assertEqual(expected["results"], actual["results"])
                    self.assertTrue(actual["bn_buffers_unchanged"])
                    if not adapt:
                        self.assertFalse(actual["selected_suffix_changed"])

    def test_resume_during_evaluation_preserves_scores_without_repeating_committed_rows(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            folder = Path(temporary)
            calls = []
            def decode(*args):
                calls.append(args[1]["row"]["index"])
                return self.decode_fixture(*args)
            class Pause:
                def check(inner, boundary=False):
                    path = folder / "last.pt"
                    if path.exists():
                        state = pilot.runner.load_tensor(path)
                        if state["phase"] == "initial_calibration" and state["cursor"] == 2:
                            raise pilot.runner.StopRun("evaluation boundary")
            with patch.object(pilot, "WORK", folder), patch.object(pilot, "models", side_effect=self.model_fixture), patch.object(pilot.probe, "decode_jobs", side_effect=decode):
                with self.assertRaises(pilot.runner.StopRun):
                    pilot.fit_case(None, self.plan(), "resnet18", True, Pause(), folder, "fixture")
                self.assertEqual(calls, [0, 1])
                result = pilot.fit_case(None, self.plan(), "resnet18", True, Guard(), folder, "fixture")
                self.assertEqual(calls[:4], [0, 1, 2, 3])
                self.assertEqual(result["outcome"], "complete")

    def test_epoch_zero_remains_eligible_and_assessment_cannot_select_weights(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            folder = Path(temporary)
            plan = self.plan(epochs=1)
            # Perfect initial calibration, deliberately wrong after the only train epoch.
            def predict(head, jobs, mask, dim, embed):
                state = pilot.runner.load_tensor(folder / "last.pt")
                index = len(state["eval_logits"]) + calls[0]
                calls[0] = (calls[0] + 1) % 2
                label = index % 2
                sign = 1 if state["phase"] in ("initial_calibration", "final_calibration") else -1
                return sign * (10. if label else -10.)
            calls = [0]
            with patch.object(pilot, "WORK", folder), patch.object(pilot, "models", side_effect=self.model_fixture), patch.object(pilot.probe, "decode_jobs", side_effect=self.decode_fixture), patch.object(pilot, "predict_window", side_effect=predict):
                result = pilot.fit_case(None, plan, "resnet18", True, Guard(), folder, "fixture")
            self.assertEqual(result["best_epoch"], 0)
            self.assertFalse(result["selected_suffix_changed"])
            self.assertGreater(result["history"][0]["calibration_bce"], result["initial_calibration_bce"])

    def test_checkpoint_identity_and_disk_cap_fail_without_overwriting_committed_state(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            folder = Path(temporary)
            with patch.object(pilot, "WORK", folder), patch.object(pilot, "models", side_effect=self.model_fixture), patch.object(pilot.probe, "decode_jobs", side_effect=self.decode_fixture):
                pilot.fit_case(None, self.plan(1), "resnet18", True, Guard(), folder, "fixture")
                digest = pilot.runner.digest(folder / "last.pt")
                with self.assertRaisesRegex(ValueError, "identity"):
                    pilot.fit_case(None, self.plan(1), "resnet18", True, Guard(), folder, "wrong")
                with self.assertRaisesRegex(pilot.runner.StopRun, "artifact cap"):
                    pilot.write_weights(folder / "last.pt", {"replacement": True}, {"artifact_cap_bytes": 1})
                self.assertEqual(pilot.runner.digest(folder / "last.pt"), digest)

    def test_prepare_cli_never_enters_cuda_models_or_budget(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            work = root / "work"
            for path in (root / "runs/sai-goal-test", root / "full", root / "isolated", root / "probe"):
                path.mkdir(parents=True)
            with ExitStack() as stack:
                for target, name, value in ((pilot, "ROOT", root), (pilot, "WORK", work),
                    (pilot.probe.isolated.previous, "WORK", root / "full"),
                    (pilot.probe.isolated, "WORK", root / "isolated"), (pilot.probe, "WORK", root / "probe")):
                    stack.enter_context(patch.object(target, name, value))
                stack.enter_context(patch.object(pilot, "prepare", return_value=(None, {"fixture": True})))
                stack.enter_context(patch.object(pilot, "models", side_effect=AssertionError("No GPU training")))
                stack.enter_context(patch.object(torch.cuda, "is_available", side_effect=AssertionError("No CUDA")))
                stack.enter_context(patch.object(pilot.runner, "Budget", side_effect=AssertionError("No runtime ledger")))
                stack.enter_context(patch.object(sys, "argv", ["pilot", "--prepare"]))
                pilot.main()
            self.assertTrue((work / "plan.json").exists())
            self.assertFalse((work / "budget-ledger.json").exists())


if __name__ == "__main__":
    unittest.main()
