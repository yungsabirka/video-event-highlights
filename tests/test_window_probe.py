"""Streaming VJP equivalence to full-graph mean loss and manual-only preparation."""
from copy import deepcopy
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
import run_sai_window_probe as probe
from video_event_highlights.training.streamed_window import streamed_window


class Head(nn.Module):
    def __init__(self, dim=2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, 3), nn.GELU(), nn.Linear(3, 1))
    def forward(self, x, padded):
        valid = (~padded).unsqueeze(-1)
        return self.net((x * valid).sum(1) / valid.sum(1))


class WindowProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        probe.runner.torch = torch
        cls.scratch = ROOT / ".cache/test-window-probe"
        cls.scratch.mkdir(parents=True, exist_ok=True)
    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_streamed_gradients_and_adam_match_full_graph_for_frozen_and_adapt_accumulation(self):
        for adapt in (False, True):
            for accumulation in (1, 3, 16):
                torch.manual_seed(42)
                body = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2)).eval().requires_grad_(False)
                body[-1].requires_grad_(adapt)
                head = Head()
                other_body, other_head = deepcopy(body), deepcopy(head)
                parameters = [*head.parameters(), *[p for p in body.parameters() if p.requires_grad]]
                other_parameters = [*other_head.parameters(), *[p for p in other_body.parameters() if p.requires_grad]]
                optimizer, other_optimizer = torch.optim.Adam(parameters, lr=.001), torch.optim.Adam(other_parameters, lr=.001)
                rows = [torch.randn(5, 3) for _ in range(accumulation)]
                mask = torch.tensor([False] * 5 + [True])
                for i, x in enumerate(rows):
                    features = torch.cat((body(x), torch.zeros(1, 2)))
                    loss = nn.functional.binary_cross_entropy_with_logits(head(features[None], mask[None]), torch.tensor([[float(i % 2)]]))
                    (loss / accumulation).backward()
                    streamed_window(other_head, [(0, 2, x[:2]), (2, 5, x[2:])], mask, i % 2, 2,
                                    other_body, adapt, 1 / accumulation)
                for a, b in zip(parameters, other_parameters):
                    torch.testing.assert_close(a.grad, b.grad, atol=1e-7, rtol=1e-5)
                optimizer.step()
                other_optimizer.step()
                for a, b in zip(parameters, other_parameters):
                    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
                self.assertIsNone(other_body[0].weight.grad)

    def test_streaming_recomputes_chunks_only_when_adapting_and_keeps_masks(self):
        x = torch.randn(2, 2)
        for adapt, expected_calls in ((False, 1), (True, 2)):
            calls = []
            weight = nn.Parameter(torch.ones(2, 2), requires_grad=adapt)
            def embed(value):
                calls.append(torch.is_grad_enabled())
                return value @ weight
            _, warnings = streamed_window(Head(), [(1, 3, x)], torch.tensor([True, False, False, True]), 1, 2, embed, adapt)
            self.assertEqual(len(calls), expected_calls)
            self.assertFalse(calls[0])
            if adapt:
                self.assertTrue(calls[1])
                self.assertIsNotNone(weight.grad)
            self.assertEqual(warnings, [])

    def test_nonfinite_features_and_invalid_scale_fail(self):
        with self.assertRaisesRegex(ValueError, "scale"):
            streamed_window(Head(), [], torch.zeros(1, dtype=torch.bool), 0, 2, None, False, 0)
        with self.assertRaisesRegex(ValueError, "embedding"):
            streamed_window(Head(), [(0, 1, None)], torch.zeros(1, dtype=torch.bool), 0, 2,
                            lambda _: torch.full((1, 2), float("nan")), True)

    def test_cpu_case_performs_true_sixteen_window_accumulation_and_saves_no_weights(self):
        class Backbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer4 = nn.Linear(3, 512)
            def forward(self, x):
                return self.layer4(x)
        class Guard:
            def check(self, **kwargs):
                pass
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            folder = Path(temporary)
            path = folder / "head.pt"
            probe.runner.atomic_bytes(path, probe.runner.tensor_bytes({"identity": "fixture", "model": Head(512).state_dict()}))
            plan = {"budget": {"seed": 42, "head_lr": .0001, "suffix_lr": .00001, "warmup_steps": 1, "measured_steps": 2},
                "rows": [{"target": i % 2} for i in range(16)], "heads": {"resnet18": {
                    "name": "resnet-pooling", "path": path.relative_to(ROOT).as_posix(), "identity": "fixture", "sha256": probe.runner.digest(path)}}}
            def decode(*args):
                return [(0, 16, torch.randn(16, 3)), (16, 32, torch.randn(16, 3))], torch.zeros(32, dtype=torch.bool), []
            with (
                patch.object(probe.isolated.previous.cache, "make_extractor", return_value=SimpleNamespace(backbone=Backbone())),
                patch.object(probe.isolated.previous.pilot.base, "make_head", side_effect=lambda _: Head(512)),
                patch.object(probe, "decode_jobs", side_effect=decode) as decoder,
                patch.object(nn.Module, "cuda", lambda x: x), patch.object(torch.Tensor, "cuda", lambda x: x),
                patch.object(torch.cuda, "synchronize"), patch.object(torch.cuda, "reset_peak_memory_stats"),
                patch.object(torch.cuda, "max_memory_allocated", return_value=0), patch.object(torch.cuda, "max_memory_reserved", return_value=0),
            ):
                result = probe.case(None, plan, "resnet18", True, 16, Guard())
            self.assertEqual(decoder.call_count, 48)
            self.assertEqual(result["effective_batch"], 16)
            self.assertEqual(len(result["steps"]), 2)
            self.assertTrue(result["bn_buffers_unchanged"])
            self.assertFalse(result["production_weights_saved"])

    def test_prepare_mode_never_enters_cuda_or_training(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as temporary:
            root = Path(temporary)
            isolated = root / "isolated"
            isolated.mkdir()
            (root / "runs/sai-goal-test").mkdir(parents=True)
            with (
                patch.object(probe, "ROOT", root), patch.object(probe, "WORK", root / "work"),
                patch.object(probe.isolated, "WORK", isolated), patch.object(probe, "prepare", return_value=(None, {"fixture": True})),
                patch.object(probe, "case", side_effect=AssertionError("No training")),
                patch.object(torch.cuda, "is_available", side_effect=AssertionError("No CUDA")),
                patch.object(sys, "argv", ["run_sai_window_probe.py", "--prepare"]),
            ):
                probe.main()
            self.assertFalse((root / "work/budget-ledger.json").exists())


if __name__ == "__main__":
    unittest.main()
