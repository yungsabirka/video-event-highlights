"""CPU checks for H08 suffix gradients, frozen BN and manual-only execution."""
from pathlib import Path
import sys
import tempfile
import unittest
import warnings
from unittest.mock import patch
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_sai_backbone_probe as probe


class Backbone(nn.Module):
    def __init__(self, family):
        super().__init__()
        self.family = family
        self.prefix = nn.Linear(3, 3)
        block = nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3))
        if family == "resnet18":
            self.layer4 = block
        else:
            self.blocks = nn.ModuleList([nn.Identity() for _ in range(4)] + [block])
    def forward(self, x):
        if self.family != "resnet18":
            x = x.pop()
        return (self.layer4 if self.family == "resnet18" else self.blocks[4])(self.prefix(x))


class ProbeTests(unittest.TestCase):
    def test_warn_only_is_scoped_to_slowfast_adapt_backward_and_records_pool_warning(self):
        old = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
        try:
            torch.use_deterministic_algorithms(True, warn_only=False)
            class Loss:
                def backward(self):
                    assert torch.are_deterministic_algorithms_enabled()
                    assert torch.is_deterministic_algorithms_warn_only_enabled()
                    warnings.warn("avg_pool3d_backward_cuda does not have a deterministic implementation")
            messages = probe.backward_loss(Loss(), "slowfast_r50", True)
            self.assertEqual(len(messages), 1)
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())
        finally:
            torch.use_deterministic_algorithms(old[0], warn_only=old[1])

    def test_backward_error_restores_mode_and_other_cases_remain_strict(self):
        old = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
        try:
            torch.use_deterministic_algorithms(True, warn_only=False)
            class Failure:
                def backward(self):
                    raise RuntimeError("fixture")
            with self.assertRaisesRegex(RuntimeError, "fixture"):
                probe.backward_loss(Failure(), "slowfast_r50", True)
            self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())
            class Strict:
                def backward(self):
                    assert not torch.is_deterministic_algorithms_warn_only_enabled()
            self.assertEqual(probe.backward_loss(Strict(), "resnet18", True), [])
            self.assertEqual(probe.backward_loss(Strict(), "slowfast_r50", False), [])
        finally:
            torch.use_deterministic_algorithms(old[0], warn_only=old[1])

    def test_unexpected_warning_is_not_silently_accepted(self):
        class Loss:
            def backward(self):
                warnings.warn("another unsupported operation")
        with self.assertRaisesRegex(RuntimeError, "Unexpected backward warning"):
            probe.backward_loss(Loss(), "slowfast_r50", True)

    def test_only_suffix_updates_and_bn_statistics_are_frozen_for_both_families(self):
        for family in probe.FAMILIES:
            torch.manual_seed(42)
            model = Backbone(family)
            trainable = probe.configure(model, family, True)
            prefix = model.prefix.weight.detach().clone()
            buffers = {key: value.clone() for key, value in model.named_buffers()}
            before = trainable[0].detach().clone()
            optimizer = torch.optim.Adam(trainable, lr=.001)
            x = torch.randn(4, 3)
            result = probe.forward(model, family, x if family == "resnet18" else [x, x])
            result.square().sum().backward()
            optimizer.step()
            self.assertFalse(torch.equal(trainable[0], before))
            self.assertTrue(torch.equal(model.prefix.weight, prefix))
            self.assertTrue(all(torch.equal(value, buffers[key]) for key, value in model.named_buffers()))
            self.assertFalse(any(module.training for module in model.modules()))
            self.assertEqual(probe.configure(model, family, False), [])

    def test_slowfast_forward_does_not_mutate_input_pathway_list(self):
        model = Backbone("slowfast_r50").eval()
        x = [torch.randn(4, 3), torch.randn(4, 3)]
        probe.forward(model, "slowfast_r50", x)
        self.assertEqual(len(x), 2)

    def test_prepare_cli_never_enters_cuda_or_probe_and_writes_no_budget(self):
        scratch = ROOT / ".cache/test-backbone-probe"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temporary:
            root = Path(temporary)
            work, previous = root / "work", root / "previous"
            previous.mkdir()
            (root / "runs/sai-goal-test").mkdir(parents=True)
            with (
                patch.object(probe, "ROOT", root), patch.object(probe, "WORK", work),
                patch.object(probe.previous, "WORK", previous), patch.object(probe, "prepare", return_value=(None, {"fixture": True})),
                patch.object(probe, "case", side_effect=AssertionError("No GPU work")),
                patch.object(torch.cuda, "is_available", side_effect=AssertionError("No CUDA during preparation")),
                patch.object(sys, "argv", ["run_sai_backbone_probe.py", "--prepare"]),
            ):
                probe.main()
            self.assertTrue((work / "plan.json").exists())
            self.assertFalse((work / "budget-ledger.json").exists())


if __name__ == "__main__":
    unittest.main()
