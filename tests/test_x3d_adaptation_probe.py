"""CPU checks of suffix-only gradients and scoped determinism policy."""
from pathlib import Path
import sys
import unittest
import warnings

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import run_sai_x3d_adaptation_probe as experiment


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(4, 4) for _ in range(6)])
        self.bn = nn.BatchNorm1d(4)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.bn(x)


class ProbeTests(unittest.TestCase):
    def test_only_selected_suffix_receives_gradients_through_six_clips(self):
        torch.set_num_threads(1)
        model = Toy()
        trainable = experiment.configure(model, True)
        self.assertEqual({id(p) for p in trainable}, {id(p) for p in model.blocks[4].parameters()})
        before = {n: b.clone() for n, b in model.named_buffers()}
        result = experiment.embeddings(model, [torch.ones(4)*i for i in range(6)])
        self.assertEqual(result.shape, (1, 6, 4))
        result.square().sum().backward()
        for name, parameter in model.named_parameters():
            self.assertEqual(parameter.grad is not None, name.startswith('blocks.4.'))
        for name, buffer in model.named_buffers():
            self.assertTrue(torch.equal(buffer, before[name]))
        self.assertFalse(model.training)

    def test_frozen_control_has_no_backbone_gradients(self):
        model = Toy()
        self.assertEqual(experiment.configure(model, False), [])
        head = nn.Linear(4, 4)
        values = experiment.embeddings(model, [torch.ones(4) for _ in range(6)])
        head(values).sum().backward()
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertTrue(all(p.grad is not None for p in head.parameters()))

    def test_backward_warning_scope_restores_prior_flags(self):
        class Loss:
            def backward(self):
                warnings.warn('avg_pool3d_backward_cuda does not have a deterministic implementation')
        before = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
        messages = experiment.backward(Loss(), True)
        self.assertEqual(len(messages), 1)
        self.assertEqual(before, (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()))

    def test_unexpected_backward_warning_is_rejected_and_flags_restored(self):
        class Loss:
            def backward(self):
                warnings.warn('unexpected operation')
        before = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
        with self.assertRaises(RuntimeError):
            experiment.backward(Loss(), True)
        self.assertEqual(before, (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()))
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__': unittest.main()
