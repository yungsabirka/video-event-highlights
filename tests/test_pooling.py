"""Known-case loss/metrics and masked pooling checks."""

import unittest
import torch
from video_event_highlights.models.pooling import temporal_mean
from video_event_highlights.evaluation.windows import window_metrics


class PoolingTests(unittest.TestCase):
    def test_masked_mean_excludes_padding(self):
        x = torch.tensor([[[1., 3.], [3., 5.], [100., 100.]]])
        mask = torch.tensor([[False, False, True]])
        self.assertTrue(torch.equal(temporal_mean(x, mask), torch.tensor([[2., 4.]])))
        with self.assertRaises(ValueError):
            temporal_mean(x, torch.ones_like(mask))

    def test_perfect_and_reversed_ranking(self):
        target = torch.tensor([[1.], [0.]])
        result = window_metrics(target, torch.tensor([[0.9], [0.1]]), ["event"])
        self.assertEqual(result["macro_f1"], 1.)
        self.assertEqual(result["window_map"], 1.)
        reverse = window_metrics(target, torch.tensor([[0.1], [0.9]]), ["event"])
        self.assertEqual(reverse["window_map"], 0.5)
        self.assertEqual(reverse["macro_f1"], 0.)

    def test_multilabel_counts_and_empty_class(self):
        target = torch.tensor([[1., 1., 0.], [0., 1., 0.]])
        scores = torch.tensor([[0.9, 0.8, 0.1], [0.8, 0.2, 0.1]])
        result = window_metrics(target, scores, ["a", "b", "empty"])
        self.assertEqual(result["per_class"]["a"]["fp"], 1)
        self.assertEqual(result["per_class"]["b"]["fn"], 1)
        self.assertIsNone(result["per_class"]["empty"]["ap"])

    def test_bce_zero_logits_known_loss_and_gradient(self):
        x = torch.zeros(2, 4, requires_grad=True)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x, torch.ones_like(x))
        self.assertAlmostEqual(float(loss.detach()), 0.69314718, places=6)
        loss.backward()
        self.assertTrue((x.grad < 0).all())
