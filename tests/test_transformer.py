"""Temporal head padding and gradient behaviour, without quality claims."""
import unittest
import torch
from video_event_highlights.models.temporal_transformer import TemporalTransformer


class TransformerTests(unittest.TestCase):
    def test_padding_exclusion_and_train_gradients(self):
        torch.manual_seed(42)
        model=TemporalTransformer(input_dim=8,hidden_dim=8,heads=2,layers=1,max_frames=4)
        x=torch.randn(2,4,8); mask=torch.tensor([[False,False,True,True],[False]*4])
        model.eval()
        with torch.no_grad():
            first=model(x,mask); changed=x.clone(); changed[0,2:]=10000
            second=model(changed,mask)
        self.assertTrue(torch.allclose(first,second,atol=1e-6))
        self.assertEqual(first.shape,(2,4))
        model.train(); model(x,mask).sum().backward()
        self.assertIsNotNone(model.position.grad)
        self.assertIsNotNone(model.project.weight.grad)
        with self.assertRaises(ValueError): model(x,torch.ones_like(mask))

    def test_temporal_order_and_state_restore(self):
        torch.manual_seed(42)
        model=TemporalTransformer(input_dim=8,hidden_dim=8,heads=2,layers=1,max_frames=4)
        model.eval()
        x=torch.randn(2,4,8); mask=torch.zeros(2,4,dtype=torch.bool)
        with torch.no_grad():
            scores=model(x,mask)
            reversed_scores=model(x.flip(1),mask)
            restored=TemporalTransformer(input_dim=8,hidden_dim=8,heads=2,layers=1,max_frames=4)
            restored.load_state_dict(model.state_dict()); restored.eval()
            self.assertTrue(torch.equal(scores,restored(x,mask)))
            self.assertFalse(torch.allclose(scores,reversed_scores,atol=1e-7,rtol=0))
        with self.assertRaises(ValueError): model(torch.randn(2,5,8),torch.zeros(2,5,dtype=torch.bool))
