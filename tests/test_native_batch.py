"""Batch ordering, SlowFast pathway isolation and frozen eval requirement."""

import unittest
import torch
from torch import nn
from video_event_highlights.features.native_batch import extract_native_batch


class Backbone(nn.Module):
    def forward(self,x):
        if isinstance(x,list):
            fast=x.pop();slow=x.pop()
            return torch.stack([slow.mean((1,2,3,4)),fast.mean((1,2,3,4))],1)
        return x.mean((2,3,4))


class Extractor(nn.Module):
    feature_dim=2
    def __init__(self):
        super().__init__();self.anchor=nn.Parameter(torch.zeros(1),requires_grad=False)
        self.backbone=Backbone();self.eval()
    def forward(self,x):
        batch=[v[None] for v in x] if isinstance(x,list) else x[None]
        return self.backbone(batch)


class NativeBatchTests(unittest.TestCase):
    def test_order_tail_and_pathway_mutation(self):
        for pathway in (False,True):
            model=Extractor()
            inputs=[torch.full((2,4,3,3),float(i)) for i in range(5)]
            if pathway:inputs=[[x[:,:1],x] for x in inputs]
            expected=torch.cat([model(x) for x in inputs])
            actual=torch.cat([extract_native_batch(model,inputs[i:i+2]) for i in range(0,5,2)])
            self.assertTrue(torch.equal(actual,expected))
            if pathway:self.assertTrue(all(len(x)==2 for x in inputs))
    def test_invalid_empty_or_training(self):
        model=Extractor()
        with self.assertRaises(ValueError):extract_native_batch(model,[])
        model.train()
        with self.assertRaises(ValueError):extract_native_batch(model,[torch.ones(2,4,3,3)]*2)
