"""Small temporal head for cached ResNet frame features; quality pilot is SAI-18."""

import torch
from torch import nn


class TemporalTransformer(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=128, heads=4, layers=2, max_frames=16, outputs=4):
        super().__init__()
        self.project=nn.Linear(input_dim,hidden_dim)
        self.position=nn.Parameter(torch.zeros(1,max_frames,hidden_dim))
        nn.init.normal_(self.position,std=.02)
        layer=nn.TransformerEncoderLayer(hidden_dim,heads,dim_feedforward=hidden_dim*2,
                                         dropout=.1,batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        self.classifier=nn.Linear(hidden_dim,outputs)

    def forward(self,features,padded):
        if features.ndim!=3 or padded.shape!=features.shape[:2] or features.shape[1]>self.position.shape[1] or padded.all(1).any():
            raise ValueError("Invalid temporal features or padding mask")
        x=self.project(features)+self.position[:,:features.shape[1]]
        x=self.encoder(x,src_key_padding_mask=padded)
        valid=(~padded).unsqueeze(-1).to(x.dtype)
        return self.classifier((x*valid).sum(1)/valid.sum(1))
