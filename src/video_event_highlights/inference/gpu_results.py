"""Bounded device-side aggregation with validated block transfers before publish."""

import time
import torch


class DeviceResults:
    def __init__(self, head, schedule, block_size=32, save_embeddings=False):
        if block_size<1:raise ValueError('Positive transfer block size required')
        self.head,self.schedule,self.block_size=head,schedule,block_size
        self.save_embeddings=save_embeddings
        self.partial={};self.features=[];self.scores=[]
        self.rows={};self.embeddings=[]
        self.first_publish_perf_counter=None
        self.head_seconds=self.transfer_seconds=0.
        self.feature_transfers=self.score_transfers=0
        self.peak_staged_features=0

    @torch.inference_mode()
    def push(self,embedding,job):
        _,_,i,j=job
        self.features.append(embedding)
        self.peak_staged_features=max(self.peak_staged_features,len(self.features))
        self.partial.setdefault(i,{})[j]=embedding
        if len(self.partial[i])==4:
            tick=time.perf_counter()
            values=torch.stack([self.partial[i][k] for k in range(4)]).mean(0)
            scores=self.head(values).sigmoid()
            self.scores.append((i,scores))
            del self.partial[i]
            self.head_seconds+=time.perf_counter()-tick
        if len(self.features)>=self.block_size or (self.first_publish_perf_counter is None and self.scores):
            self.flush()

    @torch.inference_mode()
    def flush(self):
        if not self.features:return
        tick=time.perf_counter()
        values=torch.stack(self.features).cpu()
        self.feature_transfers+=1
        if not torch.isfinite(values).all():
            raise ValueError('Nonfinite device features; nothing published from block')
        probabilities=None
        if self.scores:
            probabilities=torch.stack([v for _,v in self.scores]).cpu()
            self.score_transfers+=1
            if not torch.isfinite(probabilities).all():
                raise ValueError('Nonfinite scores; nothing published from block')
        if self.save_embeddings:self.embeddings.extend(values.unbind(0))
        if probabilities is not None:
            for (i,_),scores in zip(self.scores,probabilities.tolist()):
                a,b=self.schedule[i]
                self.rows[i]={'start_ms':a,'end_ms':b,'scores':scores}
            if self.first_publish_perf_counter is None:self.first_publish_perf_counter=time.perf_counter()
        self.features.clear();self.scores.clear()
        self.transfer_seconds+=time.perf_counter()-tick
