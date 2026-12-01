"""CPU tests for frozen confirmation metrics, durable chunks and resume."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import run_sai_goal_confirmation as c


class Guard:
    def check(self,boundary=False):pass
    def save(self,path,payload):
        c.runner.atomic_bytes(path,c.runner.tensor_bytes(payload))
        c.runner.atomic_json(c.sidecar(path),{'sha256':c.runner.digest(path)})


class Tiny(nn.Module):
    def __init__(self):super().__init__();self.bias=nn.Parameter(torch.tensor(.7))
    def forward(self,x,mask):
        return torch.stack([self.bias.expand(len(x)),self.bias.expand(len(x))*-10],1)


class TinyAudio(nn.Module):
    def __init__(self):super().__init__();self.bias=nn.Parameter(torch.tensor(.2))
    def forward(self,x,mask):return self.bias.expand(len(x),1)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);c.runner.torch=torch
        cls.temporary_root=ROOT/'.artifacts/test-goal-confirmation-full';cls.temporary_root.mkdir(parents=True,exist_ok=True)

    def test_transfer_threshold_is_never_refit_on_new_truth(self):
        grouped={f'v{i}':[{'match_id':f'm{i}','start_ms':t,'end_ms':t+8000,'duration_ms':16000}
                         for t in (0,8000)] for i in range(6)}
        truth={v:[4000] for v in grouped};values=np.array([[.9],[.2]]*6)
        point={'audio_weight':0.,'thresholds':{'max_1_fp_per_match':.95},'offset_regressor':None,
            'variant':{'method':'hard','peak_radius':0,'smooth_radius':0,'radius_ms':4000}}
        with patch.object(c.audio,'fit',side_effect=AssertionError('No confirmation fitting')):
            reports=c.evaluate_fixed(grouped,truth,values,values,np.ones((12,1),dtype=bool),np.zeros((12,1)),{'modes':{'video_only':point}},[1.,2.,3.,4.,5.])
        result=reports['video_only']['policies']['max_1_fp_per_match']
        self.assertEqual((result['threshold'],result['tp'],result['fn']),(.95,0,6))

    def test_chunk_sha_and_identity_fail_closed_and_incomplete_publication_recomputes(self):
        with tempfile.TemporaryDirectory(dir=self.temporary_root) as tmp:
            root=Path(tmp).resolve();assert root.is_relative_to(self.temporary_root.resolve());path=root/'x.pt'
            Guard().save(path,{'identity':'a','scores':torch.ones(1,1)})
            self.assertIsNotNone(c.existing(path,'a'))
            with self.assertRaises(ValueError):c.existing(path,'b')
            c.sidecar(path).unlink();self.assertIsNone(c.existing(path,'a'))
            Guard().save(path,{'identity':'a','scores':torch.ones(1,1)})
            path.write_bytes(path.read_bytes()+b'corruption')
            with self.assertRaises(ValueError):c.existing(path,'a')

    def test_embedding_chunk_resume_reuses_saved_bank(self):
        rows=[{'video_path':'v','duration_ms':90000,'start_ms':t,'end_ms':t+8000} for t in range(20000,30000,1000)]
        plan={'dataset_root':'unused','budget':{'bank_chunk_size':64}}
        def extract(model,family,source,keys,*args):return torch.ones(len(keys),512),torch.ones(len(keys),dtype=torch.bool)
        with tempfile.TemporaryDirectory(dir=self.temporary_root) as tmp:
            root=Path(tmp).resolve();assert root.is_relative_to(self.temporary_root.resolve())
            class Pause(Guard):
                def check(self,boundary=False):
                    if boundary and any(root.rglob('*.pt')):raise c.runner.StopRun('pause after saved chunk')
            with patch.object(c,'WORK',root),patch.object(c.probe.bank_source,'check_source',return_value=Path('v')), \
                 patch.object(c.probe,'make_extractor',return_value=object()) as factory,patch.object(c,'extract_bank',side_effect=extract) as calls, \
                 patch.object(torch.cuda,'empty_cache'):
                with self.assertRaises(c.runner.StopRun):c.half_features({},plan,rows,'resnet18',0,Pause(),'run')
                self.assertEqual(calls.call_count,1)
                x,mask=c.half_features({},plan,rows,'resnet18',0,Guard(),'run')
                completed=calls.call_count
                y,other=c.half_features({},plan,rows,'resnet18',0,Guard(),'run')
                self.assertEqual(calls.call_count,completed);self.assertEqual(factory.call_count,2)
                torch.testing.assert_close(x,y,atol=0,rtol=0);self.assertTrue(torch.equal(mask,other))
        self.assertFalse(torch.cuda.is_initialized())

    def test_shared_head_scores_resume_and_only_goal_column_is_saved(self):
        freeze={'candidates':{lane:{'model':'x3d','lane':lane} for lane in ('binary','joint_goal')}}
        plan={'budget':{'head_batch_size':2}};features=torch.zeros(5,6,2048);mask=torch.zeros(5,6,dtype=torch.bool)
        with tempfile.TemporaryDirectory(dir=self.temporary_root) as tmp:
            root=Path(tmp).resolve();assert root.is_relative_to(self.temporary_root.resolve())
            with patch.object(c,'WORK',root),patch.object(c.frozen,'load_head',side_effect=lambda x:Tiny()) as load:
                c.half_heads(freeze,plan,features,mask,'x3d_s',0,Guard(),'run',device='cpu')
                self.assertEqual(load.call_count,2);self.assertTrue(c.half_done(freeze,'x3d_s',0,'run'))
                c.half_heads(freeze,plan,features,mask,'x3d_s',0,Guard(),'run',device='cpu');self.assertEqual(load.call_count,2)
                value=c.runner.load_tensor(root/'cache/scores/joint_goal/half-00.pt')['scores']
                torch.testing.assert_close(value,torch.full((5,1),float(torch.tensor(.7).sigmoid())))
        self.assertFalse(torch.cuda.is_initialized())

    def test_partial_flank_is_masked_as_whole_but_central_failure_stops(self):
        bank=torch.arange(8*4,dtype=torch.float32).reshape(8,4);usable=torch.ones(8,dtype=torch.bool)
        indices=torch.tensor([[1,2,3,4,5,6]])
        usable[1]=False
        features,mask=c.assemble(bank,usable,indices,'x3d_s')
        self.assertTrue(mask[0,0]);self.assertEqual(int(features[0,0].count_nonzero()),0)
        usable[3]=False
        with self.assertRaises(ValueError):c.assemble(bank,usable,indices,'x3d_s')

    def test_known_decode_gap_is_isolated_without_changing_key_order(self):
        def extract(model,family,source,keys,*args):
            if len(keys)>1 or keys[0]==2:raise c.probe.bank_source.DecodeError('No frame within requested timestamp tolerance')
            return torch.ones(1,512)*keys[0],torch.ones(1,dtype=torch.bool)
        with patch.object(c.probe,'crop_bank',side_effect=extract):
            features,usable=c.extract_bank(None,'resnet18',Path('v'),[1,2,3],9000,{}, {},Guard())
        self.assertEqual(usable.tolist(),[True,False,True]);self.assertEqual(features[:,0].tolist(),[1,0,3])

    def test_audio_chunk_resume_keeps_unavailable_mask_without_loading_model_again(self):
        rows=[{'video_path':'v','start_ms':i*1000,'end_ms':i*1000+8000} for i in range(5)]
        def extract(path,part,mel,guard):
            return torch.zeros(len(part),40,200,dtype=torch.uint8),torch.tensor([r['start_ms']%2000==0 for r in part])
        with tempfile.TemporaryDirectory(dir=self.temporary_root) as tmp:
            root=Path(tmp).resolve();assert root.is_relative_to(self.temporary_root.resolve())
            weights=root/'audio.pt';c.runner.atomic_bytes(weights,c.runner.tensor_bytes({'model':TinyAudio().state_dict()}))
            freeze={'audio':{'path':weights.relative_to(ROOT).as_posix()}}
            plan={'budget':{'audio_chunk_windows':2,'head_batch_size':2},'dataset_root':'unused'}
            with patch.object(c,'WORK',root),patch.object(c.audio,'GoalAudio',side_effect=TinyAudio) as factory,patch.object(c.audio,'extract',side_effect=extract) as decode:
                values,ok=c.half_audio(freeze,plan,rows,0,Guard(),'run',device='cpu')
                self.assertEqual(decode.call_count,3);self.assertEqual(factory.call_count,1)
                other,available=c.half_audio(freeze,plan,rows,0,Guard(),'run',device='cpu')
                self.assertEqual(decode.call_count,3);self.assertEqual(factory.call_count,1)
                self.assertEqual(ok.tolist(),[True,False,True,False,True]);self.assertEqual(float(values[1]),0)
                torch.testing.assert_close(values,other,atol=0,rtol=0);self.assertTrue(torch.equal(ok,available))
        self.assertFalse(torch.cuda.is_initialized())

    def test_truth_is_not_opened_before_every_candidate_has_scores(self):
        video={'video_path':'v','match_id':'m','duration_ms':8000}
        plan={'videos':[video]};freeze={'candidates':{'missing':{}}}
        with patch.object(c,'half_audio',return_value=(torch.zeros(1,1),torch.ones(1,dtype=torch.bool))), \
             patch.object(c,'existing',side_effect=lambda path,sid: {'offsets_ms':torch.zeros(1,1)} if 'offsets' in str(path) else None), \
             patch.object(c.runner,'read_json',side_effect=AssertionError('Truth must stay closed')) as read:
            with self.assertRaisesRegex(ValueError,'Complete every candidate'):c.final_reports(freeze,plan,Guard(),'run')
            read.assert_not_called()

    def test_total_artifact_budget_refuses_oversize_without_changing_existing_chunk(self):
        with tempfile.TemporaryDirectory(dir=self.temporary_root) as tmp:
            root=Path(tmp).resolve();assert root.is_relative_to(self.temporary_root.resolve())
            config={'runtime_cap_seconds':60,'cache_cap_bytes':65536};budget=root/'budget.json';c.runner.atomic_json(budget,config)
            guard=c.ArtifactBudget(config,1,work=root,budget_file=budget)
            try:
                path=root/'cache/ok.pt';guard.save(path,{'identity':'ok','x':torch.zeros(10)})
                sha=c.runner.digest(path)
                with self.assertRaises(c.runner.StopRun):guard.save(root/'too-big.pt',{'x':torch.zeros(20000)})
                self.assertEqual(c.runner.digest(path),sha);self.assertIsNotNone(c.existing(path,'ok'))
            finally:guard.close()


if __name__=='__main__':unittest.main()
