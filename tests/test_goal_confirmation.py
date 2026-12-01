"""CPU checks for frozen development operating points and bank layout."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import prepare_sai_goal_confirmation as f
import run_sai_goal_confirmation_probe as p


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.grouped={f'v{i}':[{'match_id':f'm{i}','start_ms':t,'end_ms':t+8000,'duration_ms':16000}
                               for t in (0,8000)] for i in range(6)}
        self.truth={v:[4000] for v in self.grouped}
        self.video=np.array([[.9],[.1]]*6);self.sound=np.array([[.8],[.2]]*6)
        self.variant={'method':'hard','peak_radius':0,'smooth_radius':0,'radius_ms':4000}

    def test_audio_weight_tie_prefers_zero_and_thresholds_are_fixed(self):
        result=f.fit_points(self.grouped,self.truth,self.video,self.sound,np.ones((12,1),dtype=bool),
                            self.variant,np.zeros((12,1)),True)
        self.assertEqual(result['audio_weight'],0)
        self.assertEqual(result['thresholds']['max_1_fp_per_match'],.9)
        self.assertEqual(result['development_in_sample_counts'],{'tp':6,'fp':0,'fn':0})

    def test_missing_audio_falls_back_to_video_before_fusion_and_nms(self):
        a=f.fit_points(self.grouped,self.truth,self.video,self.sound,np.zeros((12,1),dtype=bool),self.variant,np.zeros((12,1)),True)
        b=f.fit_points(self.grouped,self.truth,self.video,1-self.sound,np.zeros((12,1),dtype=bool),self.variant,np.zeros((12,1)),True)
        self.assertEqual(a,b);self.assertEqual(a['audio_weight'],0)

    def test_reject_non_six_match_calibration(self):
        with self.assertRaises(ValueError): f.fit_points({},self.truth,self.video,self.sound,np.ones((12,1),dtype=bool),self.variant,np.zeros((12,1)),False)

    def test_confirmation_window_grid_and_exact_bank_reuse(self):
        video={'video_path':'v','duration_ms':9000,'match_id':'m','split':'valid'}
        rows=f.metadata_rows(video)
        self.assertEqual([(r['start_ms'],r['end_ms']) for r in rows],[(0,8000),(1000,9000)])
        offgrid=f.metadata_rows({**video,'duration_ms':9003})
        self.assertEqual([(r['start_ms'],r['end_ms']) for r in offgrid],[(0,8000),(1000,9000),(1003,9003)])
        for family in p.DIMENSIONS:
            config,_=p.bank_source.configs(family);keys,indices=p.bank_source.layout(rows,family,config)
            wanted=p.bank_source.row_keys(rows[0],family,config)
            restored=[None if i==0 else keys[i-1] for i in indices[0].tolist()]
            self.assertEqual(wanted,restored)
            self.assertEqual(len(keys),len(set(keys)))
        self.assertFalse(torch.cuda.is_initialized())

    def test_completed_resource_cases_are_not_repeated_after_pause(self):
        temporary_root=ROOT/'.artifacts/test-goal-confirmation';temporary_root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as tmp:
            work=Path(tmp).resolve();assert work.is_relative_to(temporary_root.resolve())
            class Guard:
                def check(self,boundary=False):pass
            class Pause(Guard):
                def check(self,boundary=False):
                    if (work/'resnet18.json').exists():raise p.runner.StopRun('pause')
            with patch.object(p,'WORK',work),patch.object(p,'measure',return_value={'quality_measured':False}) as measure:
                with self.assertRaises(p.runner.StopRun):p.run_cases({'seed':42},{},Pause())
                self.assertEqual(measure.call_count,1)
                p.run_cases({'seed':42},{},Guard())
                self.assertEqual(measure.call_count,3)
                p.run_cases({'seed':42},{},Guard())
                self.assertEqual(measure.call_count,3)
                with self.assertRaises(ValueError):p.run_cases({'seed':43},{},Guard())
        self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main()
