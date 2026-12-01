"""CPU checks of shifted NMS, heldout isolation and provisional SAI-39 selection."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import run_sai_goal_combinations as experiment


class Guard:
    def check(self, **kwargs): pass


class CombinationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def variant(self, smooth=0):
        return {"smooth_radius":smooth,"peak_radius":0,"radius_ms":4000,"method":"hard"}

    def test_fixed_cases_and_full_frame_offset_exclusion(self):
        config=experiment.runner.read_json(experiment.BUDGET)
        cases=experiment.cases_for(config)
        self.assertEqual(len(cases),21);self.assertEqual(len({c['id'] for c in cases}),21)
        self.assertFalse(any(c['offset'] and c['source']=='slowfast-full-frame' for c in cases))
        self.assertEqual(config['repeat_seeds'],[43,44])

    def test_shifted_nms_matches_independent_legacy_implementation_with_reordering_and_ties(self):
        grouped={'a':[{'start_ms':i*1000,'end_ms':i*1000+8000,'duration_ms':40000} for i in range(24)]}
        values=np.random.default_rng(42).random((24,1));values[0]=values[1]=.99
        offsets=np.zeros((24,1));offsets[:4,0]=[2500,-2500,0,-1000]
        for shifted in (np.zeros_like(offsets),offsets):
            for smooth in (0,1,2):
                variant=self.variant(smooth)
                actual=experiment.candidates(grouped,values,variant,shifted)
                smoothed=experiment.audio.transform_scores(values,smooth_radius=smooth)
                rows=[]
                for i,row in enumerate(grouped['a']):
                    t=max(0,min((row['start_ms']+row['end_ms'])/2+shifted[i,0],row['duration_ms']-1))
                    rows.append({'start_ms':t,'end_ms':t,'scores':smoothed[i].tolist()})
                expected=[{**p,'video':'a'} for p in experiment.select_events(rows,['Goal'],[0.],4000)]
                self.assertEqual(sorted(actual,key=lambda p:p['timestamp_ms']),expected)

    def test_audio_mask_applied_after_smoothing_and_bad_offsets_rejected(self):
        rows={'a':[{'start_ms':i*1000,'end_ms':i*1000+8000,'duration_ms':20000} for i in range(4)]}
        values=np.array([[.1],[1.],[.2],[.3]])
        selected=experiment.candidates(rows,values,self.variant(),available=np.array([[True],[False],[True],[True]]))
        self.assertFalse(any(p['timestamp_ms']==5000 for p in selected))
        with self.assertRaises(ValueError):experiment.candidates(rows,values,self.variant(),np.full((4,1),2501.))
        with self.assertRaises(ValueError):experiment.candidates(rows,values,self.variant(),available=np.ones((4,1)))

    def test_audio_weight_and_threshold_for_heldout_match_ignore_its_truth(self):
        group={f'video{i}':[{'start_ms':0,'end_ms':8000,'duration_ms':30000,'match_id':f'match{i}'},
                           {'start_ms':10000,'end_ms':18000,'duration_ms':30000,'match_id':f'match{i}'}] for i in range(6)}
        plan={'grouped':group,'half_order':list(group),'truth':{v:[4000] for v in group},'deltas':[1,2,3,4,5]}
        video=np.tile([[.9],[.1]],(6,1));sound=np.tile([[.1],[.9]],(6,1));usable=np.ones_like(video,dtype=bool)
        before=experiment.compare(plan,video,sound,usable,self.variant(),np.zeros_like(video),Guard())
        self.assertEqual(before['video_only']['summary'][experiment.PRIMARY]['f1'],1.)
        changed=deepcopy(plan);changed['truth']['video0']=[14000]
        after=experiment.compare(changed,video,sound,usable,self.variant(),np.zeros_like(video),Guard())
        for mode in experiment.MODES:
            self.assertEqual(before[mode]['folds']['match0'][experiment.PRIMARY]['threshold'],after[mode]['folds']['match0'][experiment.PRIMARY]['threshold'])
        self.assertEqual(before['video_plus_audio']['folds']['match0']['audio_weight'],after['video_plus_audio']['folds']['match0']['audio_weight'])
        self.assertFalse(torch.cuda.is_initialized())

    def payload(self,source,variant,video,fusion,ap=.5):
        return {'id':experiment.case_id(source,variant,False),'source':source,'variant':variant,'offset':False,
                'results':{mode:{'summary':{experiment.PRIMARY:{'f1':score}},'local_tight_ap':ap} for mode,score in zip(experiment.MODES,(video,fusion))}}

    def test_selection_rejects_source_with_lower_video_f1_and_keeps_mode_specific_postprocessing(self):
        anchor='slowfast-context';other='slowfast-full-frame'
        budget={'anchors':{'slowfast':anchor},'source_options':{s:{'model':'slowfast'} for s in (anchor,other)}}
        base=self.payload(anchor,'control',.6,.8)
        smooth=self.payload(anchor,'smooth5',.7,.75,.6)
        unsafe=self.payload(other,'control',.5,.95,.9)
        cases={c['id']:c for c in (base,smooth,unsafe)}
        result=experiment.choose_provisional({'budget':budget},cases)['slowfast']
        self.assertEqual(result['source'],anchor)
        self.assertEqual(result['modes']['video_only']['variant'],'smooth5')
        self.assertEqual(result['modes']['video_plus_audio']['variant'],'control')
        self.assertTrue(result['provisional']);self.assertFalse(result['final_repeat_recipe_frozen'])


if __name__=='__main__':unittest.main()
