"""CPU route, seed, frozen postprocessing and aggregation checks for SAI-39C."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_sai_goal_repeats as experiment


class RepeatTests(unittest.TestCase):
    def test_fixed_training_routes_and_loss_weights(self):
        labels=torch.tensor([[1.],[0.]])
        prepared=(None,None,[labels])
        h06={'samples':{'base4096':[{'id':'base0'},{'id':'base1'}],'extra4096':[{'id':'extra'}]}}
        h07={'train_rows':[{'id':'full0'},{'id':'full1'}]}
        context=(prepared,None,{},None,h06,h07,{'pairs':[{'base_index':1,'extra_index':0}]},{})
        self.assertEqual(experiment.training_rows('base_bce_crop',context),h06['samples']['base4096'])
        self.assertEqual(experiment.training_rows('hard_bce_crop',context)[1]['id'],'extra')
        self.assertEqual(experiment.training_rows('base_context_full',context),h07['train_rows'])
        self.assertTrue(torch.equal(experiment.training_weights('base_bce_crop',context,{}),torch.ones_like(labels)))
        with patch.object(experiment.combined,'weights_for',return_value=torch.tensor([[1.],[.5]])) as weights:
            experiment.training_weights('base_context_crop',context,{})
            self.assertEqual(weights.call_args.args[0],h06['samples']['base4096'])

    def test_repeat_initialization_is_reproducible_and_changes_with_seed(self):
        hashes=[]
        for seed in (43,43,44):
            with patch.object(torch.cuda,'is_available',return_value=False):
                experiment.seed_everything(seed);model=experiment.base.make_head('resnet-pooling')
            hashes.append(experiment.base.state_digest(model))
        self.assertEqual(hashes[0],hashes[1]);self.assertNotEqual(hashes[0],hashes[2])
        self.assertFalse(torch.cuda.is_initialized())

    def test_mode_specific_postprocessing_is_fixed_and_equal_settings_are_not_recomputed(self):
        values=np.full((2,1),.5)
        sound={'scores':torch.zeros(2,1),'usable':torch.ones(2,dtype=torch.bool)}
        recipe={'modes':{'video_only':{'variant':'control','offset':False},
                          'video_plus_audio':{'variant':'no_smoothing','offset':False}}}
        def compare(parent,video,audio,usable,variant,shift,guard):
            return {'video_only':f"video-{variant['smooth_radius']}",'video_plus_audio':f"fusion-{variant['smooth_radius']}"}
        with patch.object(experiment.screening,'compare',side_effect=compare) as call:
            report=experiment.evaluate_modes({},recipe,values,sound,None)
            self.assertEqual(report,{'video_only':'video-1','video_plus_audio':'fusion-0'})
            self.assertEqual(call.call_count,2)
            call.reset_mock();recipe['modes']['video_plus_audio']['variant']='control'
            experiment.evaluate_modes({},recipe,values,sound,None)
            self.assertEqual(call.call_count,1)

    def test_repeat_statistics_include_both_seeds_without_best_seed_selection(self):
        result=experiment.statistics([.6,.8])
        self.assertAlmostEqual(result['mean'],.7)
        self.assertAlmostEqual(result['sample_std'],np.sqrt(.02))
        self.assertEqual(result['min'],.6);self.assertEqual(result['max'],.8)
        with self.assertRaises(ValueError):experiment.statistics([.8])
        with self.assertRaises(ValueError):experiment.statistics([.8,float('nan')])


if __name__=='__main__':unittest.main()
