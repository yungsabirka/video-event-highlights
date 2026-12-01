"""CPU checks for SAI-39B row alignment and fail-closed feature-cache reuse."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_sai_goal_combined_loss as experiment


class CombinedLossTests(unittest.TestCase):
    def test_context_weights_follow_replaced_rows_not_original_indices(self):
        row=lambda a,b:{'video_path':'v','start_ms':a,'end_ms':b}
        parent={'samples':{'base4096':[row(0,8000),row(4000,12000)],'extra4096':[row(40000,48000)]}}
        mining={'pairs':[{'base_index':1,'extra_index':0}]}
        rows=experiment.effective_rows(parent,mining)
        self.assertEqual(rows[1],parent['samples']['extra4096'][0])
        self.assertEqual(parent['samples']['base4096'][1]['start_ms'],4000)
        events={'v':[{'head':'action','label':'Goal','position_ms':4000}]}
        labels=torch.tensor([[1.],[0.]])
        budget={'positive_radius_ms':2500,'outer_radius_ms':8000}
        old=experiment.weights_for(parent['samples']['base4096'],events,labels,budget)
        new=experiment.weights_for(rows,events,labels,budget)
        self.assertLess(float(old[1]),1.)
        self.assertEqual(float(new[1]),1.)
        self.assertEqual(float(new[0]),1.)

    def test_duplicate_mining_destination_rejected(self):
        parent={'samples':{'base4096':[{}],'extra4096':[{}]}}
        with self.assertRaises(ValueError):
            experiment.effective_rows(parent,{'pairs':[{'base_index':0,'extra_index':0}]*2})

    def test_readonly_guard_blocks_cache_writes_and_extractor_factories_restore(self):
        with self.assertRaises(FileNotFoundError):experiment.ReadOnly().cache_write(Path('unused'),{})
        original=experiment.data.cache.make_extractor
        with experiment.frozen_features_only():
            with self.assertRaises(FileNotFoundError):experiment.data.cache.make_extractor('x3d_s')
            with self.assertRaises(FileNotFoundError):experiment.full.cache.make_extractor('slowfast_r50')
            with self.assertRaises(FileNotFoundError):experiment.base.previous.matched.FrozenVideoExtractor('x',Path('unused'),'hash')
        self.assertIs(experiment.data.cache.make_extractor,original)
        self.assertFalse(torch.cuda.is_initialized())

    def test_artifact_budget_counts_checkpoints_outside_feature_cache(self):
        root=ROOT/'.cache/test-combined-loss';root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as folder:
            work=Path(folder);(work/'last.pt').write_bytes(b'x'*100)
            budget=object.__new__(experiment.ArtifactBudget);budget.work=work;budget.cache_cap=99
            with patch.object(experiment.runner.Budget,'check'):
                budget.check(boundary=False)
                with self.assertRaises(experiment.runner.StopRun):budget.check(boundary=True)


if __name__=='__main__':unittest.main()
