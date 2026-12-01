"""CPU checks of paired X3D output rows, factors and resumable execution."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import run_sai_multilabel_factorial as experiment


class Guard:
    def check(self, **kwargs):
        pass


class Tiny(nn.Module):
    def __init__(self, outputs=1):
        super().__init__()
        self.linear = nn.Linear(2, outputs)

    def forward(self, x, mask):
        return self.linear(x)


class FactorialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        experiment.runner.torch = torch
        cls.temporary_root = ROOT/'.artifacts/multilabel-factorial-tests'
        cls.temporary_root.mkdir(parents=True, exist_ok=True)

    def test_each_binary_initial_output_matches_its_joint_row(self):
        with patch.object(torch.cuda, 'is_available', return_value=False):
            experiment.previous.previous.seed_everything(42)
            joint = experiment.make_head().eval()
            joint_rng = torch.get_rng_state().clone()
            x = torch.randn(4, 6, 2048)
            mask = torch.zeros(4, 6, dtype=torch.bool); mask[0, 0] = True
            states = []
            for index in range(4):
                experiment.previous.previous.seed_everything(42)
                binary = experiment.make_head(index).eval()
                self.assertTrue(torch.equal(torch.get_rng_state(), joint_rng))
                with torch.inference_mode():
                    torch.testing.assert_close(binary(x, mask), joint(x, mask)[:, index:index+1], rtol=1e-5, atol=1e-6)
                states.append(experiment.base.state_digest(binary))
            self.assertEqual(len(set(states)), 4)
            with self.assertRaises(ValueError):
                experiment.make_head(4)
        self.assertFalse(torch.cuda.is_initialized())

    def test_expansion_rejects_overlap_duplicates_and_validation_rows(self):
        row = lambda v, s, split='train': dict(video_path=v, start_ms=s, end_ms=s+8000, split=split)
        base, extra = [row('a', 0)], [row('a', 1000)]
        self.assertEqual(experiment.expanded_rows(base, extra), base+extra)
        with self.assertRaises(ValueError):
            experiment.expanded_rows(base, base)
        with self.assertRaises(ValueError):
            experiment.expanded_rows(base, [row('b', 0, 'valid')])
        self.assertEqual(len(base), 1)

    def test_nine_new_stages_do_not_retrain_completed_joint4096(self):
        stages = experiment.all_stages()
        self.assertEqual(len(stages), 9)
        self.assertEqual(len({s['id'] for s in stages}), 9)
        self.assertNotIn('joint-4096', [s['id'] for s in stages])
        for size in (4096, 8192):
            self.assertEqual([s['indices'] for s in experiment.stages(size, True)], [[0], [1], [2], [3]])

    def test_factor_deltas_keep_all_cells_and_ap_tradeoffs(self):
        def results(f1, ap):
            return {label: {mode: {'summary': {experiment.previous.screening.PRIMARY: {'f1': f1}}, 'local_tight_ap': ap}
                            for mode in experiment.previous.screening.MODES} for label in experiment.CLASSES}
        cells = {'joint4096': results(.3, .4), 'joint8192': results(.5, .35),
                 'binary4096': results(.4, .45), 'binary8192': results(.6, .5)}
        before = deepcopy(cells)
        metrics, deltas = experiment.aggregate(cells)
        self.assertEqual(set(metrics), set(cells))
        self.assertEqual(cells, before)
        for label in experiment.CLASSES:
            for mode in experiment.previous.screening.MODES:
                self.assertAlmostEqual(deltas['volume_joint'][label][mode]['f1'], .2)
                self.assertAlmostEqual(deltas['volume_joint'][label][mode]['local_tight_ap'], -.05)
                self.assertAlmostEqual(deltas['separation4096'][label][mode]['f1'], .1)
        with self.assertRaises(ValueError):
            experiment.aggregate({'joint4096': cells['joint4096']})

    def test_pause_between_binary_stages_does_not_retrain_completed_head(self):
        data = (torch.tensor([[1., 0.], [0., 1.], [1., 1.], [0., 0.]]), torch.zeros(4, 1, dtype=torch.bool),
                torch.tensor([[1., 0., 0., 1.], [0., 1., 1., 0.], [1., 1., 0., 0.], [0., 0., 0., 0.]]))
        with tempfile.TemporaryDirectory(dir=self.temporary_root) as tmp, patch.object(torch.cuda, 'is_available', return_value=False):
            work = Path(tmp).resolve(); assert work.is_relative_to(self.temporary_root.resolve())
            specs = experiment.stages(4096, True)
            experiment.previous.previous.seed_everything(42)
            initial = experiment.base.state_digest(Tiny())
            plan = {'budget': {'seed': 42, 'head_batch_size': 2, 'max_epochs': 2, 'patience': 15, 'learning_rate': .001},
                    'initial_state_sha256': {slug: initial for slug in experiment.SLUGS}}

            class PauseAfterFirstHead:
                def check(self, boundary=False):
                    if boundary and (work/specs[0]['id']/'best.pt').exists():
                        raise experiment.runner.StopRun('test saved-boundary pause')

            with patch.object(experiment, 'WORK', work), patch.object(experiment, 'load_training', return_value=(data, data)), \
                    patch.object(experiment, 'make_head', side_effect=lambda index: Tiny()) as factory:
                with self.assertRaises(experiment.runner.StopRun):
                    experiment.train_group({'weights': torch.ones_like(data[2])}, plan, specs, PauseAfterFirstHead(), 'test', device='cpu')
                first = work/specs[0]['id']/'best.pt'
                saved = experiment.runner.digest(first)
                self.assertEqual(factory.call_count, 1)
                experiment.train_group({'weights': torch.ones_like(data[2])}, plan, specs, Guard(), 'test', device='cpu')
                self.assertEqual(factory.call_count, 4)
                self.assertEqual(experiment.runner.digest(first), saved)
                for spec in specs:
                    state = experiment.runner.load_tensor(work/spec['id']/'last.pt')
                    self.assertEqual(state['identity'], experiment.stage_identity('test', spec))
                    self.assertEqual(state['epoch'], 2)
        self.assertFalse(torch.cuda.is_initialized())

    def test_resume_can_evaluate_saved_scores_without_cuda_or_feature_loading(self):
        with tempfile.TemporaryDirectory(dir=self.temporary_root) as tmp:
            work = Path(tmp).resolve(); assert work.is_relative_to(self.temporary_root.resolve())
            spec = experiment.stages(4096, True)[2]
            folder = work/spec['id']; folder.mkdir()
            sid = experiment.stage_identity('test', spec)
            experiment.runner.atomic_bytes(folder/'best.pt', experiment.runner.tensor_bytes({'identity': sid, 'epoch': 2, 'model': {}}))
            experiment.runner.atomic_bytes(folder/'assessment-scores.pt', experiment.runner.tensor_bytes({'identity': sid, 'scores': torch.full((33107, 1), .3)}))
            audio_path = work/'audio.pt'
            experiment.runner.atomic_bytes(audio_path, experiment.runner.tensor_bytes({'scores': torch.full((33107, 4), .4), 'usable': torch.ones(33107, dtype=torch.bool)}))
            plan = {'audio_scores': {'path': audio_path.relative_to(ROOT).as_posix(), 'sha256': experiment.runner.digest(audio_path)}}
            with patch.object(experiment, 'WORK', work), patch.object(experiment.previous, 'load_video', side_effect=AssertionError('No loading needed')), \
                    patch.object(experiment.previous, 'evaluate_class', return_value={'verified': True}), \
                    patch.object(experiment, 'make_head', side_effect=AssertionError('No model needed')):
                experiment.assess_group({'A': {}, 'A_plan': {}}, plan, [spec], Guard(), 'test')
                report = experiment.validate_report(folder, sid)
                self.assertEqual(report['results'], {'Corner': {'verified': True}})
                self.assertEqual(report['best_epoch'], 2)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
