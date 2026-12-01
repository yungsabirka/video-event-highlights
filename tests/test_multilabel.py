"""CPU checks for four-label targets, transfer, isolation and resumable fitting."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import run_sai_multilabel as experiment


class Guard:
    def check(self, **kwargs):
        pass


class TinyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(2, 5), nn.ReLU(), nn.Dropout(.2), nn.Linear(5, 4))

    def forward(self, x, mask):
        return self.layers(x)


class MultilabelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        experiment.runner.torch = torch

    def test_simultaneous_classes_and_inclusive_center_boundaries(self):
        rows = [{'video_path': 'a', 'start_ms': 0, 'end_ms': 8000}]
        events = {'a': [dict(head='action', label=c, position_ms=p) for c, p in
                       [('Goal', 1500), ('Shots on target', 6500), ('Corner', 6501)]]}
        y, distances = experiment.targets(rows, events)
        torch.testing.assert_close(y, torch.tensor([[1., 0., 0., 1.]]))
        self.assertEqual(distances[0, 0], 2500)
        self.assertTrue(torch.isinf(distances[0, 1]))

    def test_duplicates_collapse_only_same_class_and_exact_timestamp(self):
        events = [dict(head='action', label=c, position_ms=p) for c, p in
                  [('Substitution', 5000), ('Substitution', 5000), ('Substitution', 5001), ('Goal', 5000)]]
        points = experiment.canonical_points(events)
        self.assertEqual(points['Substitution'], [5000, 5001])
        self.assertEqual(points['Goal'], [5000])
        self.assertEqual(len(events), 4)  # Source annotations remain unchanged.

    def test_contextual_weights_are_specific_to_each_class(self):
        distances = torch.tensor([[0., 2500., 5250., float('inf')], [8000., 8000., 8000., 0.]])
        y = (distances <= 2500).float()
        budget = {'positive_radius_ms': 2500, 'outer_radius_ms': 8000}
        weights = experiment.loss_weights(y, distances, True, budget)
        torch.testing.assert_close(weights, torch.tensor([[1., 1., .5, 1.], [1., 1., 1., 1.]]))
        torch.testing.assert_close(experiment.loss_weights(y, distances, False, budget), torch.ones_like(y))

    def test_goal_initialization_and_rng_survive_four_output_transfer(self):
        for name in (*experiment.MODELS, 'audio'):
            with self.subTest(name=name), patch.object(torch.cuda, 'is_available', return_value=False):
                experiment.previous.seed_everything(42)
                binary = experiment.audio.GoalAudio() if name == 'audio' else experiment.base.make_head(name)
                binary_rng = torch.get_rng_state().clone()
                experiment.previous.seed_everything(42)
                model = experiment.make_head(name)
                self.assertTrue(torch.equal(torch.get_rng_state(), binary_rng))
                if name == 'audio':
                    x, mask = torch.zeros(2, 40, 200, dtype=torch.uint8), torch.zeros(2, 1, dtype=torch.bool)
                else:
                    count, dim = (32, 512) if name.startswith('resnet') else (6, 2048 if name == 'x3d' else 2304)
                    x, mask = torch.randn(2, count, dim), torch.zeros(2, count, dtype=torch.bool)
                    mask[0, 0] = True
                with torch.inference_mode():
                    logits, control = model.eval()(x, mask), binary.eval()(x, mask)
                self.assertEqual(logits.shape, (2, 4))
                torch.testing.assert_close(logits[:, :1], control, rtol=1e-5, atol=1e-6)
        self.assertFalse(torch.cuda.is_initialized())

    def test_linear_event_rows_do_not_compete_as_a_softmax(self):
        with patch.object(torch.cuda, 'is_available', return_value=False):
            experiment.previous.seed_everything(42)
            model = experiment.make_head('resnet-pooling').eval()
        x, mask = torch.randn(3, 32, 512), torch.zeros(3, 32, dtype=torch.bool)
        with torch.inference_mode():
            before = model(x, mask)
            model.head.classifier.bias[1:].fill_(100.)
            after = model(x, mask)
        torch.testing.assert_close(before[:, 0], after[:, 0], rtol=0, atol=0)
        self.assertTrue((after[:, 1:].sigmoid() > .99).all())

    def test_heldout_labels_cannot_change_own_threshold_or_audio_weight(self):
        grouped = {f'v{i}': [{'video_path': f'v{i}', 'match_id': f'm{i}', 'duration_ms': 10000,
                            'start_ms': j*1000, 'end_ms': j*1000+8000} for j in range(3)] for i in range(6)}
        truth = {v: [5000] for v in grouped}
        parent = {'grouped': grouped, 'half_order': list(grouped), 'truth': truth, 'deltas': [1., 2., 3., 4., 5.]}
        context = {'previous': (None, None, None, parent)}
        plan = {'truth': {'assessment': {'Substitution': truth}}}
        video = np.repeat(np.array([.9, .8, .7, .6, .5, .4]), 3)[:, None]
        sound = np.repeat(np.array([.3, .5, .7, .9, .8, .6]), 3)[:, None]
        usable = np.ones(18, dtype=bool)
        first = experiment.evaluate_class(context, plan, 'resnet-pooling', 1, video, sound, usable, Guard())
        plan['truth']['assessment']['Substitution'] = {**truth, 'v0': [1000, 1500]}
        second = experiment.evaluate_class(context, plan, 'resnet-pooling', 1, video, sound, usable, Guard())
        for mode in experiment.screening.MODES:
            own_a, own_b = first[mode]['folds']['m0'], second[mode]['folds']['m0']
            for policy in first[mode]['totals']:
                self.assertEqual(own_a[policy]['threshold'], own_b[policy]['threshold'])
            if mode == 'video_plus_audio':
                self.assertEqual(own_a['audio_weight'], own_b['audio_weight'])
            self.assertEqual(first[mode]['class'], 'Substitution')

    def test_resume_matches_uninterrupted_multilabel_training(self):
        class PauseAfterEpochOne:
            def __init__(self):
                self.boundaries = 0

            def check(self, boundary=False):
                if boundary:
                    self.boundaries += 1
                    if self.boundaries == 2:
                        raise experiment.runner.StopRun('test pause')

        data = (torch.tensor([[1., 0.], [0., 1.], [1., 1.], [0., 0.]]), torch.zeros(4, 1, dtype=torch.bool),
                torch.tensor([[1., 0., 0., 1.], [0., 1., 1., 0.], [1., 1., 0., 0.], [0., 0., 0., 0.]]))
        budget = {'seed': 42, 'head_batch_size': 2, 'max_epochs': 3, 'patience': 15}
        temporary_root = ROOT/'.artifacts/multilabel-tests'
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as tmp, patch.object(torch.cuda, 'is_available', return_value=False):
            assert Path(tmp).resolve().is_relative_to(temporary_root.resolve())
            uninterrupted, resumed = Path(tmp)/'full', Path(tmp)/'paused'
            for directory, guard in ((uninterrupted, Guard()), (resumed, PauseAfterEpochOne())):
                directory.mkdir()
                experiment.previous.seed_everything(42)
                model = TinyHead()
                optimizer = torch.optim.Adam(model.parameters(), lr=.001)
                try:
                    experiment.base.fit(model, optimizer, data, data, torch.ones_like(data[2]), guard, directory, 'test', budget)
                except experiment.runner.StopRun:
                    self.assertEqual(experiment.runner.load_tensor(directory/'last.pt')['epoch'], 1)
            # A fresh process may consume arbitrary RNG before restoring its checkpoint.
            torch.randn(19)
            model = TinyHead(); optimizer = torch.optim.Adam(model.parameters(), lr=.001)
            experiment.base.fit(model, optimizer, data, data, torch.ones_like(data[2]), Guard(), resumed, 'test', budget)
            a, b = (experiment.runner.load_tensor(p/'last.pt') for p in (uninterrupted, resumed))
            self.assertEqual(a['history'], b['history'])
            self.assertEqual(a['best_epoch'], b['best_epoch'])
            for key in a['model']:
                torch.testing.assert_close(a['model'][key], b['model'][key], rtol=0, atol=0)
        self.assertFalse(torch.cuda.is_initialized())

    def test_unavailable_audio_is_excluded_from_standalone_predictions(self):
        grouped = {'v': [{'match_id': 'm', 'duration_ms': 30000, 'start_ms': start, 'end_ms': start+8000}
                         for start in (0, 10000, 20000)]}
        scores = np.array([[.99], [.7], [.9]])
        available = np.array([[False], [True], [False]])
        variant = {'method': 'hard', 'peak_radius': 0, 'smooth_radius': 0, 'radius_ms': 4000}
        candidates = experiment.screening.candidates(grouped, scores, variant, available=available)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]['timestamp_ms'], 14000)

    def test_probability_matrix_rejects_misalignment_and_nonfinite_outputs(self):
        experiment.valid_scores(torch.full((3, 4), .5), 3)
        for values in (torch.zeros(3, 1), torch.zeros(2, 4), torch.full((3, 4), float('nan')), torch.full((3, 4), 1.1)):
            with self.assertRaises(ValueError):
                experiment.valid_scores(values, 3)


if __name__ == '__main__':
    unittest.main()
