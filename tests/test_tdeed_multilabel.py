"""CPU class mapping, candidate and calibration isolation checks for SAI-40C."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import run_sai_tdeed_multilabel as experiment


class ReferenceTests(unittest.TestCase):
    def test_mapping_requires_background_and_official_goal_position(self):
        names = [f'class{i}' for i in range(18)]
        for index, name in {0: 'Background', 3: 'Goal', 4: 'Substitution', 6: 'Shots on target', 14: 'Corner'}.items():
            names[index] = name
        self.assertEqual(experiment.class_mapping(names), {'Goal': 3, 'Substitution': 4, 'Corner': 14, 'Shots on target': 6})
        for altered in (names[:17], ['other', *names[1:]], [*names[:14], 'missing', *names[15:]]):
            with self.assertRaises(ValueError):
                experiment.class_mapping(altered)

    def test_correct_class_column_and_native_timestamp_are_preserved(self):
        scores = torch.zeros(3, 18)
        scores[:, 3] = torch.tensor([.9, .1, .2])
        scores[:, 14] = torch.tensor([.1, .2, .8])
        payload = {'video': 'v', 'actual_ms': torch.tensor([0., 5000., 10000.]), 'scores': scores}
        corners = experiment.predictions(payload, 'Corner', 14, 4000)
        self.assertEqual(corners[0]['timestamp_ms'], 10000.)
        self.assertEqual(corners[0]['class'], 'Corner')
        self.assertAlmostEqual(corners[0]['score'], .8)
        goals = experiment.predictions(payload, 'Goal', 3, 4000)
        self.assertEqual(goals[0]['timestamp_ms'], 0.)

    def test_payload_rejects_bad_identity_grid_and_support(self):
        payload = {'identity': 'id', 'video': 'v', 'scores': torch.full((3, 18), .02),
                   'actual_ms': torch.tensor([0., 480., 960.]), 'support': torch.ones(3)}
        row = {'video_path': 'v', 'samples': 3, 'duration_ms': 1000}
        experiment.validate_payload(payload, row, 'id')
        for field, value in [('identity', 'wrong'), ('actual_ms', torch.tensor([0., 480., 480.])),
                             ('scores', torch.full((3, 18), float('nan'))), ('support', torch.tensor([1, 0, 1]))]:
            bad = {**payload, field: value}
            with self.assertRaises(ValueError):
                experiment.validate_payload(bad, row, 'id')

    def test_heldout_labels_do_not_affect_own_threshold_or_calibration_transfer(self):
        by_video = {f'v{i}': f'm{i}' for i in range(6)}
        development = [{'class': 'Corner', 'video': f'v{i}', 'timestamp_ms': 5000., 'score': .9-.1*i} for i in range(6)]
        truth = {v: [5000] for v in by_video}
        cal = [{'class': 'Corner', 'video': f'c{i}', 'timestamp_ms': 5000., 'score': .75-.1*i} for i in range(2)]
        cal_truth = {'c0': [5000], 'c1': [5000]}
        first = experiment.compare('Corner', cal, development, cal_truth, truth, by_video, [1., 2., 3., 4., 5.])
        changed = {**deepcopy(truth), 'v0': [1000, 1500]}
        second = experiment.compare('Corner', cal, development, cal_truth, changed, by_video, [1., 2., 3., 4., 5.])
        for policy, row in first['video_only']['folds']['m0'].items():
            self.assertEqual(row['threshold'], second['video_only']['folds']['m0'][policy]['threshold'])
        for policy, row in first['calibration_transfer'].items():
            self.assertEqual(row['threshold'], second['calibration_transfer'][policy]['threshold'])
            self.assertEqual(set(row['summary']['classes']), {'Corner'})
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
