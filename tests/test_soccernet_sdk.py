import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.evaluate_sai19_sdk import ROOT, SDK_ARCHIVE, load_sdk, score_sdk, write_sdk_inputs
from video_event_highlights.evaluation.spotting import interpolated_ap, match_ranked


VIDEOS = {
    "first": {"match_id": "league/season/match", "half": 1, "duration_ms": 20000},
    "second": {"match_id": "league/season/match", "half": 2, "duration_ms": 20000},
}
SCRATCH = ROOT / ".cache/test-soccernet-sdk"


def setUpModule():
    SCRATCH.mkdir(parents=True, exist_ok=True)


class SoccerNetInputTests(unittest.TestCase):
    def test_half_relative_milliseconds_and_score_collision(self):
        truth = {"Goal": {"second": [10000, 10321]}}
        predictions = {"Goal": [
            {"video": "second", "timestamp_ms": 10100.5, "score": .9},
            {"video": "second", "timestamp_ms": 10200, "score": .5},
        ]}
        with TemporaryDirectory(dir=SCRATCH) as scratch:
            directory = Path(scratch)
            self.assertEqual(write_sdk_inputs(directory, VIDEOS, truth, predictions),
                             {"annotation": 1, "prediction": 1})
            labels = json.loads((directory / "labels/game-000/Labels-v2.json").read_text())
            scores = json.loads((directory / "predictions/game-000/results_spotting.json").read_text())
        self.assertEqual(labels["annotations"][1],
                         {"gameTime": "2 - 00:10", "label": "Goal", "position": "10321"})
        self.assertEqual(scores["predictions"][-1],
                         {"half": "2", "label": "Goal", "position": "10100", "confidence": "0.9"})


@unittest.skipUnless(SDK_ARCHIVE.is_file(), "Pinned SoccerNet archive is not available")
class SoccerNetParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evaluate = staticmethod(load_sdk(SDK_ARCHIVE))

    def scores(self, targets, rows):
        with TemporaryDirectory(dir=SCRATCH) as scratch:
            directory = Path(scratch)
            write_sdk_inputs(directory, VIDEOS, {"Goal": targets}, {"Goal": rows})
            return score_sdk(self.evaluate, directory, ["Goal"], "at1")["average_map"]

    def test_boundary_quantization_and_half_isolation(self):
        rows = [
            {"video": "second", "timestamp_ms": 10000, "score": .95},
            {"video": "first", "timestamp_ms": 10999, "score": .9},
            {"video": "first", "timestamp_ms": 10000, "score": .8},
        ]
        self.assertAlmostEqual(self.scores({"first": [10000]}, rows), .5)

    def test_duplicate_and_empty_predictions(self):
        rows = [
            {"video": "first", "timestamp_ms": 10000, "score": .9},
            {"video": "first", "timestamp_ms": 10500, "score": .8},
        ]
        self.assertAlmostEqual(self.scores({"first": [10000, 13000]}, rows), 6 / 11)
        self.assertEqual(self.scores({"first": [10000]}, []), 0.)

    def test_chronological_sdk_matching_differs_from_score_ranked_local(self):
        targets = {"first": [10000, 10500]}
        rows = [
            {"video": "first", "timestamp_ms": 10500, "score": .9},
            {"video": "first", "timestamp_ms": 9500, "score": .8},
        ]
        self.assertAlmostEqual(self.scores(targets, rows), 6 / 11)
        self.assertEqual(interpolated_ap(*match_ranked(rows, targets, 500), 2), 1.)
