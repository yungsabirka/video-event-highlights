import unittest

from video_event_highlights.evaluation.spotting import (
    calibrate_threshold, interpolated_ap, match_ranked,
)


class SpottingTests(unittest.TestCase):
    def test_boundary_duplicate_and_video_isolation(self):
        candidates = [
            {"video": "a", "timestamp_ms": 7500, "score": .9},
            {"video": "a", "timestamp_ms": 10000, "score": .8},
            {"video": "b", "timestamp_ms": 10000, "score": .7},
        ]
        _, matches = match_ranked(candidates, {"a": [10000]}, 2500)
        self.assertEqual(matches, [("a", 0), None, None])

    def test_tied_scores_enter_together(self):
        ranked = [{"score": .8}, {"score": .8}]
        matches = [("a", 0), None]
        self.assertEqual(calibrate_threshold(ranked, matches, 1), .8)
        self.assertEqual(interpolated_ap(ranked, matches, 1), .5)

    def test_no_matches_disable_class(self):
        self.assertEqual(calibrate_threshold([{"score": .9}], [None], 1), 2.)
        self.assertEqual(interpolated_ap([], [], 1), 0.)
        self.assertIsNone(interpolated_ap([], [], 0))
