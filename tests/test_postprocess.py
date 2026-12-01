import unittest

import numpy as np

from video_event_highlights.inference.postprocess import (
    NOT_A_PEAK, keep_local_peaks, precision_threshold, smooth_scores, transform_scores, video_candidates,
)


class PostprocessTests(unittest.TestCase):
    def test_smoothing_truncates_at_edges(self):
        values = np.array([[0.], [3.], [6.]])
        np.testing.assert_allclose(smooth_scores(values, 1)[:, 0], [1.5, 3., 4.5])
        np.testing.assert_array_equal(smooth_scores(values, 0), values)

    def test_plateau_keeps_earliest_peak(self):
        values = np.array([[.1], [.5], [.5], [.2]])
        self.assertEqual(keep_local_peaks(values, 1)[:, 0].tolist(), [NOT_A_PEAK, .5, NOT_A_PEAK, NOT_A_PEAK])

    def test_transform_matches_original_script(self):
        # Reference values computed with the SAI-19 script's transform_scores.
        values = np.array([[.1, .9], [.4, .2], [.3, .8], [.7, .1]])
        result = transform_scores(values, smooth_radius=1, peak_radius=1)
        np.testing.assert_allclose(result, [[NOT_A_PEAK, NOT_A_PEAK], [NOT_A_PEAK, 1.9 / 3],
                                            [NOT_A_PEAK, NOT_A_PEAK], [.5, .45]])

    def test_candidates_apply_class_suppression(self):
        windows = [{"start_ms": s, "end_ms": s + 8000} for s in (0, 1000, 2000, 9000)]
        scores = np.array([[.2], [.9], [.8], [.7]])
        events = video_candidates(windows, scores, ["Goal"], nms_ms=4000)
        self.assertEqual([e["timestamp_ms"] for e in events], [5000, 13000])
        with self.assertRaises(ValueError):
            video_candidates(windows, scores[:2], ["Goal"], nms_ms=4000)

    def test_precision_threshold_respects_ties(self):
        ranked = [{"score": .9}, {"score": .8}, {"score": .8}, {"score": .5}]
        matched = [1, None, 1, 1]
        self.assertEqual(precision_threshold(ranked, matched, 1, 2.), .9)
        self.assertEqual(precision_threshold(ranked, matched, 3, 2.), .5)
        self.assertEqual(precision_threshold(ranked, matched, 0, 2.), 2.)


if __name__ == "__main__":
    unittest.main()
