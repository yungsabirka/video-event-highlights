"""Protocol guards: label boundaries, match leakage and deterministic sampling."""

import unittest

from video_event_highlights.data.protocol import (
    labels_for_window, normalise_events, sample_pilot, validate_pilot, validate_splits,
)

CLASSES = ["Goal", "Substitution", "Corner", "Shots on target"]


class ProtocolTests(unittest.TestCase):
    def test_exact_video_endpoint_is_reported_and_source_unchanged(self):
        source = [{"head": "action", "label": "Goal", "position_ms": 8000}]
        normalised, changes = normalise_events(source, 8000)
        self.assertEqual(source[0]["position_ms"], 8000)
        self.assertEqual(normalised[0]["position_ms"], 7999)
        self.assertEqual(len(changes), 1)
        self.assertEqual(labels_for_window(normalised, CLASSES, 0, 8000), [1, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "annotation time"):
            normalise_events(source, 7999)

    def test_half_open_multilabel_and_unselected_events(self):
        events = [{"head": "action", "label": name, "position_ms": time}
                  for name, time in [("Goal", 1000), ("Goal", 1200), ("Corner", 2000),
                                     ("Foul", 1500), ("Substitution", 1800)]]
        self.assertEqual(labels_for_window(events, CLASSES, 1000, 2000), [1, 1, 0, 0])
        self.assertEqual(labels_for_window(events, CLASSES, 1300, 1700), [0, 0, 0, 0])
        self.assertEqual(labels_for_window(events, CLASSES, 2000, 3000), [0, 0, 1, 0])

    def test_reject_match_leakage_and_missing_half(self):
        rows = [{"split": "train", "match_id": "match", "half": 1, "video_path": "m/1"},
                {"split": "valid", "match_id": "match", "half": 2, "video_path": "m/2"}]
        with self.assertRaisesRegex(ValueError, "overlaps"):
            validate_splits(rows, {"train": {"match"}, "valid": {"match"}})
        with self.assertRaisesRegex(ValueError, "halves"):
            validate_splits(rows[:1], {"train": {"match"}})

    def test_sampling_reproducible_with_background_and_all_classes(self):
        rows, events = [], {}
        for split in ("train", "valid"):
            path = f"{split}/1"
            rows.append({"video_path": path, "duration_ms": 120000,
                         "match_id": split, "split": split})
            events[path] = [{"head": "action", "label": name, "position_ms": 15000 * (k + 1)}
                            for k, name in enumerate(CLASSES)]
        pilot = []
        for row in rows:
            sample = sample_pilot([row], events, CLASSES, 16, 8000, 42)
            self.assertEqual(sample, sample_pilot([row], events, CLASSES, 16, 8000, 42))
            self.assertEqual(sum(not any(r["target"]) for r in sample), 8)
            pilot.extend(sample)
        validate_pilot(pilot, rows, events, CLASSES, 8000)
        pilot[0]["target"] = [9] * 4
        with self.assertRaisesRegex(ValueError, "target"):
            validate_pilot(pilot, rows, events, CLASSES, 8000)

    def test_reject_test_window_and_duplicate(self):
        rows = [{"video_path": "video", "duration_ms": 20000,
                 "match_id": "m", "split": "test"}]
        window = {"video_path": "video", "match_id": "m", "split": "test",
                  "start_ms": 0, "end_ms": 8000, "target": [0] * 4}
        with self.assertRaisesRegex(ValueError, "leakage"):
            validate_pilot([window], rows, {"video": []}, CLASSES, 8000)
        rows[0]["split"] = window["split"] = "train"
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_pilot([window, window], rows, {"video": []}, CLASSES, 8000)


if __name__ == "__main__":
    unittest.main()
