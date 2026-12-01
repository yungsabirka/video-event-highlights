"""Offline checks of annotation loading and official split comparison."""

import io
import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from video_event_highlights.data.audit import AnnotationUnpickler, compare_soccer_splits, source_group


class DataAuditTests(unittest.TestCase):
    def test_numpy_annotation_round_trip(self):
        expected = {"tube": np.array([[1, 0, 0, 10, 10], [2, 0, 0, 10, 10]], dtype=np.float32)}
        actual = AnnotationUnpickler(io.BytesIO(pickle.dumps(expected, protocol=4))).load()
        np.testing.assert_array_equal(expected["tube"], actual["tube"])

    def test_unexpected_pickle_class_is_rejected(self):
        data = pickle.dumps(Path("example"), protocol=4)
        with self.assertRaises(pickle.UnpicklingError):
            AnnotationUnpickler(io.BytesIO(data)).load()

    def test_source_group_strips_only_terminal_clip_suffix(self):
        self.assertEqual(source_group("basketball/v_abc_c12_xyz_c600"), "basketball/v_abc_c12_xyz")
        self.assertNotEqual(source_group("basketball/v_same_c001"), source_group("football/v_same_c001"))

    def test_official_comparison_detects_missing_and_extra_matches(self):
        temp_root = Path(__file__).resolve().parents[1] / ".cache/test-tmp"
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as folder:
            base, reference = Path(folder) / "local", Path(folder) / "reference"
            base.mkdir()
            reference.mkdir()
            (reference / "provenance.json").write_text('{"commit":"fixture"}')
            for split, title in (("train", "Train"), ("valid", "Valid"), ("test", "Test")):
                (reference / f"SoccerNetGames{title}.json").write_text(json.dumps({"league": {"season": ["expected"]}}))
                rows = [{"inputs": [{"path": f"league/season/expected/{half}_224p.mkv"}]} for half in (1, 2)]
                (base / f"{split}.json").write_text(json.dumps({"data": rows}))
            result = compare_soccer_splits(base, reference)
            self.assertEqual(result["splits"]["train"]["missing"], [])
            (base / "train.json").write_text(json.dumps({"data": [{"inputs": [{"path": "league/season/extra/1_224p.mkv"}]}]}))
            result = compare_soccer_splits(base, reference)
            self.assertEqual(result["splits"]["train"]["missing"], ["league/season/expected"])
            self.assertEqual(result["splits"]["train"]["extra"], ["league/season/extra"])


if __name__ == "__main__":
    unittest.main()
