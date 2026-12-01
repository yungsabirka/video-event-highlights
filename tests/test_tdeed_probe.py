"""CPU tests for H10 raw inputs, timing provenance and displacement semantics."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_sai_tdeed_probe as probe


class TDEEDProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.scratch = ROOT / ".cache/test-tdeed-probe"
        cls.scratch.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def values(self):
        probabilities = np.zeros((100, 18))
        probabilities[:, 0] = 1
        return {"class_probabilities": probabilities.tolist(), "displacement_frames": [0.] * 100}

    def test_raw_rgb_and_both_frame_edges_survive_resize(self):
        frames = np.zeros((2, 4, 8, 3), dtype=np.uint8)
        frames[:, :, :4, 0] = 255
        frames[:, :, 4:, 2] = 128
        tensor = probe.pixels_to_tensor(frames, [8, 4])
        self.assertEqual(tuple(tensor.shape), (1, 2, 3, 4, 8))
        self.assertEqual(tensor.dtype, torch.uint8)
        self.assertEqual(int(tensor[0, 0, 0, 0, 0]), 255)
        self.assertEqual(int(tensor[0, 0, 2, 0, -1]), 128)
        self.assertEqual(int(tensor[0, 0, 1].max()), 0)
        with self.assertRaises(ValueError):
            probe.pixels_to_tensor(frames.astype(np.float32), [8, 4])

    def test_displacement_direction_clamping_and_max_aggregation(self):
        values = self.values()
        for index, score, displacement in [(5, .4, 2), (6, .8, 3), (90, .6, -20), (1, .7, 20), (10, .5, -.5)]:
            values["class_probabilities"][index][3] = score
            values["displacement_frames"][index] = displacement
        out = probe.displaced_goal(values)
        self.assertEqual(out[3], .8)
        self.assertEqual(out[99], .6)
        self.assertEqual(out[0], .7)
        self.assertEqual(out[10], .5)
        self.assertEqual(np.count_nonzero(out), 4)

    def test_output_validation_rejects_wrong_shapes_and_nonfinite_logits(self):
        logits, displacement = torch.zeros(1, 100, 18), torch.zeros(1, 100)
        values = probe.output_values(({"im_feat": logits, "displ_feat": displacement}, None))
        self.assertAlmostEqual(values["class_probabilities"][0][3], 1/18, places=6)
        with self.assertRaises(ValueError):
            probe.output_values(({"im_feat": logits[:, :99], "displ_feat": displacement}, None))
        logits[0, 4, 3] = float("nan")
        with self.assertRaises(ValueError):
            probe.output_values(({"im_feat": logits, "displ_feat": displacement}, None))

    def test_precision_comparison_does_not_adopt_fp16_or_claim_quality(self):
        a, b = self.values(), self.values()
        a["class_probabilities"][7][3] = .1
        b["class_probabilities"][7][3] = .2
        b["displacement_frames"][7] = 1
        cases = {"fp32": {"outcome": "complete", "outputs": a}, "fp16": {"outcome": "complete", "outputs": b}}
        result = probe.precision_comparison(cases)
        self.assertTrue(result["available"])
        self.assertFalse(result["precision_adopted"])
        self.assertAlmostEqual(result["max_abs_goal_probability"], .1)
        self.assertEqual(result["rounded_displacement_changed_positions"], 1)
        self.assertAlmostEqual(result["max_abs_displaced_goal_score"], .2)
        cases["fp32"] = {"outcome": "oom"}
        self.assertFalse(probe.precision_comparison(cases)["available"])

    def test_input_schedule_padding_and_source_change_are_not_silently_accepted(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as folder:
            root = Path(folder)
            source = root / "video.mkv"
            source.write_bytes(b"fixture")
            times = [60000 + i*480 for i in range(100)]
            plan = {"dataset_root": ".", "video": {"video_path": "video.mkv", "bytes": source.stat().st_size,
                    "source_mtime_ns": source.stat().st_mtime_ns, "duration_ms": 120000},
                    "budget": {"max_timestamp_error_ms": 40, "decoder_threads": 1, "resize_wh": [8, 4]},
                    "decode_interval_ms": [59760, 107760], "requested_sample_times_ms": times}
            clip = SimpleNamespace(frames=np.zeros((100, 4, 8, 3), dtype=np.uint8), requested_ms=times,
                                   actual_ms=times, padded=[False]*100, decoded_frames=1250)
            with patch.object(probe, "ROOT", root), patch.object(probe, "decode_clip", return_value=clip) as decode:
                tensor, evidence = probe.input_clip(plan)
                self.assertEqual(evidence["shape"], [1, 100, 3, 4, 8])
                self.assertEqual(evidence["max_timestamp_error_ms"], 0)
                self.assertEqual(decode.call_args.kwargs["threads"], 1)
                clip.padded[-1] = True
                with self.assertRaises(ValueError):
                    probe.input_clip(plan)
                clip.padded[-1] = False
                clip.requested_ms = [t+1 for t in times]
                with self.assertRaises(ValueError):
                    probe.input_clip(plan)
                source.write_bytes(b"changed size")
                with self.assertRaisesRegex(ValueError, "video changed"):
                    probe.input_clip(plan)

    def test_identity_includes_precision_and_timing_budget(self):
        plan = {"budget": {"cases": ["fp32", "fp16"], "runtime_cap_seconds": 600}}
        changed = deepcopy(plan)
        changed["budget"]["runtime_cap_seconds"] = 1200
        self.assertNotEqual(probe.identity(plan), probe.identity(changed))
        self.assertEqual(probe.evidence_without_time({"input_sha256": "abc", "decode_resize_seconds": 3.}), {"input_sha256": "abc"})


if __name__ == "__main__":
    unittest.main()
