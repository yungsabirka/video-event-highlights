"""Goal systems of the demo: the parts that need no model, and one check against the frozen experiment files.

The last test runs only where the experiment folders exist (the project folder with ``runs/``); set
``VEH_PROJECT_ROOT`` to that folder when the tests run from another checkout.
"""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

from video_event_highlights.inference import goal

ROOT = Path(os.environ.get("VEH_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
CACHED = ROOT / "runs/sai-goal-confirmation/cache/scores/x3d-binary/half-00.pt"


class ScheduleTests(unittest.TestCase):
    def test_windows_every_second_with_the_last_one_at_the_end(self):
        rows = goal.window_rows("match.mkv", 20500)
        self.assertEqual([(r["start_ms"], r["end_ms"]) for r in rows[:2]], [(0, 8000), (1000, 9000)])
        self.assertEqual((rows[-1]["start_ms"], rows[-1]["end_ms"]), (12500, 20500))
        self.assertEqual({(r["video_path"], r["duration_ms"]) for r in rows}, {("match.mkv", 20500)})
        self.assertEqual(len(goal.window_rows("match.mkv", 2700003, 60000, 180000)), 113)

    def test_short_intervals_are_rejected(self):
        with self.assertRaises(ValueError):
            goal.window_rows("match.mkv", 7999)
        with self.assertRaises(ValueError):
            goal.window_rows("match.mkv", 60000, 10000, 17000)


class ProgressTests(unittest.TestCase):
    def test_fractions_grow_through_the_stages_of_each_system(self):
        for system, stages in (("x3d-audio", ["starting", "audio", "x3d_s", "heads", "selecting", "exporting"]),
                               ("fusion", ["starting", "audio", "resnet18", "x3d_s", "slowfast_r50", "heads",
                                           "selecting", "exporting"])):
            progress, output = goal.Progress(system), io.StringIO()
            with contextlib.redirect_stdout(output):
                for stage in stages:
                    progress(stage, 0, 4)
                    progress(stage, 4, 4)
            lines = [json.loads(line.removeprefix("PROGRESS ")) for line in output.getvalue().splitlines()]
            fractions = [line["fraction"] for line in lines]
            self.assertEqual([line["stage"] for line in lines[::2]], stages)
            self.assertEqual(fractions, sorted(fractions))
            self.assertEqual((fractions[0], fractions[-1]), (0., 0.99))

    def test_the_slow_extractor_gets_most_of_the_bar(self):
        span = goal.Progress("fusion", enabled=False).span
        self.assertGreater(span["slowfast_r50"][1] - span["slowfast_r50"][0], 0.6)
        self.assertGreater(goal.seconds_per_video_second("fusion"), 4 * goal.seconds_per_video_second("x3d-audio"))


class CatalogueTests(unittest.TestCase):
    def test_systems_without_their_files_are_listed_as_missing(self):
        with tempfile.TemporaryDirectory() as temp:
            systems = goal.catalogue(Path(temp))
        self.assertEqual([item["id"] for item in systems], ["x3d-audio", "fusion"])
        for item in systems:
            self.assertFalse(item["available"])
            self.assertEqual(item["missing"], list(goal.SYSTEMS[item["id"]]["requires"]))
            self.assertIsNone(item["threshold"])
            self.assertIsNone(item["reference"])

    def test_the_operating_point_is_read_from_the_frozen_plan(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in goal.SYSTEMS["x3d-audio"]["requires"]:
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_bytes(b"")
            variant = {"method": "hard", "peak_radius": 0, "radius_ms": 6000, "smooth_radius": 1}
            point = {"audio_weight": 0.5, "offset_regressor": None, "thresholds": {goal.PRIMARY: 0.45},
                     "variant": variant}
            plan = {"candidates": {"x3d-binary": {"modes": {"video_plus_audio": point}}}}
            (root / goal.FREEZE).write_text(json.dumps(plan))
            item = goal.catalogue(root)[0]
            self.assertEqual((item["available"], item["threshold"], item["audio_weight"], item["postprocessing"]),
                             (True, 0.45, 0.5, variant))
            self.assertEqual((item["extractors"], item["classes"], item["default"]), (["X3D-S"], ["Goal"], True))
            point["offset_regressor"] = {"path": "x.pt"}        # a point the demo does not implement
            (root / goal.FREEZE).write_text(json.dumps(plan))
            with self.assertRaises(ValueError):
                goal.frozen_point(root, "x3d-audio")


@unittest.skipUnless(CACHED.is_file(), "needs the experiment folders (runs/) of the project")
class FrozenRuleTests(unittest.TestCase):
    """The decision rule of the demo on cached scores of confirmation half 0 gives the reported detections."""

    def test_x3d_audio_rule_reproduces_the_confirmation_match(self):
        import torch

        code = goal.frozen_code(ROOT)
        work = ROOT / "runs/sai-goal-confirmation"
        plan = code.runner.read_json(work / "plan.json")
        report = code.runner.read_json(work / "reports/x3d-binary.json")["results"]["video_plus_audio"]
        first = plan["videos"][0]
        halves = [(i, item) for i, item in enumerate(plan["videos"]) if item["match_id"] == first["match_id"]]
        detections = 0
        for index, item in halves:
            video = code.runner.load_tensor(work / f"cache/scores/x3d-binary/half-{index:02d}.pt")["scores"]
            parts = [code.runner.load_tensor(path) for path in sorted((work / f"cache/audio/half-{index:02d}").glob("*.pt"))]
            sound = torch.cat([part["scores"] for part in parts]).double().numpy()
            usable = torch.cat([part["usable"] for part in parts]).numpy()
            rows = goal.window_rows(item["video_path"], item["duration_ms"])
            self.assertEqual(len(rows), len(video))
            fused, curve, candidates, rule = goal.decide(code, "x3d-audio", rows, {"x3d": video.double().numpy()},
                                                         sound, usable)
            self.assertEqual((rule["mode"], rule["audio_weight"]), ("video_plus_audio", 0.5))
            self.assertEqual(fused.shape, (len(rows), 1))
            self.assertEqual(len(curve), len(rows))
            detections += sum(candidate["score"] >= rule["threshold"] for candidate in candidates)
        counts = report["per_match_primary"][first["match_id"]]
        self.assertEqual(detections, counts["tp"] + counts["fp"])
        self.assertEqual(rule["threshold"], goal.catalogue(ROOT)[0]["threshold"])


if __name__ == "__main__":
    unittest.main()
