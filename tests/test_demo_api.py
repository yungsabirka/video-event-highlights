"""Demo server: job queue, progress tracking and result loading, without torch or a GPU.

The analysis subprocess is replaced by a small script that writes the same files
as ``veh analyse-video``, so these tests check the wiring, not the model.
"""

import json
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

from fastapi import HTTPException

from video_event_highlights.api.app import create_app
from video_event_highlights.api.jobs import JobManager, failure_message, safe_name
from video_event_highlights.api.results import Library, load_result

CLASSES = ["Goal", "Substitution", "Corner", "Shots on target"]

FAKE_PIPELINE = textwrap.dedent("""
    import json, sys, time
    from pathlib import Path
    output = Path(sys.argv[1]); mode = sys.argv[2]
    output.mkdir(parents=True)
    (output / "calibration.json").write_text("{}")
    if mode == "fail":
        print("Traceback (most recent call last):", flush=True)
        print("ValueError: Invalid video or analysis interval", flush=True)
        sys.exit(1)
    if mode == "slow":
        time.sleep(30)
    rows = [{"start_ms": s * 1000, "end_ms": s * 1000 + 8000, "scores": [0.9 if s == 5 else 0.1, 0.0, 0.0, 0.0]}
            for s in range(13)]
    print(f"analysed 13/13 windows", flush=True)
    (output / "clip-001.mp4").write_bytes(b"not really a video")
    events = [{"class": "Goal", "timestamp_ms": 9000.0, "score": 0.9}]
    report = {"ok": True, "prototype": "test", "classes": %(classes)r, "events": events,
              "clips": [{"start_ms": 0, "end_ms": 19000.0, "event_indices": [0], "file": "clip-001.mp4",
                         "actual_duration_ms": 19000}],
              "windows": 13, "analysis_start_ms": 0, "analysis_end_ms": 20000, "thresholds": [0.5] * 4,
              "elapsed_seconds": 1.0, "timing_seconds": {"export": 0.2, "postprocess": 0.0}}
    (output / "window_scores.json").write_text(json.dumps(rows))
    (output / "events.json").write_text(json.dumps(report))
""") % {"classes": CLASSES}


def fake_command(mode):
    def command(root, config, video, output, job):
        return [sys.executable, "-c", FAKE_PIPELINE, str(output), mode]
    return command


class FakeProbeManager(JobManager):
    def video_info(self, path):
        return {"duration_ms": 20000, "audio": False, "width": 398, "height": 224}


def make_root(base: Path) -> Path:
    (base / "configs").mkdir()
    (base / "configs/task.toml").write_text("[window]\nduration_ms = 8000\ninference_stride_ms = 1000\n")
    (base / "videos").mkdir()
    (base / "videos/match.mp4").write_bytes(b"\0")
    return base


def wait_for(manager, job_id, timeout=30.):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = manager.get(job_id)
        if job.status not in ("queued", "running"):
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


class HelperTests(unittest.TestCase):
    def test_safe_name_drops_paths_and_odd_characters(self):
        self.assertEqual(safe_name("..\\..\\evil/match one.mp4"), "match one.mp4")
        self.assertEqual(safe_name("a<b>|c.mkv"), "a_b_c.mkv")
        self.assertEqual(safe_name("..."), "video")

    def test_failure_message_prefers_the_exception_line(self):
        tail = ["Traceback (most recent call last):", '  File "x.py"', "ValueError: Training cache changed", ""]
        self.assertEqual(failure_message(tail, 1), "ValueError: Training cache changed")
        self.assertEqual(failure_message([], 3), "Analysis exited with code 3")


class JobManagerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = make_root(Path(self.temp.name))

    def tearDown(self):
        self.temp.cleanup()

    def manager(self, mode):
        return FakeProbeManager(self.root, self.root / "configs/inference.toml", command=fake_command(mode),
                                poll_seconds=0.05)

    def test_successful_job_reports_windows_clips_and_result(self):
        manager = self.manager("ok")
        job = manager.submit("videos/match.mp4", 0., None)
        self.assertEqual(job.windows_total, 13)
        self.assertEqual(job.result_dir, f"outputs/demo/jobs/{job.id}/result")
        job = wait_for(manager, job.id)
        self.assertEqual((job.status, job.progress, job.windows_done, job.clips_done), ("done", 1., 13, 1))
        record = json.loads((manager.job_dir(job.id) / "job.json").read_text(encoding="utf-8"))
        self.assertEqual(record["status"], "done")
        self.assertIn("analysed 13/13 windows", (manager.job_dir(job.id) / "run.log").read_text(encoding="utf-8"))
        self.assertGreater(manager.window_rate, 0)
        # A new server process lists the finished job again.
        self.assertEqual(self.manager("ok").get(job.id).status, "done")

    def test_failed_job_keeps_the_error(self):
        manager = self.manager("fail")
        job = wait_for(manager, manager.submit("videos/match.mp4").id)
        self.assertEqual(job.status, "failed")
        self.assertEqual(job.error, "ValueError: Invalid video or analysis interval")

    def test_cancel_stops_a_running_job(self):
        manager = self.manager("slow")
        job = manager.submit("videos/match.mp4")
        deadline = time.time() + 10
        while manager.get(job.id).status != "running" and time.time() < deadline:
            time.sleep(0.05)
        manager.cancel(job.id)
        self.assertEqual(wait_for(manager, job.id).status, "cancelled")

    def test_rejects_videos_outside_the_project_and_bad_intervals(self):
        manager = self.manager("ok")
        outside = Path(self.temp.name).parent / "elsewhere.mp4"
        with self.assertRaises(ValueError):
            manager.submit(str(outside))
        with self.assertRaises(ValueError):
            manager.submit("videos/missing.mp4")
        with self.assertRaises(ValueError):
            manager.submit("videos/match.mp4", 25.)
        with self.assertRaises(ValueError):
            manager.submit("videos/match.mp4", 0., -1.)

    def test_evaluated_results_in_outputs_are_listed_with_their_model(self):
        folder = self.root / "outputs/sai41-01-example-h1"
        folder.mkdir(parents=True)
        model = {"name": "slowfast-binary", "half_counts": {"tp": 1, "fp": 0, "fn": 0}}
        (folder / "events.json").write_text(json.dumps({
            "ok": True, "model": model, "video": str(self.root / "videos/match.mp4"), "classes": ["Goal"],
            "events": [], "clips": [], "windows": 1, "analysis_start_ms": 0, "analysis_end_ms": 8000}))
        (folder / "window_scores.json").write_text(json.dumps([{"start_ms": 0, "end_ms": 8000, "scores": [0.2]}]))
        job = self.manager("ok").get("earlier-sai41-01-example-h1")
        self.assertEqual((job.status, job.origin, job.video), ("done", "earlier", "videos/match.mp4"))
        self.assertEqual(load_result(folder)["summary"]["model"], model)

    def test_unfinished_jobs_are_marked_interrupted_on_restart(self):
        folder = self.root / "outputs/demo/jobs/old"
        folder.mkdir(parents=True)
        (folder / "job.json").write_text(json.dumps({"id": "old", "video": "videos/match.mp4", "video_name": "match.mp4",
                                                     "result_dir": "x", "created": 1., "status": "running"}))
        job = self.manager("ok").get("old")
        self.assertEqual((job.status, job.stage), ("failed", "interrupted"))

    def test_app_serves_result_and_validates_clip_names(self):
        manager = self.manager("ok")
        app = create_app(self.root, manager=manager)
        job = wait_for(manager, manager.submit("videos/match.mp4").id)
        endpoints = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}
        result = endpoints["/api/jobs/{job_id}/result"](job.id)
        self.assertEqual(result["classes"], CLASSES)
        self.assertEqual(result["events"][0]["clip"], "clip-001.mp4")
        self.assertEqual(result["clips"][0]["top_class"], "Goal")
        self.assertEqual(len(result["curve"]["t_ms"]), 13)
        self.assertIsNone(result["annotations"])   # not a SoccerNet video
        response = endpoints["/api/jobs/{job_id}/clips/{name}"](job.id, "clip-001.mp4")
        self.assertTrue(str(response.path).endswith("clip-001.mp4"))
        for name in ("../events.json", "events.json", "clip-1.mp4"):
            with self.assertRaises(HTTPException):
                endpoints["/api/jobs/{job_id}/clips/{name}"](job.id, name)
        with self.assertRaises(HTTPException):
            endpoints["/api/jobs/{job_id}/result"]("missing")


class LibraryTests(unittest.TestCase):
    def test_test_split_annotations_stay_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / "SoccerNet/videos-224p"
            for split, game in (("valid", "2015-04-11 - 19-30 Burnley 0 - 1 Arsenal"),
                                ("test", "2015-05-17 - 18-00 Manchester United 1 - 1 Arsenal")):
                video = base / "england_epl/2014-2015" / game / "1_224p.mkv"
                video.parent.mkdir(parents=True)
                video.write_bytes(b"\0")
                events = [{"label": "Goal", "position_ms": 5000}, {"label": "Foul", "position_ms": 6000}]
                (base / f"{split}.json").write_text(json.dumps({"data": [
                    {"inputs": [{"path": f"england_epl/2014-2015/{game}/1_224p.mkv"}], "events": events}]}))
            library = Library(root)
            videos = {item["split"]: item for item in library.videos()}
            self.assertEqual(videos["valid"]["title"], "Burnley – Arsenal")
            self.assertEqual((videos["valid"]["score"], videos["valid"]["half"]), ("0–1", 1))
            self.assertEqual(videos["valid"]["league"], "Premier League")
            shown = library.annotations(videos["valid"]["video"], CLASSES, 0, 10000)
            self.assertEqual(shown["events"], [{"class": "Goal", "timestamp_ms": 5000}])
            closed = library.annotations(videos["test"]["video"], CLASSES, 0, 10000)
            self.assertEqual((closed["available"], closed["events"]), (False, []))


if __name__ == "__main__":
    unittest.main()
