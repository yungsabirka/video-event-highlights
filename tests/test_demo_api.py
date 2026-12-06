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
from video_event_highlights.api.jobs import Job, JobManager, failure_message, pipeline_command, safe_name
from video_event_highlights.api.results import Library, half_counts, load_result
from video_event_highlights.inference import goal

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


# Stands in for ``veh analyse-goal``: the same PROGRESS lines and result files, no model.
FAKE_GOAL = textwrap.dedent("""
    import json, sys, time
    from pathlib import Path
    output = Path(sys.argv[1]); output.mkdir(parents=True)
    def progress(stage, done, total, fraction):
        print("PROGRESS " + json.dumps({"stage": stage, "done": done, "total": total, "fraction": fraction}), flush=True)
    progress("starting", 0, 0, 0.0)
    progress("audio", 13, 13, 0.1)
    progress("x3d_s", 32, 64, 0.5)
    time.sleep(0.6)
    progress("exporting", 1, 1, 0.99)
    rows = [{"start_ms": s * 1000, "end_ms": s * 1000 + 8000, "scores": [0.9 if s == 5 else 0.1], "fused": 0.5,
             "audio": 0.2, "audio_usable": True, "video": {"x3d": 0.6}} for s in range(13)]
    (output / "clip-001.mp4").write_bytes(b"not really a video")
    report = {"ok": True, "classes": ["Goal"], "events": [{"class": "Goal", "timestamp_ms": 9000.0, "score": 0.9}],
              "model": {"system": "x3d-audio", "name": "X3D-S + audio", "live": True, "threshold": 0.45,
                        "tolerance_ms": 2500},
              "clips": [{"start_ms": 0, "end_ms": 19000.0, "event_indices": [0], "file": "clip-001.mp4",
                         "actual_duration_ms": 19000}],
              "windows": 13, "analysis_start_ms": 0, "analysis_end_ms": 20000, "thresholds": [0.45],
              "elapsed_seconds": 1.0, "timing_seconds": {"x3d_s": 0.6, "export": 0.2}}
    (output / "window_scores.json").write_text(json.dumps(rows))
    (output / "events.json").write_text(json.dumps(report))
""")


def fake_goal_command(root, config, video, output, job):
    return [sys.executable, "-c", FAKE_GOAL, str(output)]


def install_x3d_audio(root: Path) -> None:
    """The files the X3D-S + audio system looks for, with a small frozen operating point."""
    for name in goal.SYSTEMS["x3d-audio"]["requires"]:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(b"")
    point = {"audio_weight": 0.5, "offset_regressor": None, "thresholds": {goal.PRIMARY: 0.45},
             "variant": {"method": "hard", "peak_radius": 0, "radius_ms": 6000, "smooth_radius": 1}}
    (root / goal.FREEZE).write_text(json.dumps({"candidates": {"x3d-binary": {"modes": {"video_plus_audio": point}}}}))


def fake_command(mode):
    def command(root, config, video, output, job):
        return [sys.executable, "-c", FAKE_PIPELINE, str(output), mode]
    return command


class FakeProbeManager(JobManager):
    def video_info(self, path):
        return {"duration_ms": 20000, "audio": False, "width": 398, "height": 224}


def make_root(base: Path) -> Path:
    (base / "configs").mkdir()
    (base / "configs/task.toml").write_text(
        f"[task]\nclasses = {json.dumps(CLASSES)}\n[window]\nduration_ms = 8000\ninference_stride_ms = 1000\n")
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


class GoalSystemTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = make_root(Path(self.temp.name))

    def tearDown(self):
        self.temp.cleanup()

    def manager(self):
        return FakeProbeManager(self.root, self.root / "configs/inference.toml", command=fake_goal_command,
                                poll_seconds=0.02)

    def test_without_the_frozen_files_the_prototype_stays_the_default(self):
        manager = self.manager()
        self.assertEqual(manager.default_system, "prototype")
        self.assertEqual([(item["id"], item["available"]) for item in manager.systems],
                         [("x3d-audio", False), ("fusion", False)])
        with self.assertRaisesRegex(ValueError, "not installed"):
            manager.submit("videos/match.mp4", system="x3d-audio")
        with self.assertRaisesRegex(ValueError, "Unknown system"):
            manager.submit("videos/match.mp4", system="other")

    def test_goal_job_follows_the_progress_lines(self):
        install_x3d_audio(self.root)
        manager = self.manager()
        self.assertEqual(manager.default_system, "x3d-audio")
        with self.assertRaisesRegex(ValueError, "at least 8 seconds"):
            manager.submit("videos/match.mp4", 15., None)
        job = manager.submit("videos/match.mp4")
        self.assertEqual((job.system, job.windows_total), ("x3d-audio", 13))
        seen, deadline = set(), time.time() + 30
        while manager.get(job.id).status in ("queued", "running") and time.time() < deadline:
            current = manager.get(job.id)
            seen.add((current.stage, current.detail, current.unit_done, current.unit_total))
            time.sleep(0.01)
        self.assertIn(("video", "X3D-S clips", 32, 64), seen)
        job = wait_for(manager, job.id)
        self.assertEqual((job.status, job.progress, job.windows_done, job.clips_done, job.detail),
                         ("done", 1., 13, 1, None))
        self.assertIsNone(manager.window_rate)      # the prototype's window rate is not taken from Goal runs
        self.assertEqual(json.loads((manager.job_dir(job.id) / "job.json").read_text(encoding="utf-8"))["system"],
                         "x3d-audio")

    def test_info_lists_the_systems_and_the_result_keeps_the_model(self):
        install_x3d_audio(self.root)
        manager = self.manager()
        app = create_app(self.root, manager=manager)
        endpoints = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}
        systems = {item["id"]: item for item in endpoints["/api/info"]()["systems"]}
        self.assertEqual(list(systems), ["x3d-audio", "fusion", "prototype"])
        self.assertEqual((systems["x3d-audio"]["default"], systems["x3d-audio"]["threshold"],
                          systems["x3d-audio"]["audio_weight"]), (True, 0.45, 0.5))
        self.assertFalse(systems["fusion"]["available"])
        self.assertEqual(systems["prototype"]["classes"], CLASSES)
        job = wait_for(manager, manager.submit("videos/match.mp4", system="x3d-audio").id)
        result = endpoints["/api/jobs/{job_id}/result"](job.id)
        self.assertEqual((result["classes"], result["summary"]["model"]["threshold"]), (["Goal"], 0.45))
        self.assertEqual(result["events"][0]["clip"], "clip-001.mp4")
        self.assertNotIn("half_counts", result["summary"]["model"])   # not an annotated SoccerNet half

    def test_pipeline_command_selects_the_pipeline_by_system(self):
        root, video = Path("project"), Path("project/videos/match.mp4")
        job = Job(id="j", video="videos/match.mp4", video_name="match.mp4", result_dir="out", created=0.,
                  start_seconds=60., duration_seconds=120., system="fusion")
        command = pipeline_command(root, root / "configs/inference.toml", video, root / "out", job)
        self.assertEqual(command[3:7], ["analyse-goal", str(video), "--system", "fusion"])
        self.assertEqual(command[-4:], ["--start-seconds", "60.0", "--duration-seconds", "120.0"])
        job.system = "prototype"
        command = pipeline_command(root, root / "configs/inference.toml", video, root / "out", job)
        self.assertEqual(command[3:6], ["analyse-video", str(video), "--config"])

    def test_half_counts_match_each_goal_once(self):
        truth = [{"class": "Goal", "timestamp_ms": 10000}, {"class": "Goal", "timestamp_ms": 60000},
                 {"class": "Corner", "timestamp_ms": 30000}]
        events = [{"class": "Goal", "timestamp_ms": 11000., "score": 0.9},     # hit
                  {"class": "Goal", "timestamp_ms": 9000., "score": 0.8},      # second detection of the same goal
                  {"class": "Goal", "timestamp_ms": 30000., "score": 0.7}]     # nothing annotated as Goal here
        self.assertEqual(half_counts(events, truth, "Goal", 2500), {"tp": 1, "fp": 2, "fn": 1})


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
