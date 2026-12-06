"""Background analysis jobs for the local demo server.

One worker thread runs one analysis subprocess per job, one video at a time.
Torch and CUDA therefore stay out of the web server process, and a failed
analysis cannot take the UI down.

A job runs one of the systems of :mod:`video_event_highlights.inference.goal`
(``veh analyse-goal``: frozen Goal systems with audio) or the earlier 4-class
prototype (``veh analyse-video``, system ``prototype``).

The Goal pipeline prints ``PROGRESS {json}`` lines with its stage and the share
of the work done. The prototype pipeline is used unchanged; its progress is
read from what it already produces:

- ``calibration.json`` is written right before the sliding-window loop starts;
- ``analysed i/N windows`` is printed every 128 windows;
- ``clip-NNN.mp4`` files appear while highlight clips are exported;
- ``events.json`` and ``window_scores.json`` are written at the end.

Between those signals the progress is extrapolated from the measured window rate.

Layout under ``outputs/demo/``::

    jobs/<job_id>/job.json      job record (status, interval, timings)
    jobs/<job_id>/run.log       pipeline stdout/stderr
    jobs/<job_id>/result/       the analyse-video output folder
    uploads/<token>/<name>      uploaded videos
    posters/<job_id>/*.jpg      clip poster frames (cache)
"""

from __future__ import annotations

import json
import os
import queue
import re
import secrets
import subprocess
import sys
import threading
import time
import tomllib
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from ..inference.events import windows
from ..inference.goal import DEFAULT_SYSTEM, STRIDE_MS, SYSTEMS, WINDOW_MS, catalogue
from ..video.export import probe

VIDEO_SUFFIXES = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}
CLIP_NAME = re.compile(r"^clip-\d{3}\.mp4$")
PROGRESS_LINE = re.compile(r"analysed (\d+)/(\d+) windows")
GOAL_PROGRESS = "PROGRESS "
PROTOTYPE = "prototype"
ACTIVE = ("queued", "running")
# Goal pipeline stage -> (stage shown in the UI, what is being counted).
GOAL_STAGES = {"starting": ("starting", None), "audio": ("audio", "audio windows"),
               "resnet18": ("video", "ResNet-18 frames"), "x3d_s": ("video", "X3D-S clips"),
               "slowfast_r50": ("video", "SlowFast-R50 clips"), "heads": ("video", None),
               "selecting": ("selecting", None), "exporting": ("exporting", "clips")}

# Share of the progress bar given to each stage.
ANALYSE_FROM, ANALYSE_TO, EXPORT_TO = 0.05, 0.86, 0.985


@dataclass
class Job:
    id: str
    video: str                       # path relative to the project root when possible
    video_name: str
    result_dir: str                  # analyse-video output folder, relative to the project root
    created: float
    start_seconds: float = 0.
    duration_seconds: float | None = None
    video_duration_ms: int | None = None
    status: str = "queued"           # queued | running | done | failed | cancelled
    system: str = PROTOTYPE          # prototype | a key of inference.goal.SYSTEMS
    stage: str = "queued"            # queued | starting | audio | video | analysing | selecting | exporting | finishing | done
    detail: str | None = None        # Goal systems: what the current stage counts, e.g. "X3D-S clips"
    unit_done: int = 0
    unit_total: int = 0
    progress: float = 0.
    windows_total: int | None = None
    windows_done: int = 0
    clips_done: int = 0
    eta_seconds: float | None = None
    started: float | None = None
    finished: float | None = None
    error: str | None = None
    origin: str = "demo"             # demo | earlier (an existing analyse-video folder, read-only)
    # Runtime-only fields, not persisted.
    _loop_started: float | None = field(default=None, repr=False)
    _last_report: tuple[int, float] | None = field(default=None, repr=False)
    _goal: dict | None = field(default=None, repr=False)
    _cancel: bool = field(default=False, repr=False)

    def public(self) -> dict:
        data = {name: value for name, value in asdict(self).items() if not name.startswith("_")}
        now = self.finished or time.time()
        data["elapsed_seconds"] = now - self.started if self.started else None
        return data


def new_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)


def safe_name(name: str) -> str:
    """Keep a readable file name without path parts or shell-hostile characters."""
    stem = Path(name.replace("\\", "/")).name
    cleaned = re.sub(r"[^\w.\- ]+", "_", stem, flags=re.UNICODE).strip(" .")
    return cleaned[:120] or "video"


def write_json_atomic(path: Path, value) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def pipeline_command(root: Path, config: Path, video: Path, output: Path, job: Job) -> list[str]:
    """The analysis call for one job, run with the server's interpreter."""
    command = [sys.executable, "-m", "video_event_highlights"]
    if job.system == PROTOTYPE:
        command += ["analyse-video", str(video), "--config", str(config)]
    else:
        command += ["analyse-goal", str(video), "--system", job.system,
                    "--device", os.environ.get("VEH_DEMO_DEVICE", "auto")]
    command += ["--project-root", str(root), "--output", str(output),
                "--start-seconds", repr(float(job.start_seconds))]
    if job.duration_seconds:
        command += ["--duration-seconds", repr(float(job.duration_seconds))]
    return command


class JobManager:
    """Queue of analysis jobs processed by a single background worker."""

    def __init__(self, root: Path, config: Path, demo_dir: Path | None = None,
                 command: Callable[..., list[str]] = pipeline_command, poll_seconds: float = 0.5):
        self.root = root
        self.config = config
        self.demo_dir = demo_dir or root / "outputs/demo"
        self.command = command
        self.poll_seconds = poll_seconds
        self.ffprobe = root / ".tools/ffmpeg/bin/ffprobe.exe"
        self.ffmpeg = root / ".tools/ffmpeg/bin/ffmpeg.exe"
        if sys.platform != "win32":
            self.ffprobe, self.ffmpeg = self.ffprobe.with_suffix(""), self.ffmpeg.with_suffix("")
        task = tomllib.loads((root / "configs/task.toml").read_text(encoding="utf-8"))
        self.window_ms = task["window"]["duration_ms"]
        self.stride_ms = task["window"]["inference_stride_ms"]
        self.systems = catalogue(root)
        ready = [item["id"] for item in self.systems if item["available"]]
        self.default_system = DEFAULT_SYSTEM if DEFAULT_SYSTEM in ready else (ready[0] if ready else PROTOTYPE)
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        self.queue: queue.Queue[str] = queue.Queue()
        self.process: subprocess.Popen | None = None
        self.window_rate: float | None = None   # windows per second measured on the last job
        self._worker: threading.Thread | None = None
        self._stopping = threading.Event()
        self._load()

    # --- paths ---

    def path(self, relative: str) -> Path:
        candidate = Path(relative)
        return candidate if candidate.is_absolute() else self.root / candidate

    def relative(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.root).as_posix()
        except ValueError:
            return str(path.resolve())

    def job_dir(self, job_id: str) -> Path:
        return self.demo_dir / "jobs" / job_id

    def resolve_video(self, video: str) -> Path:
        """Accept only existing video files inside the project folder."""
        path = self.path(video).resolve()
        try:
            path.relative_to(self.root)
        except ValueError:
            raise ValueError("Video must be inside the project folder") from None
        if path.suffix.lower() not in VIDEO_SUFFIXES or not path.is_file():
            raise ValueError(f"Video not found: {video}")
        return path

    # --- persistence ---

    def _load(self) -> None:
        for record in sorted((self.demo_dir / "jobs").glob("*/job.json")):
            try:
                data = json.loads(record.read_text(encoding="utf-8"))
                job = Job(**{name: value for name, value in data.items() if not name.startswith("_")
                             and name in Job.__dataclass_fields__})
            except (OSError, ValueError, TypeError):
                continue
            if job.status in ACTIVE:
                job.status, job.stage = "failed", "interrupted"
                job.error = "The server stopped before this analysis finished."
                self._save(job)
            self.jobs[job.id] = job
        for events in sorted((self.root / "outputs").glob("*/events.json")):
            folder = events.parent
            if folder.parent == self.demo_dir or not (folder / "window_scores.json").is_file():
                continue
            try:
                report = json.loads(events.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not report.get("ok") or "clips" not in report or not ("prototype" in report or "model" in report):
                continue
            video = Path(report.get("video", ""))
            job = Job(id=f"earlier-{folder.name}", video=self.relative(video) if video.name else "",
                      video_name=video.name, result_dir=self.relative(folder), created=events.stat().st_mtime,
                      start_seconds=report.get("analysis_start_ms", 0) / 1000,
                      duration_seconds=(report["analysis_end_ms"] - report["analysis_start_ms"]) / 1000,
                      video_duration_ms=report.get("video_duration_ms"), status="done", stage="done",
                      progress=1., windows_total=report.get("windows"), windows_done=report.get("windows", 0),
                      clips_done=len(report["clips"]), origin="earlier", finished=events.stat().st_mtime)
            self.jobs[job.id] = job

    def _save(self, job: Job) -> None:
        if job.origin != "demo":
            return
        folder = self.job_dir(job.id)
        folder.mkdir(parents=True, exist_ok=True)
        write_json_atomic(folder / "job.json", job.public())

    # --- public API ---

    def video_info(self, path: Path) -> dict:
        return probe(path, self.ffprobe)

    def submit(self, video: str, start_seconds: float = 0., duration_seconds: float | None = None,
               system: str | None = None) -> Job:
        path = self.resolve_video(video)
        system = system or self.default_system
        if system != PROTOTYPE and system not in SYSTEMS:
            raise ValueError(f"Unknown system: {system}")
        missing = next((item["missing"] for item in self.systems if item["id"] == system), [])
        if missing:
            raise ValueError("This system is not installed here; missing " + ", ".join(missing))
        if start_seconds < 0 or duration_seconds is not None and duration_seconds <= 0:
            raise ValueError("Invalid analysis interval")
        info = self.video_info(path)
        start_ms = round(start_seconds * 1000)
        if start_ms >= info["duration_ms"]:
            raise ValueError("Start is beyond the end of the video")
        end_ms = info["duration_ms"] if not duration_seconds else min(info["duration_ms"], start_ms + round(duration_seconds * 1000))
        if system != PROTOTYPE and end_ms - start_ms < WINDOW_MS:
            raise ValueError("The Goal systems need at least 8 seconds of video")
        window, stride = (self.window_ms, self.stride_ms) if system == PROTOTYPE else (WINDOW_MS, STRIDE_MS)
        job_id = new_id()
        job = Job(id=job_id, video=self.relative(path), video_name=path.name,
                  result_dir=self.relative(self.job_dir(job_id) / "result"), created=time.time(),
                  start_seconds=start_seconds, duration_seconds=duration_seconds,
                  video_duration_ms=info["duration_ms"], system=system,
                  windows_total=len(windows(start_ms, end_ms, window, stride)))
        with self.lock:
            self.jobs[job.id] = job
            self._save(job)
        self.queue.put(job.id)
        self._ensure_worker()
        return job

    def cancel(self, job_id: str) -> Job:
        with self.lock:
            job = self.jobs[job_id]
            if job.status not in ACTIVE:
                return job
            job._cancel = True
            if job.status == "queued":
                job.status, job.stage, job.finished = "cancelled", "cancelled", time.time()
                self._save(job)
            elif self.process is not None:
                self.process.terminate()
        return job

    def list(self) -> list[Job]:
        with self.lock:
            return sorted(self.jobs.values(), key=lambda job: job.created, reverse=True)

    def get(self, job_id: str) -> Job:
        with self.lock:
            return self.jobs[job_id]

    def queue_position(self, job_id: str) -> int:
        """1 for the next job to run; 0 when the job is not waiting."""
        waiting = [job for job in self.list()[::-1] if job.status == "queued"]
        ids = [job.id for job in waiting]
        return ids.index(job_id) + 1 if job_id in ids else 0

    def shutdown(self) -> None:
        self._stopping.set()
        process = self.process
        if process is not None and process.poll() is None:
            process.terminate()

    # --- worker ---

    def _ensure_worker(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._work, name="veh-demo-worker", daemon=True)
            self._worker.start()

    def _work(self) -> None:
        while not self._stopping.is_set():
            try:
                job_id = self.queue.get(timeout=1.)
            except queue.Empty:
                continue
            job = self.jobs.get(job_id)
            if job is None or job.status != "queued":
                continue
            try:
                self._run(job)
            except Exception as error:   # keep the worker alive for the next job
                with self.lock:
                    job.status, job.stage, job.finished = "failed", "failed", time.time()
                    job.error = f"{type(error).__name__}: {error}"
                    self._save(job)

    def _run(self, job: Job) -> None:
        folder = self.job_dir(job.id)
        folder.mkdir(parents=True, exist_ok=True)
        output = self.path(job.result_dir)
        command = self.command(self.root, self.config, self.path(job.video), output, job)
        environment = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8",
                       "MLFLOW_DISABLE_TELEMETRY": "true",
                       "MLFLOW_DISABLE_AGENT_HINT": "1"}
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        with self.lock:
            if job._cancel:
                return
            job.status, job.stage, job.started, job.progress = "running", "starting", time.time(), 0.01
            self._save(job)
            log = (folder / "run.log").open("w", encoding="utf-8")
            self.process = subprocess.Popen(command, cwd=self.root, env=environment, stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                            errors="replace", creationflags=flags)
        process = self.process
        tail: list[str] = []

        def read() -> None:
            for line in process.stdout:
                log.write(line); log.flush()
                if line.startswith(GOAL_PROGRESS):
                    try:
                        report = json.loads(line[len(GOAL_PROGRESS):])
                    except ValueError:
                        continue
                    with self.lock:
                        job._goal = {**report, "at": time.time()}
                    continue
                tail.append(line.rstrip()); del tail[:-40]
                match = PROGRESS_LINE.search(line)
                if match:
                    with self.lock:
                        job._last_report = (int(match[1]), time.time())
                        job.windows_total = int(match[2])

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        try:
            while process.poll() is None:
                self._observe(job, output)
                self._stopping.wait(self.poll_seconds)
            reader.join(timeout=5)
        finally:
            log.close()
            process.stdout.close()
        with self.lock:
            self.process = None
            job.finished = time.time()
            job.eta_seconds = None
            if job._cancel:
                job.status, job.stage = "cancelled", "cancelled"
            elif process.returncode == 0 and (output / "events.json").is_file():
                report = json.loads((output / "events.json").read_text(encoding="utf-8"))
                job.status, job.stage, job.progress, job.detail = "done", "done", 1., None
                job.windows_done = job.windows_total = report.get("windows", job.windows_total)
                job.clips_done = len(report.get("clips", []))
                # Wall-clock window loop = pipeline time after calibration minus selection and export.
                timings = report.get("timing_seconds", {})
                loop_seconds = report.get("elapsed_seconds", 0.) - timings.get("export", 0.) - timings.get("postprocess", 0.)
                if job.system == PROTOTYPE and job.windows_total and loop_seconds > 0:
                    self.window_rate = job.windows_total / loop_seconds
            else:
                job.status, job.stage = "failed", "failed"
                job.error = failure_message(tail, process.returncode)
            self._save(job)

    def _observe(self, job: Job, output: Path) -> None:
        """Update stage, progress and ETA from the files the pipeline has written so far."""
        now = time.time()
        with self.lock:
            stage = job.stage
            if job._loop_started is None and (output / "calibration.json").is_file():
                job._loop_started = now
            clips = len([path for path in output.glob("clip-*.mp4")]) if output.is_dir() else 0
            total = job.windows_total or 1
            if job.system != PROTOTYPE:
                self._observe_goal(job, output, now)
                return
            if (output / "events.json").is_file():
                stage, job.progress, job.windows_done = "finishing", 0.99, total
                job.clips_done = clips
            elif clips:
                # A clip file exists while FFmpeg writes it; count finished ones.
                job.clips_done = max(0, clips - 1)
                job.windows_done = total
                stage = "exporting"
                job.progress = EXPORT_TO - (EXPORT_TO - ANALYSE_TO) * 0.8 ** clips
                job.eta_seconds = None
            elif job._loop_started is not None:
                started = job._loop_started
                rate = None
                if job._last_report and job._last_report[1] > started:
                    done, at = job._last_report
                    rate = done / (at - started)
                    estimate = done + rate * (now - at)
                elif self.window_rate:
                    rate = self.window_rate
                    estimate = rate * (now - started)
                else:
                    estimate = None
                if estimate is None:
                    stage, job.progress = "analysing", ANALYSE_FROM
                else:
                    job.windows_done = min(total, int(estimate))
                    stage = "analysing" if job.windows_done < total else "selecting"
                    job.progress = ANALYSE_FROM + (ANALYSE_TO - ANALYSE_FROM) * job.windows_done / total
                    job.eta_seconds = (total - job.windows_done) / rate if rate else None
            else:
                job.progress = min(ANALYSE_FROM, 0.01 + (now - (job.started or now)) / 400)
            if stage != job.stage:
                job.stage = stage
                self._save(job)

    def _observe_goal(self, job: Job, output: Path, now: float) -> None:
        """Stage, progress and ETA of a Goal job from its last ``PROGRESS`` line (called with the lock held)."""
        report = job._goal
        if report is None:      # still importing torch and the experiment code
            job.progress = min(0.03, 0.005 + (now - (job.started or now)) / 600)
            return
        stage, detail = GOAL_STAGES.get(report.get("stage"), ("video", None))
        fraction = min(0.99, max(job.progress, float(report.get("fraction", 0.))))
        done, total = int(report.get("done", 0)), int(report.get("total", 0))
        if (output / "events.json").is_file():
            stage, detail, fraction = "finishing", None, 0.99
        job.progress, job.detail, job.unit_done, job.unit_total = fraction, detail, done, total
        if stage == "exporting":
            job.clips_done = done
        elif stage in ("audio", "video"):
            # Share of the audio + video work, expressed in windows of the analysed interval.
            job.windows_done = int((job.windows_total or 0) * min(1., max(0., (fraction - 0.03) / 0.90)))
        else:
            job.windows_done = job.windows_total or 0 if stage != "starting" else 0
        elapsed = now - (job.started or now)
        job.eta_seconds = elapsed * (1 - fraction) / fraction if fraction >= 0.06 and stage != "finishing" else None
        if stage != job.stage:
            job.stage = stage
            self._save(job)


def failure_message(tail: list[str], returncode: int | None) -> str:
    """The most useful line of a failed run: the exception line of a traceback if present."""
    for line in reversed(tail):
        if re.match(r"^\w+(\.\w+)*(Error|Exception|Exit)\b", line):
            return line[:500]
    meaningful = [line for line in tail if line.strip()]
    return (meaningful[-1][:500] if meaningful else f"Analysis exited with code {returncode}")
