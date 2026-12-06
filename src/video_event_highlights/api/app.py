"""Local FastAPI service for the offline highlight demo.

The service runs the frozen Goal systems of
:mod:`video_event_highlights.inference.goal` (``veh analyse-goal``; X3D-S + audio by
default) or the earlier 4-class prototype (``veh analyse-video``) and serves the
browser UI from ``demo/``:

- ``GET  /api/info``                         systems, config and queue state;
- ``GET  /api/videos``                       SoccerNet halves from the official manifests;
- ``GET  /api/videos/info?video=``           duration and size of one video;
- ``PUT  /api/uploads?name=``                upload a video (raw request body);
- ``POST /api/jobs``                         start analysing one video (path, optional interval and system);
- ``GET  /api/jobs``, ``GET /api/jobs/{id}``  status and progress;
- ``POST /api/jobs/{id}/cancel``             stop a queued or running analysis;
- ``GET  /api/jobs/{id}/result``             events, score curve, clips and open-split annotations;
- ``GET  /api/jobs/{id}/clips/{name}``       stream one highlight clip (HTTP range requests);
- ``GET  /api/jobs/{id}/clips/{name}/poster.jpg`` poster frame of a clip.

Run with ``veh serve`` or ``uvicorn video_event_highlights.api.app:create_app --factory``.
The service binds to 127.0.0.1 and processes one video at a time.
Set ``VEH_DEMO_CONFIG`` to use another prototype config (for example a CPU one) and
``VEH_DEMO_DEVICE`` (``auto``, ``cuda`` or ``cpu``) for the Goal systems.
"""

from __future__ import annotations

import os
import secrets
import tomllib
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import __version__
from .jobs import CLIP_NAME, PROTOTYPE, VIDEO_SUFFIXES, JobManager, safe_name
from .results import Library, half_counts, load_result, poster


RESULT_FILES = {"events.json", "window_scores.json", "calibration.json"}


class JobRequest(BaseModel):
    video: str = Field(description="Video path relative to the project root")
    start_seconds: float = Field(0., ge=0)
    duration_seconds: float | None = Field(None, gt=0)
    system: str | None = Field(None, description="x3d-audio (default), fusion or prototype")


def _demo_folder(root: Path) -> Path:
    for candidate in (root / "demo", Path(__file__).resolve().parents[3] / "demo"):
        if (candidate / "index.html").is_file():
            return candidate
    return root / "demo"


def create_app(project_root: Path | None = None, config: Path | None = None,
               manager: JobManager | None = None) -> FastAPI:
    """Build the app. ``project_root`` holds ``configs/``, ``runs/`` and ``.tools/``."""
    root = (project_root or Path.cwd()).resolve()
    config = (config or Path(os.environ.get("VEH_DEMO_CONFIG", "configs/inference.toml")))
    config = (config if config.is_absolute() else root / config).resolve()
    jobs = manager or JobManager(root, config)
    library = Library(root)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        jobs.shutdown()

    app = FastAPI(title="Video Event Highlights", version=__version__, lifespan=lifespan,
                  description="Offline event spotting and highlight export for one local video.")
    app.state.project_root = root
    app.state.jobs = jobs

    def find(job_id: str):
        try:
            return jobs.get(job_id)
        except KeyError:
            raise HTTPException(404, "Unknown analysis") from None

    def job_view(job) -> dict:
        data = job.public()
        data["queue_position"] = jobs.queue_position(job.id)
        data["match"] = library.describe(job.video)
        return data

    @app.middleware("http")
    async def revalidate_ui(request: Request, call_next):
        # The UI files change with the repository; make the browser revalidate them (cheap 304s).
        response = await call_next(request)
        if not request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-cache")
        return response

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/api/info")
    def info() -> dict:
        settings = tomllib.loads(config.read_text(encoding="utf-8")) if config.is_file() else {}
        running = [job.id for job in jobs.list() if job.status == "running"]
        prototype = {"id": PROTOTYPE, "name": "ResNet-18 prototype", "short": "4 classes, early pilot",
                     "description": "Frozen ResNet-18 frame features and the temporal head of the first pilot "
                                    "(64 training windows); video only",
                     "extractors": ["ResNet-18"], "classes": tomllib.loads(
                         (root / "configs/task.toml").read_text(encoding="utf-8"))["task"]["classes"],
                     "default": False, "available": config.is_file(), "missing": [], "reference": None,
                     "seconds_per_video_second": None}
        return {"version": __version__, "config": jobs.relative(config), "device": settings.get("device"),
                "goal_device": os.environ.get("VEH_DEMO_DEVICE", "auto"),
                "systems": [{**item, "default": item["id"] == jobs.default_system} for item in jobs.systems]
                           + [{**prototype, "default": jobs.default_system == PROTOTYPE}],
                "checkpoint_run": settings.get("checkpoint_run"), "window_ms": jobs.window_ms,
                "stride_ms": jobs.stride_ms, "running": running[0] if running else None,
                "queued": sum(job.status == "queued" for job in jobs.list())}

    @app.get("/api/videos")
    def videos() -> list[dict]:
        return library.videos()

    @app.get("/api/videos/info")
    def video_info(video: str) -> dict:
        try:
            path = jobs.resolve_video(video)
            details = jobs.video_info(path)
        except ValueError as error:
            raise HTTPException(400, str(error)) from None
        return {"video": jobs.relative(path), "name": path.name, "size_bytes": path.stat().st_size,
                **details, "match": library.describe(jobs.relative(path))}

    @app.put("/api/uploads")
    async def upload(request: Request, name: str) -> dict:
        filename = safe_name(name)
        if Path(filename).suffix.lower() not in VIDEO_SUFFIXES:
            raise HTTPException(400, "Unsupported video type; use MP4, MKV, MOV, AVI or WebM")
        folder = jobs.demo_dir / "uploads" / secrets.token_hex(6)
        folder.mkdir(parents=True)
        destination = folder / filename
        size = 0
        with destination.open("wb") as handle:
            async for chunk in request.stream():
                handle.write(chunk)
                size += len(chunk)
        if size == 0:
            destination.unlink(); folder.rmdir()
            raise HTTPException(400, "Empty upload")
        try:
            details = jobs.video_info(destination)
        except Exception:
            destination.unlink(); folder.rmdir()
            raise HTTPException(400, "The file is not a readable video") from None
        return {"video": jobs.relative(destination), "name": filename, "size_bytes": size, **details,
                "match": None}

    @app.post("/api/jobs", status_code=201)
    def start(request: JobRequest) -> dict:
        try:
            job = jobs.submit(request.video, request.start_seconds, request.duration_seconds, request.system)
        except ValueError as error:
            raise HTTPException(400, str(error)) from None
        return job_view(job)

    @app.get("/api/jobs")
    def list_jobs() -> list[dict]:
        return [job_view(job) for job in jobs.list()]

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str) -> dict:
        return job_view(find(job_id))

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str) -> dict:
        find(job_id)
        return job_view(jobs.cancel(job_id))

    @app.get("/api/jobs/{job_id}/log", response_class=PlainTextResponse)
    def log(job_id: str) -> str:
        find(job_id)
        path = jobs.job_dir(job_id) / "run.log"
        return path.read_text(encoding="utf-8", errors="replace")[-20000:] if path.is_file() else ""

    @app.get("/api/jobs/{job_id}/result")
    def result(job_id: str) -> dict:
        job = find(job_id)
        folder = jobs.path(job.result_dir)
        if job.status != "done" or not (folder / "events.json").is_file():
            raise HTTPException(409, "The analysis has no result yet")
        data = load_result(folder)
        summary = data["summary"]
        data["annotations"] = library.annotations(job.video, data["classes"], summary["analysis_start_ms"] or 0,
                                                  summary["analysis_end_ms"] or 0)
        model = summary.get("model")
        if model and model.get("live") and data["annotations"] and data["annotations"]["available"]:
            # Open-split SoccerNet half: compare the detections with the annotated goals (+-2.5 s, one to one).
            model["half_counts"] = half_counts(data["events"], data["annotations"]["events"], "Goal",
                                               model.get("tolerance_ms", 2500))
        data["job"] = job_view(job)
        return data

    def clip_path(job_id: str, name: str) -> Path:
        job = find(job_id)
        if not CLIP_NAME.match(name):
            raise HTTPException(404, "Unknown clip")
        path = jobs.path(job.result_dir) / name
        if not path.is_file():
            raise HTTPException(404, "Clip not found")
        return path

    @app.get("/api/jobs/{job_id}/files/{name}")
    def result_file(job_id: str, name: str) -> FileResponse:
        if name not in RESULT_FILES:
            raise HTTPException(404, "Unknown file")
        path = jobs.path(find(job_id).result_dir) / name
        if not path.is_file():
            raise HTTPException(404, "File not found")
        return FileResponse(path, media_type="application/json", filename=name)

    @app.get("/api/jobs/{job_id}/clips/{name}")
    def clip(job_id: str, name: str) -> FileResponse:
        return FileResponse(clip_path(job_id, name), media_type="video/mp4")

    @app.get("/api/jobs/{job_id}/clips/{name}/poster.jpg")
    def clip_poster(job_id: str, name: str, at: float = 0.) -> FileResponse:
        path = clip_path(job_id, name)
        destination = jobs.demo_dir / "posters" / safe_name(job_id) / f"{Path(name).stem}-{round(at * 10)}.jpg"
        try:
            poster(jobs.ffmpeg, path, destination, at)
        except Exception:
            raise HTTPException(500, "Could not read a frame from the clip") from None
        return FileResponse(destination, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})

    demo = _demo_folder(root)
    if demo.is_dir():
        app.mount("/", StaticFiles(directory=demo, html=True), name="demo")
    else:
        @app.get("/", include_in_schema=False)
        def docs_redirect():
            return RedirectResponse("/docs")

    return app
