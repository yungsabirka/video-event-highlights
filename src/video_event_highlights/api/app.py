"""Local FastAPI service for the offline highlight demo.

Only the skeleton is here. The demo will add, on top of
:func:`video_event_highlights.inference.pipeline.analyse_video`:

- ``POST /jobs``: start analysing one local video (path + optional interval);
- ``GET /jobs/{job_id}``: status, detected events and exported clips;
- ``GET /jobs/{job_id}/clips/{name}``: stream one highlight clip;
- static files for the browser UI in ``demo/``.

Run with ``veh serve`` or ``uvicorn video_event_highlights.api.app:create_app --factory``.
The service binds to 127.0.0.1 and processes one video at a time on the local GPU.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI

from .. import __version__


def create_app(project_root: Path | None = None) -> FastAPI:
    """Build the app. ``project_root`` holds ``configs/``, ``runs/`` and ``.tools/``."""
    root = (project_root or Path.cwd()).resolve()
    app = FastAPI(title="Video Event Highlights", version=__version__,
                  description="Offline event spotting and highlight export for one local video.")
    app.state.project_root = root

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    return app
