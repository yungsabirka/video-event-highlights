# Demo UI

Browser interface for the local demo: choose a video, run the analysis, and watch
the detected events on a timeline with the exported highlight clips.

The UI is served by the FastAPI app in `src/video_event_highlights/api/`:

```powershell
.\.venv-dev\Scripts\veh.exe serve
```

then open http://127.0.0.1:8000. Work in progress.
