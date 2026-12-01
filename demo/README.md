# Demo UI

Browser interface for the local demo: choose a video, run the analysis, and explore the
detected events on a timeline with the exported highlight clips.

![Result page](screenshots/result.png)

## Run

From the project root:

```powershell
.\.venv-dev\Scripts\veh.exe serve
```

then open http://127.0.0.1:8000. `--port` changes the port; the server only listens on 127.0.0.1.

To analyse on the CPU (for example while a GPU experiment is running), copy `configs/inference.toml`
to a new file with `device = "cpu"` and start the server with it:

```powershell
$env:VEH_DEMO_CONFIG = "configs\inference-cpu.local.toml"; .\.venv-dev\Scripts\veh.exe serve
```

(`configs/*.local.*` files are ignored by git.)

## What it does

| Step | UI | Server |
|---|---|---|
| Choose a video | SoccerNet library (official manifests, validation split by default) or drag and drop upload | `GET /api/videos`, `GET /api/videos/info`, `PUT /api/uploads` |
| Start | Interval: 2/10/20 min or whole video, any start time | `POST /api/jobs` queues the job |
| Progress | Stage, percentage, windows done, clips cut, remaining time, pipeline log, cancel | One worker runs `veh analyse-video` as a subprocess; `GET /api/jobs/{id}` |
| Result | Score curves, threshold, event markers, clip bands, annotations, player, clip grid, event table, model and timing card | `GET /api/jobs/{id}/result`, `/clips/{name}` (range requests), `/clips/{name}/poster.jpg` |

The pipeline itself is unchanged. Progress comes from the files and lines it already writes:
`calibration.json` marks the start of the window loop, `analysed i/N windows` lines arrive every
128 windows, and `clip-NNN.mp4` files appear during export; between them the server extrapolates
from the measured window rate.

Files:

- `index.html`, `styles.css`, `app.js`: the page; plain HTML/CSS/JS, no build step and no CDN, so it works offline.
- `../src/video_event_highlights/api/app.py`: routes; `jobs.py`: queue, subprocess and progress; `results.py`: result loading, SoccerNet library, annotations and posters.
- `../tests/test_demo_api.py`: queue, progress, failure, cancel and result tests with a fake pipeline (no GPU).

Results are stored under `outputs/demo/` (ignored by git): `jobs/<id>/job.json`, `run.log`,
`result/` (same files as the CLI) and `uploads/`. Earlier `analyse-video` folders in `outputs/`
appear in the sidebar as read-only analyses. Each analysis also logs a run to the local MLflow store,
as the CLI does.

## Useful links

- `#/job/<id>?show=Goal,Corner&min=0.4` opens a result with these classes visible (the first is the focus)
  and a minimum score; handy for a prepared demo or a screenshot.
- http://127.0.0.1:8000/docs is the generated API documentation.

## Honest limits

- The checkpoint in `configs/inference.toml` is the SAI-15 prototype head trained on 64 pilot windows.
  Its detections are candidates, not verified events, and the UI shows this on every result.
- Annotations are shown only for train and validation videos. Test-split labels stay closed by the
  experiment protocol, and choosing a test video shows a warning.
- Browsers cannot play every source container, so playback uses the exported MP4 clips rather than the full match.

## Screenshots

`screenshots/` holds the images used in the READMEs. They were taken with headless Edge at 1440 px width:

```powershell
& "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe" --headless=new --hide-scrollbars --window-size=1440,1640 --virtual-time-budget=12000 --screenshot="$PWD\demo\screenshots\result.png" "http://127.0.0.1:8000/#/job/earlier-acceleration-sequential-half?show=Goal,Corner,Shots%20on%20target&min=0.45"
```
