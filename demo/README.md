# Demo UI

Browser interface for the local demo: choose a video, run the analysis, and explore the
detected events on a timeline with the exported highlight clips.

![Result page](screenshots/result.png)

While a video is analysed the page shows the model, its threshold, the stage and the remaining time:

![Analysis in progress](screenshots/progress.png)

## Run

From the project root:

```powershell
.\.venv-dev\Scripts\veh.exe serve
```

then open http://127.0.0.1:8000. `--port` changes the port; the server only listens on 127.0.0.1.

The Goal systems use the GPU when there is one. `$env:VEH_DEMO_DEVICE = "cpu"` before `veh serve` forces the CPU
(much slower; for a short interval while a GPU experiment is running). The prototype reads its device from its
config: copy `configs/inference.toml` to `configs\inference-cpu.local.toml` with `device = "cpu"` and set
`$env:VEH_DEMO_CONFIG` to it (`configs/*.local.*` files are ignored by git).

## Models

*Analyse* runs the model chosen on the start page:

| Model | What runs | Decision rule | Quality on new matches (Goal, ±2.5 s) | Time for a 45-min half, RTX 2060 |
|---|---|---|---|---|
| **X3D-S + audio** (default) | Frozen X3D-S clip features, 32 s context head (SAI-41 candidate `x3d-binary`, seed 42), log-mel audio CNN, mean of the two scores with audio weight 0.5 | threshold 0.453, smoothing over 3 windows, one event per 6 s | 86 TP / 29 FP / 24 FN, F1 0.764 on 30 matches | about 5 min (9–10× faster than real time) |
| **4-model fusion** | ResNet-18 pooling, ResNet-18 Transformer, X3D-S and SlowFast-R50 heads fine-tuned on full matches (3 seeds × 3 folds each), logistic fusion with the audio score | threshold 0.959, smoothing over 5 windows, one event per 4 s | 39 TP / 12 FP / 3 FN, F1 0.839 on 12 matches | about 25 min (1.8× faster than real time) |
| ResNet-18 prototype | The first 4-class pilot head (`veh analyse-video`), video only | pilot thresholds | not evaluated; detections are candidates | about 1 min |

Weights, audio weight, fusion coefficients, post-processing and thresholds are the frozen ones of the experiments
(`runs/sai-goal-confirmation-freeze/plan.json`, `runs/sai-goal-retrain/systems.json`); they were fitted on the
development matches only and nothing is fitted on the analysed video. A model whose files are missing is shown as
not installed. The same pipeline runs from the command line:

```powershell
.\.venv-dev\Scripts\veh.exe analyse-goal match.mkv --output outputs\goal-check --system x3d-audio
```

`src/video_event_highlights/inference/goal.py` imports the extraction, window assembly, head, audio and
post-processing functions of the experiment launchers in `scripts/` unchanged, so a full half gets the window scores
the experiments cached. `tools/verify_goal_demo.py` checks this for one analysed half of the confirmation or the
12-match panel: window scores of every model and of the audio branch, the detected events, and the counts of the match
against the experiment report.

| Checked half | Model | Largest window-score difference | Events | Counts of the match vs report | Time |
|---|---|---|---|---|---|
| West Ham – Manchester City, 1st half (confirmation panel) | X3D-S + audio | 4.9e-10 video, 0 audio | 2 of 2 equal | 3 TP / 1 FP / 1 FN, equal | 4 min 50 s |
| Crystal Palace – Liverpool, 1st half (12-match panel), run from the web page | X3D-S + audio | 8.1e-10 video, 0 audio | 5 of 5 equal (all 5 goals of the half, no false alarm) | 6 TP / 1 FP / 0 FN, equal | 4 min 37 s |
| Crystal Palace – Liverpool, 1st half (12-match panel) | 4-model fusion | 4.6e-7 (largest of the 4 models), 0 audio | 4 of 4 equal (4 of 5 goals, no false alarm) | 5 TP / 1 FP / 1 FN, equal | 25 min 19 s |

The tolerance of the check is 1e-4; peak GPU memory was 150 MB (X3D-S + audio) and 267 MB (fusion) of tensors.

## What it does

| Step | UI | Server |
|---|---|---|
| Choose a video | SoccerNet library (official manifests, validation split by default) or drag and drop upload | `GET /api/videos`, `GET /api/videos/info`, `PUT /api/uploads` |
| Start | Model, interval (2/10/20 min or whole video, any start time) and a time estimate | `POST /api/jobs` queues the job (`video`, `start_seconds`, `duration_seconds`, `system`) |
| Progress | Model, threshold, stage, percentage, units of the current pass (audio windows, X3D-S clips, …), remaining time, pipeline log, cancel | One worker runs `veh analyse-goal` (or `analyse-video`) as a subprocess; `GET /api/jobs/{id}` |
| Result | Score curves, threshold, event markers, clip bands, annotations, player, clip grid, event table, model and timing card | `GET /api/jobs/{id}/result`, `/clips/{name}` (range requests), `/clips/{name}/poster.jpg` |

The Goal pipeline prints `PROGRESS {"stage", "done", "total", "fraction"}` lines; the share of each stage follows its
measured cost, so the bar and the remaining time move evenly. The prototype pipeline is unchanged and its progress is
read from what it already writes (`calibration.json`, `analysed i/N windows` lines, `clip-NNN.mp4` files).

Files:

- `index.html`, `styles.css`, `app.js`: the page; plain HTML/CSS/JS, no build step and no CDN, so it works offline.
- `../src/video_event_highlights/api/app.py`: routes; `jobs.py`: queue, subprocess and progress; `results.py`: result loading, SoccerNet library, annotations and posters.
- `../src/video_event_highlights/inference/goal.py`: the Goal systems for one video (`veh analyse-goal`).
- `../tests/test_demo_api.py`: queue, progress, model choice, failure, cancel and result tests with a fake pipeline (no GPU);
  `../tests/test_goal_inference.py`: window schedule, progress shares, the model catalogue and the frozen decision rule
  on cached scores (the last one runs where `runs/` exists).

Results are stored under `outputs/demo/` (ignored by git): `jobs/<id>/job.json`, `run.log`,
`result/` (same files as the CLI) and `uploads/`. Earlier `analyse-video` folders in `outputs/`
appear in the sidebar as read-only analyses. A prototype analysis also logs a run to the local MLflow store,
as the CLI does.

## SAI-41B results

`tools/build_sai41_demo.py` turns the frozen SAI-41B Goal confirmation scores into result folders the sidebar lists
(`outputs/sai41-NN-<match>-h<half>/`). By default it uses the SlowFast-R50 binary head with audio fusion and the
primary `max_1_fp_per_match` threshold, which has the best F1 on the confirmation panel (21 TP, 8 FP, 5 FN on 26 goals).
It rebuilds the predictions with the runner's own fusion and post-processing and refuses to write anything unless the
pooled counts equal the report. `--candidate` and `--mode` select another frozen candidate. These pages show the model,
the decision rule, this half's TP/FP/FN and the panel totals. They also note that choosing the demo model after the
confirmation run makes the panel no longer an independent test of that choice.

## Useful links

- `#/job/<id>?show=Goal,Corner&min=0.4` opens a result with these classes visible (the first is the focus)
  and a minimum score; handy for a prepared demo or a screenshot.
- `#/new?video=<path>&system=fusion` opens the start page with a video and a model already chosen.
- http://127.0.0.1:8000/docs is the generated API documentation.

## Honest limits

- The Goal systems detect one class, `Goal`, in football broadcasts; they were trained and measured on SoccerNet
  halves (224p, 25 fps). Other videos are decoded the same way, but their quality is not measured.
- Without an audio track the video score is used alone, with the same threshold (as in the experiments).
- The quality figures are those of the frozen evaluation on whole panels. One half can be better or worse; for
  train and validation halves the result page shows the TP/FP/FN of that half.
- The ResNet-18 prototype is the SAI-15 head trained on 64 pilot windows. Its detections are candidates, not verified
  events, and the UI shows this on every such result.
- Annotations are shown only for train and validation videos. Test-split labels stay closed by the
  experiment protocol, and choosing a test video shows a warning.
- Browsers cannot play every source container, so playback uses the exported MP4 clips rather than the full match.

## Screenshots

`screenshots/` holds the images used in the READMEs (larger copies for the thesis are in
`writing/Дисертація/рисунки/demo/`). They were taken with headless Edge at 1440 px width:

```powershell
& "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe" --headless=new --hide-scrollbars --window-size=1440,2220 --virtual-time-budget=12000 --screenshot="$PWD\demo\screenshots\result.png" "http://127.0.0.1:8000/#/job/<job id>"
```

`--force-device-scale-factor=2` gives the double-resolution copies used in the thesis.
