# Video Event Highlights

> **Українською.** Магістерський проєкт «Розроблення системи автоматичного виявлення
> подій та виділення значущих фрагментів відео на основі просторово-часових моделей».
> Система знаходить моменти подій у довгому відео (футбольні матчі SoccerNet) і
> вирізає з них короткі кліпи-хайлайти. Документація експериментів — українською в `docs/`.

Master's thesis project: automatic **event spotting** in long videos and export of
**highlight clips** around the detected moments, using spatio-temporal video models.
Everything runs offline on one local machine (developed on an RTX 2060, 6 GB VRAM).

```text
video ──► sliding 8 s windows ──► frozen backbone ──► temporal head ──► per-window class scores
                                                                              │
     highlight clips ◄── merge ±10 s context ◄── thresholds + temporal NMS ◄──┘
```

## What is inside

| Part | Where | Notes |
|---|---|---|
| Python package `veh` | `src/video_event_highlights/` | Reusable code: video decoding, feature extraction, models, training, evaluation, inference, API |
| Experiment launchers | `scripts/` | One resumable script per experiment (SAI-xx). Kept unchanged so every result can be traced to its code. See `scripts/README.md` |
| Tools | `tools/` | Environment setup and document builders (reports, article figures) |
| Configs | `configs/` | Task definition, protocol, model recipes, approved run budgets |
| Tests | `tests/` | `unittest` suite, runs on CPU |
| Experiment records | `experiments/` | Split manifests and run registries (small JSON) |
| Docs | `docs/` | Plan, protocols and result reports per experiment (Ukrainian) |
| Research | `research/` | Literature register and source notes |
| Writing | `writing/` | Practice report, conference article and slides |
| Demo UI | `demo/` | Browser UI for the local demo (see [Demo](#demo)) |

Not in git (see `.gitignore`): datasets (`SoccerNet/`), run outputs (`runs/`, `outputs/`),
feature caches and weights (`.cache/`), local tools such as FFmpeg (`.tools/`).

### Package layout

```text
src/video_event_highlights/
  common/       hashing, crash-safe writes, run time/disk budget
  data/         SoccerNet manifests, split protocol, clip sampling and validation
  video/        decoding, sequential window reader, clip export (FFmpeg)
  features/     frozen ResNet-18 / X3D-S / SlowFast-R50 extractors and feature caches
  models/       temporal pooling, small Transformer, NetVLAD adapter, late score fusion
  training/     run configs, checkpoints and RNG state, MLflow tracking, losses
  evaluation/   window metrics, event spotting AP/F1 with tolerance
  inference/    window schedule, post-processing, NMS, end-to-end video pipelines (Goal systems, prototype)
  api/          local FastAPI service for the demo
  cli.py        `veh` command line
```

## Models compared

The experimental core agreed for the thesis:

1. ResNet-18 (frozen, per frame) + temporal mean pooling
2. the same ResNet-18 features + a small temporal Transformer
3. X3D-S (Kinetics-400 pretrained, frozen)
4. SlowFast-R50 (Kinetics-400 pretrained, frozen)

Features are extracted once from frozen pretrained backbones and cached; only small
heads are trained, then selected configurations are fine-tuned. Large networks are
not trained from scratch. Task: point events on SoccerNet halves, four classes
(`Goal`, `Substitution`, `Corner`, `Shots on target`), later focused on `Goal`.
See `configs/task.toml` and the result reports in `docs/`.

## Setup (Windows, PowerShell)

Requirements: Python 3.12, an NVIDIA GPU with CUDA 12.6 drivers, Git.

```powershell
python -m venv .venv-dev
.\.venv-dev\Scripts\python.exe -m pip install --upgrade pip==26.3
.\.venv-dev\Scripts\python.exe -m pip install -r requirements\windows-py312.lock.txt
.\.venv-dev\Scripts\python.exe -m pip install -e .
.\.venv-dev\Scripts\python.exe tools\install_ffmpeg.py
```

The lock file pins exact versions (PyTorch 2.14.1+cu126, torchvision 0.29.1,
PyTorchVideo at a fixed commit, MLflow 3.18, FastAPI). Pretrained weights are
downloaded and SHA-256 checked by `tools\fetch_resnet18_weights.py` and
`tools\fetch_video_weights.py`. Detailed notes: `docs/Середовище_розробки.md`.

Check the environment:

```powershell
.\.venv-dev\Scripts\veh.exe doctor --models
```

## Usage

Find the goals in one video and export highlight clips (frozen X3D-S + audio system;
`--system fusion` selects the slower 4-model fusion):

```powershell
.\.venv-dev\Scripts\veh.exe analyse-goal match.mkv --output outputs\goal-check
```

The output folder gets `events.json` (events with time and score, the model and its
decision rule, timing and memory report), `window_scores.json` and `clip-NNN.mp4` files.
`veh analyse-video` runs the earlier 4-class prototype in the same output format.

Other commands (`veh --help` lists all): `inspect-data`, `prepare-protocol`,
`check-clips`, `cache-features`, `train-pooling`, `train-transformer`,
`check-video-extractors`, `resource-pilot`, `check-run`, `run-smoke`, `mlflow-ui`.

## Demo

![Result page: Goal scores of X3D-S + audio over a SoccerNet half, detections, annotated goals and highlight clips](demo/screenshots/result.png)

A local web app for one video. Start it from the project root:

```powershell
.\.venv-dev\Scripts\veh.exe serve
```

and open http://127.0.0.1:8000. Then:

1. **Choose a video**: pick a half from the SoccerNet library (validation split by default) or drag and drop your own MP4/MKV.
2. **Choose the model and the interval**: X3D-S + audio (default) or the slower 4-model fusion; 2, 10 or 20 minutes or the
   whole video, from any start time. The page shows the expected processing time.
3. **Analyse**: the page shows the model and its threshold, the stage (load models, audio track, video features,
   fuse and select, cut clips), progress and remaining time.
4. **Explore the result**: the Goal score curve with the decision threshold, detected events (marker size = score),
   highlight clips as bands, and SoccerNet annotations for train/validation videos. Drag on the timeline to zoom,
   click a marker or a band to play that moment, use ← / → for the previous/next clip, and the *Min. score* slider
   to keep only confident detections. The card below shows the model, the decision rule, its measured quality and
   where the time went.

![Start page: video library, model choice and interval](demo/screenshots/new-analysis.png)

**What *Analyse* runs.** The frozen Goal systems of the thesis, end to end on the chosen video
(`veh analyse-goal`, `src/video_event_highlights/inference/goal.py`):

```text
video ─► 8 s windows every 1 s ─► frozen extractor features ─► temporal head (32 s context) ─► video score ─┐
   └───► audio track ─► log-mel spectrogram ─► audio CNN ─► audio score ────────────────────────────────────┤
          highlight clips ◄─ merge ±10 s ◄─ frozen threshold ◄─ smoothing + temporal NMS ◄─ score fusion ◄──┘
```

| Model | Quality on new matches (Goal, ±2.5 s) | Time for a 45-min half, RTX 2060 |
|---|---|---|
| **X3D-S + audio** (default): frozen X3D-S features, context head, audio CNN, audio weight 0.5, threshold 0.453 | 86 TP / 29 FP / 24 FN, F1 0.764 on 30 matches | about 5 min (9–10× faster than real time) |
| **4-model fusion**: ResNet-18 pooling and Transformer, X3D-S and SlowFast-R50 heads fine-tuned on full matches (3 seeds × 3 folds), logistic fusion with audio, threshold 0.959 | 39 TP / 12 FP / 3 FN, F1 0.839 on 12 matches | about 25 min (1.8× faster than real time) |

Weights, audio weight, fusion coefficients, post-processing and thresholds are the frozen ones of the experiments,
fitted on the development matches only; nothing is fitted on the analysed video. The pipeline reuses the functions of
the experiment launchers, and `tools/verify_goal_demo.py` checks one analysed half against the cached experiment scores:

| Checked half | Model | Largest window-score difference | Events | Counts of the match vs report | Time |
|---|---|---|---|---|---|
| West Ham – Manchester City, 1st half (confirmation panel) | X3D-S + audio | 4.9e-10 video, 0 audio | 2 of 2 equal | 3 TP / 1 FP / 1 FN, equal | 4 min 50 s |
| Crystal Palace – Liverpool, 1st half (12-match panel), run from the web page | X3D-S + audio | 8.1e-10 video, 0 audio | 5 of 5 equal (all 5 goals of the half, no false alarm) | 6 TP / 1 FP / 0 FN, equal | 4 min 37 s |
| Crystal Palace – Liverpool, 1st half (12-match panel) | 4-model fusion | 4.6e-7 (largest of the 4 models), 0 audio | 4 of 4 equal (4 of 5 goals, no false alarm) | 5 TP / 1 FP / 1 FN, equal | 25 min 19 s |

The tolerance of the check is 1e-4; peak GPU memory was 150 MB (X3D-S + audio) and 267 MB (fusion) of tensors.

The earlier 4-class ResNet-18 prototype (`veh analyse-video`) stays available as a third choice; its detections are
candidates, not verified events.

**Frozen experiment results in the demo.** `tools/build_sai41_demo.py` turns the frozen SAI-41B confirmation scores of
the SlowFast-R50 binary head with audio (21 TP / 8 FP / 5 FN on the 6 confirmation matches) into read-only result
pages for all 12 halves (`outputs/sai41-NN-<match>-h<half>/`, listed in the sidebar). No model runs for them.

![Frozen SAI-41B result of one confirmation half](demo/screenshots/frozen-result.png)

New results go to `outputs/demo/jobs/<id>/result/` (`events.json`, `window_scores.json`, `clip-NNN.mp4`). Analyses run
one at a time in a separate process, so the web server never loads PyTorch. Test-split labels are never shown, as the experiment protocol keeps them closed.
More in `demo/README.md`; the API is documented at http://127.0.0.1:8000/docs.

## Experiments

Each experiment has an id (SAI-xx or Hxx), an approved budget in `configs/`, a
resumable launcher in `scripts/`, a run folder in `runs/` and a report in `docs/`.
Launchers reserve time in a durable ledger, stop cleanly at saved boundaries
(`pause.request` or a session limit) and record SHA-256 of their inputs and code,
so a resumed run is checked against exactly the same code and data.

Example:

```powershell
.\.venv-dev\Scripts\python.exe scripts\run_sai19.py --session-minutes 60
.\.venv-dev\Scripts\python.exe scripts\run_sai19.py --resume
```

Results are tracked in a local MLflow store (`veh mlflow-ui`).

## Tests

```powershell
$env:PYTHONPATH = "src"; .\.venv-dev\Scripts\python.exe -m unittest discover -s tests
```

## Documents

- Thesis and article plan: `docs/План_диплому_та_статті.md`
- Technical plan: `docs/Технічний_план_реалізації.md`
- Current status log: `docs/STATUS.md`
- Experiment protocol: `docs/Протокол_експериментів_SAI-9.md`
- Model comparison for Goal: `docs/Порівняння_моделей_Goal.md`
