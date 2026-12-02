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
  inference/    window schedule, post-processing, NMS, end-to-end video pipeline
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

Analyse one video and export highlight clips:

```powershell
.\.venv-dev\Scripts\veh.exe analyse-video match.mp4 --output outputs\demo --duration-seconds 600
```

The output folder gets `events.json` (events with class, time and score, timing and
memory report), `window_scores.json` and `clip-NNN.mp4` files.

Other commands (`veh --help` lists all): `inspect-data`, `prepare-protocol`,
`check-clips`, `cache-features`, `train-pooling`, `train-transformer`,
`check-video-extractors`, `resource-pilot`, `check-run`, `run-smoke`, `mlflow-ui`.

## Demo

![Result page: SlowFast-R50 + audio Goal scores over a SoccerNet validation half, detections, annotated goals and highlight clips](demo/screenshots/result.png)

A local web app on top of the same `analyse-video` pipeline. Start it from the project root:

```powershell
.\.venv-dev\Scripts\veh.exe serve
```

and open http://127.0.0.1:8000. Then:

1. **Choose a video**: pick a half from the SoccerNet library (validation split by default) or drag and drop your own MP4/MKV.
2. **Set the interval**: 2, 10 or 20 minutes or the whole video, from any start time.
3. **Analyse**: the page shows the stage (load model, scan windows, select events, cut clips), progress and remaining time.
4. **Explore the result**: the score curve per class with the decision threshold, detected events
   (marker size = score), highlight clips as bands, and SoccerNet annotations for train/validation videos.
   Drag on the timeline to zoom, click a marker or a band to play that moment, use ← / → for the previous/next clip,
   and the *Min. score* slider to keep only confident detections. Goal is the default focus; the class chips toggle the others.

**SAI-41B results in the demo.** `tools/build_sai41_demo.py` loads the frozen SAI-41B Goal confirmation scores of the
SlowFast-R50 binary head with audio fusion (primary threshold `max_1_fp_per_match`) for all 12 confirmation halves.
It rebuilds the predictions with the runner's own code and checks that they give the reported 21 TP / 8 FP / 5 FN
before writing anything. It then cuts the clips and writes `outputs/sai41-NN-<match>-h<half>/`, which the sidebar lists. Each such
result shows how many annotated goals of that half were found. No model runs and nothing is refitted:

```powershell
.\.venv-dev\Scripts\python.exe tools\build_sai41_demo.py
```

The live *Analyse* button still runs `veh analyse-video`, that is, the 4-class ResNet-18 prototype; the SAI-41 candidates
have no single-video inference path yet. Earlier `analyse-video` folders in `outputs/` show up in the sidebar as read-only analyses. New results go to
`outputs/demo/jobs/<id>/result/` in the same format as the CLI (`events.json`, `window_scores.json`, `clip-NNN.mp4`).
Analyses run one at a time in a separate `veh analyse-video` process, so the web server never loads PyTorch.
To run on the CPU, point the server at another inference config: `$env:VEH_DEMO_CONFIG = "configs\my-cpu-inference.toml"`
(a copy of `configs/inference.toml` with `device = "cpu"`). Test-split labels are never shown, as the experiment protocol keeps them closed.
For live analyses the checkpoint is the SAI-15 prototype head trained on 64 pilot windows, so detections are candidates,
not verified events; the UI says so on every such result. More in `demo/README.md`; the API is documented at http://127.0.0.1:8000/docs.

![New analysis page](demo/screenshots/new-analysis.png)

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
