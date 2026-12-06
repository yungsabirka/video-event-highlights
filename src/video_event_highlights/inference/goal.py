"""Goal detection for one local video with the frozen Goal systems.

    video -> 8 s windows every second
          -> frozen extractor embeddings (one deduplicated bank per extractor)
          -> temporal head(s) with 32 s context           -> video score per window
          -> log-mel audio CNN on the same windows        -> audio score per window
          -> score fusion -> smoothing + temporal NMS + frozen threshold -> events
          -> merged +-10 s highlight clips

Two systems are available (``SYSTEMS``):

``x3d-audio``  X3D-S + audio, the frozen SAI-41 candidate (seed 42). The audio weight,
               post-processing and threshold were fitted once on the 6 old development
               matches and are used unchanged.
``fusion``     The four heads fine-tuned on full matches (3 seeds x 3 folds each) and the
               learned logistic fusion with audio (``runs/sai-goal-retrain``). It needs the
               ResNet-18, X3D-S and SlowFast-R50 banks, so it is several times slower.

Nothing is fitted here. Extraction, window assembly, heads, audio and post-processing are
the functions of the experiment launchers in ``scripts/`` (imported unchanged), so a full
half gives the same window scores as the cached experiment banks.

Progress is printed as ``PROGRESS {json}`` lines for the demo server.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

WINDOW_MS, STRIDE_MS = 8000, 1000
BANK_CHUNK, AUDIO_CHUNK, HEAD_BATCH = 64, 128, 32   # as in the frozen runs (configs/goal-confirmation-budget.json)
PRIMARY = "max_1_fp_per_match"
MODELS = ("resnet-pooling", "resnet-transformer", "x3d", "slowfast")
FAMILY = {"resnet-pooling": "resnet18", "resnet-transformer": "resnet18", "x3d": "x3d_s", "slowfast": "slowfast_r50"}
SEEDS, FOLDS = (42, 43, 44), 3
FREEZE = "runs/sai-goal-confirmation-freeze/plan.json"
RETRAIN = "runs/sai-goal-retrain"
EXTRACTOR_NAME = {"resnet18": "ResNet-18", "x3d_s": "X3D-S", "slowfast_r50": "SlowFast-R50"}
# Seconds of work per second of video on the RTX 2060 (bank rates measured in SAI-41A; audio measured in the demo).
COST = {"audio": 0.012, "resnet18": 951 / 32837, "x3d_s": 4515 / 32837, "slowfast_r50": 18516 / 32837}

SYSTEMS = {
    "x3d-audio": {
        "name": "X3D-S + audio",
        "short": "Best single model",
        "description": "X3D-S (Kinetics-400, frozen) clip features, 32 s context head, late fusion with the "
                       "log-mel audio CNN",
        "families": ("x3d_s",),
        "source": "Frozen SAI-41 candidate x3d-binary (seed 42)",
        "fitted_on": "Audio weight, post-processing and threshold fitted on the 6 development matches",
        "requires": (FREEZE, "runs/sai-goal-context-loss/x3d/context-weighted/best.pt",
                     "runs/sai-goal-audio/best.pt", "scripts/run_sai_goal_confirmation.py"),
    },
    "fusion": {
        "name": "4-model fusion",
        "short": "Most accurate, slower",
        "description": "ResNet-18 pooling, ResNet-18 Transformer, X3D-S and SlowFast-R50 heads fine-tuned on full "
                       "matches (3 seeds x 3 folds), logistic fusion with the audio CNN",
        "families": ("resnet18", "x3d_s", "slowfast_r50"),
        "source": "Retrained heads + learned fusion (runs/sai-goal-retrain, primary system)",
        "fitted_on": "Heads, fusion and threshold fitted on 18 labelled matches",
        "requires": (FREEZE, f"{RETRAIN}/systems.json", f"{RETRAIN}/units/slowfast-seed44-fold2.pt",
                     "runs/sai-goal-audio/best.pt", "scripts/run_sai_goal_confirmation.py"),
    },
}
DEFAULT_SYSTEM = "x3d-audio"


# ---------------------------------------------------------------- light helpers (no torch)

def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def seconds_per_video_second(system: str) -> float:
    """Rough GPU processing cost of one system, for progress shares and the time estimate in the UI."""
    return COST["audio"] + sum(COST[family] for family in SYSTEMS[system]["families"])


def _counts(*items):
    total = {key: sum(item[key] for item in items) for key in ("tp", "fp", "fn")}
    denominator = 2 * total["tp"] + total["fp"] + total["fn"]
    return {**total, "f1": 2 * total["tp"] / denominator if denominator else 0.}


def reference_quality(root: Path, system: str) -> dict | None:
    """Frozen evaluation of the system on new matches, read from the experiment reports (video + audio)."""
    try:
        fresh = _read(root / RETRAIN / "fresh-report.json")["results"]
        if system == "fusion":
            item = fresh["systems"]["retrained-fusion"]["video_plus_audio"][PRIMARY]
            return {"panel": "12 previously unused matches", "matches": 12, **_counts(item),
                    "report": f"{RETRAIN}/fresh-report.json"}
        confirmation = _read(root / "runs/sai-goal-confirmation/reports/x3d-binary.json")
        test = _read(root / "runs/sai-goal-improve/test-report.json")["results"]
        parts = [confirmation["results"]["video_plus_audio"]["policies"][PRIMARY],
                 test["baseline_frozen_sai41"]["x3d-seed42"]["video_plus_audio"][PRIMARY],
                 fresh["baseline_frozen_sai41"]["x3d-seed42"]["video_plus_audio"][PRIMARY]]
        return {"panel": "30 new matches (6 + 12 + 12)", "matches": 30, **_counts(*parts),
                "report": "runs/sai-goal-confirmation, runs/sai-goal-improve, runs/sai-goal-retrain"}
    except (OSError, KeyError, ValueError):
        return None


def frozen_point(root: Path, system: str) -> dict:
    """The frozen video + audio operating point of a system: fusion parameters, post-processing, thresholds."""
    if system == "x3d-audio":
        point = _read(root / FREEZE)["candidates"]["x3d-binary"]["modes"]["video_plus_audio"]
        if point["offset_regressor"]:
            raise ValueError("Unexpected offset regressor in the frozen X3D-S point")
        return point
    systems = _read(root / RETRAIN / "systems.json")
    if systems["primary"] != "retrained-fusion":
        raise ValueError("Unexpected primary system in runs/sai-goal-retrain/systems.json")
    return systems["systems"]["retrained-fusion"]["frozen"]["video_plus_audio"]


def catalogue(root: Path) -> list[dict]:
    """Systems for the UI: what they are, whether their frozen files are present, and their reference quality."""
    result = []
    for key, system in SYSTEMS.items():
        missing = [name for name in system["requires"] if not (root / name).is_file()]
        point = None if missing else frozen_point(root, key)
        result.append({"id": key, "threshold": point and point["thresholds"][PRIMARY],
                       "audio_weight": point and (point["audio_weight"] if key == "x3d-audio" else None),
                       "postprocessing": point and point["variant"], "fitted_on": system["fitted_on"], "name": system["name"], "short": system["short"],
                       "description": system["description"], "source": system["source"],
                       "extractors": [EXTRACTOR_NAME[family] for family in system["families"]],
                       "classes": ["Goal"], "default": key == DEFAULT_SYSTEM, "available": not missing,
                       "missing": missing, "seconds_per_video_second": seconds_per_video_second(key),
                       "reference": reference_quality(root, key)})
    return result


class Progress:
    """Prints machine-readable progress lines; the shares follow the measured cost of each stage."""

    def __init__(self, system: str, enabled: bool = True):
        self.enabled, self.started = enabled, time.perf_counter()
        work = {"audio": COST["audio"], **{family: COST[family] for family in SYSTEMS[system]["families"]}}
        scale, at, self.span = 0.90 / sum(work.values()), 0.03, {"starting": (0., 0.03)}
        for name, cost in work.items():
            self.span[name] = (at, at + cost * scale)
            at += cost * scale
        self.span.update(heads=(0.93, 0.95), selecting=(0.95, 0.955), exporting=(0.955, 0.99))
        self.last = 0.

    def __call__(self, stage: str, done: int = 0, total: int = 0, **extra) -> None:
        low, high = self.span[stage]
        fraction = low + (high - low) * (done / total if total else 0.)
        now = time.perf_counter()
        if self.enabled and (done in (0, total) or now - self.last >= 1.):
            self.last = now
            print("PROGRESS " + json.dumps({"stage": stage, "done": done, "total": total,
                                           "fraction": round(fraction, 4), **extra}), flush=True)


class _Guard:
    """The launchers call ``guard.check()`` between units of work; the demo has no budget to enforce."""

    def check(self, boundary: bool = False) -> None:
        pass


# ---------------------------------------------------------------- frozen experiment code

def frozen_code(root: Path):
    """Import the unchanged SAI-41B launcher chain from ``<root>/scripts`` (it resolves runs/ and configs/ itself)."""
    import torch

    scripts = str(root / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import run_sai_goal_confirmation as confirmation

    if Path(confirmation.ROOT).resolve() != root.resolve():
        raise ValueError("The experiment scripts belong to another project folder")
    confirmation.runner.torch = torch
    return confirmation


def window_rows(video: str, duration_ms: int, start_ms: int = 0, end_ms: int | None = None) -> list[dict]:
    """The window schedule of the experiments: 8 s windows every second, the last one aligned to the end."""
    from .events import windows

    end_ms = duration_ms if end_ms is None else end_ms
    if end_ms - start_ms < WINDOW_MS:
        raise ValueError("The Goal systems need at least 8 seconds of video")
    return [{"video_path": video, "duration_ms": duration_ms, "start_ms": a, "end_ms": b}
            for a, b in windows(start_ms, end_ms, WINDOW_MS, STRIDE_MS)]


def make_extractor(code, family: str, device):
    from ..features.resnet import FrozenResNet18
    from ..features.video_models import FrozenVideoExtractor

    root, read = code.ROOT, code.runner.read_json
    if family == "resnet18":
        weights = read(root / "configs/resnet18-weights.json")
        return FrozenResNet18(root / weights["path"], weights["sha256"]).to(device)
    weights = read(root / "configs/video-weights.json")[family]
    return FrozenVideoExtractor(family, root / weights["path"], weights["sha256"]).to(device)


def family_features(code, family: str, source: Path, rows: list[dict], device, progress=None):
    """Embeddings of every window of one video: (features [N, T, D], padding mask [N, T], decode-gap windows [N])."""
    import torch

    bank_source, dimension = code.probe.bank_source, code.probe.DIMENSIONS[family]
    config, profile = bank_source.configs(family)
    keys, indices = bank_source.layout(rows, family, config)
    bank = torch.zeros(1 + len(keys), dimension)
    usable = torch.zeros(1 + len(keys), dtype=torch.bool)
    model, guard = make_extractor(code, family, device), _Guard()
    try:
        for start in range(0, len(keys), BANK_CHUNK):
            part = keys[start:start + BANK_CHUNK]
            if progress:
                progress(family, start, len(keys))
            features, ok = code.extract_bank(model, family, source, part, rows[0]["duration_ms"], config, profile, guard)
            bank[start + 1:start + 1 + len(part)] = features
            usable[start + 1:start + 1 + len(part)] = ok
    finally:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if progress:
        progress(family, len(keys), len(keys))
    # Window assembly of the panel runs (run_sai_goal_panel_banks.gap_assemble): a window whose central tokens
    # could not be decoded keeps zero features and is scored 0 later; missing context tokens are masked.
    mask = ~usable[indices]
    flank = 8 if family == "resnet18" else 1
    gap = mask[:, flank:-flank].any(1)
    for section in (slice(0, flank), slice(-flank, None)):
        mask[:, section] = mask[:, section].any(1, keepdim=True)
    features = bank[indices]
    features[mask] = 0
    mask[gap] = False
    return features, mask, gap


def head_scores(model, features, mask, device):
    import torch

    model = model.to(device).eval()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(features), HEAD_BATCH):
            batch = slice(start, start + HEAD_BATCH)
            scores.append(model(features[batch].to(device), mask[batch].to(device))[:, :1].sigmoid().cpu())
    return torch.cat(scores)


def audio_scores(code, source: Path, rows: list[dict], device, progress=None):
    """Audio Goal score per window and whether the window has enough audio (>= 95 % of its samples)."""
    import torch

    audio, runner, guard = code.audio, code.runner, _Guard()
    freeze = runner.read_json(code.ROOT / FREEZE)
    path = code.ROOT / freeze["audio"]["path"]
    if runner.digest(path) != freeze["audio"]["sha256"]:
        raise ValueError("Frozen audio model changed")
    model = audio.GoalAudio()
    model.load_state_dict(runner.load_tensor(path)["model"], strict=True)
    model = model.to(device).eval()
    log_mel, scores, usable = audio.LogMel(), [], []
    for start in range(0, len(rows), AUDIO_CHUNK):
        if progress:
            progress("audio", start, len(rows))
        part = rows[start:start + AUDIO_CHUNK]
        spectra, available = audio.extract(source, part, log_mel, guard)
        scores.append(audio.score_audio(model, spectra, available, HEAD_BATCH, guard))
        usable.append(available)
    if progress:
        progress("audio", len(rows), len(rows))
    del model
    return torch.cat(scores), torch.cat(usable)


def _unit(code, name: str):
    path = code.ROOT / RETRAIN / "units" / f"{name}.pt"
    if code.runner.digest(path) != code.runner.read_json(code.sidecar(path))["sha256"]:
        raise ValueError(f"Fine-tuned head changed: {path.name}")
    return code.runner.load_tensor(path)["model"]


def video_scores(code, system: str, source: Path, rows: list[dict], device, progress=None, timings=None):
    """Per-model video scores [N, 1] (float64, decode-gap windows 0) and the gap windows of each extractor."""
    import numpy as np
    import torch

    freeze = code.runner.read_json(code.ROOT / FREEZE)
    scores, gaps = {}, {}
    for family in SYSTEMS[system]["families"]:
        tick = time.perf_counter()
        features, mask, gap = family_features(code, family, source, rows, device, progress)
        if timings is not None:
            timings[family] = time.perf_counter() - tick
        tick = time.perf_counter()
        gaps[family] = gap.nonzero().flatten().tolist()
        if system == "x3d-audio":
            values = head_scores(code.frozen.load_head(freeze["candidates"]["x3d-binary"]), features, mask, device)
            values[gap] = 0
            scores["x3d"] = values.double().numpy()
        else:
            for name in (m for m in MODELS if FAMILY[m] == family):
                model = code.frozen.transfer.base.make_head(name)
                seeds = []
                for seed in SEEDS:
                    folds = []
                    for fold in range(FOLDS):
                        model.load_state_dict(_unit(code, f"{name}-seed{seed}-fold{fold}"), strict=True)
                        folds.append(head_scores(model, features, mask, device))
                    values = torch.stack(folds).mean(0)       # mean of the 3 fold models, as on the fresh panel
                    values[gap] = 0
                    seeds.append(values.double().numpy())
                scores[name] = np.mean(seeds, 0)              # then the mean of the 3 seeds
        if timings is not None:
            timings["heads"] = timings.get("heads", 0.) + time.perf_counter() - tick
        del features, mask
    return scores, gaps


def _logit(p):
    import numpy as np

    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def decide(code, system: str, rows: list[dict], video: dict, sound, usable):
    """Frozen fusion and post-processing. Returns the fused window scores, all NMS candidates and the rule used.

    ``video``: model name -> [N, 1] scores; ``sound``: [N, 1]; ``usable``: [N] bool. A window without usable
    audio keeps its video score (X3D-S) or enters the fusion with the audio flag 0, exactly as in the evaluation;
    the frozen video + audio operating point is used for every video.
    """
    import numpy as np

    mode = "video_plus_audio"
    available = np.asarray(usable, dtype=bool)[:, None]
    sound = np.asarray(sound, dtype=np.float64)
    point = frozen_point(Path(code.ROOT), system)
    if system == "x3d-audio":
        values = video["x3d"]
        fused = np.where(available, (1 - point["audio_weight"]) * values + point["audio_weight"] * sound, values)
        rule = {"audio_weight": point["audio_weight"], "fusion": "weighted mean of video and audio scores"}
    else:
        flag = available[:, 0].astype(float)
        inputs = [_logit(video[name][:, 0]) for name in MODELS] + [_logit(sound[:, 0]) * flag, flag]
        lr = point["lr"]
        z = ((np.stack(inputs, 1) - np.array(lr["mean"])) / np.array(lr["scale"])) @ np.array(lr["coef"]) + lr["intercept"]
        fused = (1 / (1 + np.exp(-np.clip(z, -30, 30))))[:, None]
        rule = {"audio_weight": None, "fusion": "logistic regression over the 4 model logits and the audio logit"}
    grouped = {rows[0]["video_path"]: rows}
    candidates = code.frozen.screening.candidates(grouped, fused, point["variant"], np.zeros_like(fused))
    curve = code.audio.transform_scores(fused, smooth_radius=point["variant"]["smooth_radius"])
    rule.update(mode=mode, threshold=point["thresholds"][PRIMARY], threshold_policy=PRIMARY, variant=point["variant"])
    return fused, curve, candidates, rule


def score_video(root: Path, video: Path, system: str = DEFAULT_SYSTEM, start_ms: int = 0, end_ms: int | None = None,
                duration_ms: int | None = None, device: str = "auto", progress=None, timings=None) -> dict:
    """Window scores and events of one video, without writing anything. ``end_ms=None`` means the whole video."""
    import torch

    if system not in SYSTEMS:
        raise ValueError(f"Unknown Goal system: {system}")
    code = frozen_code(root)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
    if duration_ms is None:
        from ..video.export import probe
        duration_ms = probe(video, root / ".tools/ffmpeg/bin/ffprobe.exe")["duration_ms"]
    rows = window_rows(video.name, duration_ms, start_ms, end_ms)
    timings = {} if timings is None else timings
    tick = time.perf_counter()
    sound, usable = audio_scores(code, video, rows, device, progress)
    timings["audio"] = time.perf_counter() - tick
    scores, gaps = video_scores(code, system, video, rows, device, progress, timings)
    tick = time.perf_counter()
    if progress:
        progress("selecting")
    fused, curve, candidates, rule = decide(code, system, rows, scores, sound.double().numpy(), usable.numpy())
    events = sorted(({"class": "Goal", "timestamp_ms": c["timestamp_ms"], "score": c["score"]}
                     for c in candidates if c["score"] >= rule["threshold"]), key=lambda e: e["timestamp_ms"])
    timings["postprocess"] = time.perf_counter() - tick
    return {"rows": rows, "video_scores": scores, "audio_scores": sound.double().numpy(), "audio_usable": usable.numpy(),
            "fused": fused, "curve": curve, "candidates": candidates, "events": events, "rule": rule, "gaps": gaps,
            "device": str(device), "duration_ms": duration_ms}


def analyse_goal(root: Path, video: Path, output: Path, system: str = DEFAULT_SYSTEM, start_seconds: float = 0.,
                 duration_seconds: float | None = None, device: str = "auto", preset: str = "fast", crf: int = 20,
                 show_progress: bool = True) -> dict:
    """Detect goals in one video with a frozen system and export merged context clips into a new ``output`` folder."""
    import tomllib

    import torch

    from ..common.io import atomic_write_json
    from ..video.export import export_clip, probe
    from .events import context_intervals
    from .pipeline import peak_process_working_set

    begun = time.perf_counter()
    if system not in SYSTEMS:
        raise ValueError(f"Unknown Goal system: {system}")
    if not video.is_file() or start_seconds < 0 or duration_seconds is not None and duration_seconds <= 0:
        raise ValueError("Invalid video or analysis interval")
    if output.exists():
        raise ValueError("Choose a new output directory to preserve existing results")
    missing = [name for name in SYSTEMS[system]["requires"] if not (root / name).is_file()]
    if missing:
        raise ValueError("Frozen files of this system are missing: " + ", ".join(missing))
    progress = Progress(system, show_progress)
    progress("starting")
    torch.set_num_threads(2)
    task = tomllib.loads((root / "configs/task.toml").read_text(encoding="utf-8"))
    ffmpeg, ffprobe = [root / f".tools/ffmpeg/bin/{name}.exe" for name in ("ffmpeg", "ffprobe")]
    info = probe(video, ffprobe)
    start = round(start_seconds * 1000)
    if start >= info["duration_ms"]:
        raise ValueError("Start is beyond the end of the video")
    end = info["duration_ms"] if duration_seconds is None else min(info["duration_ms"], start + round(duration_seconds * 1000))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    timings = {}
    scored_from = time.perf_counter()
    timings["startup"] = scored_from - begun
    result = score_video(root, video, system, start, end, info["duration_ms"], device, progress, timings)
    timings["startup"] += time.perf_counter() - scored_from - sum(v for k, v in timings.items() if k != "startup")
    rows, rule, events = result["rows"], result["rule"], result["events"]
    output.mkdir(parents=True)
    intervals = context_intervals(events, info["duration_ms"], task["highlights"]["context_before_ms"],
                                  task["highlights"]["context_after_ms"])
    tick = time.perf_counter()
    clips = []
    for i, interval in enumerate(intervals):
        progress("exporting", i, len(intervals))
        destination = output / f"clip-{i + 1:03d}.mp4"
        exported = export_clip(video, destination, interval["start_ms"], interval["end_ms"], ffmpeg, ffprobe, preset, crf)
        clips.append({**interval, "file": destination.name, "actual_duration_ms": exported["duration_ms"]})
    progress("exporting", len(intervals), len(intervals))
    timings["export"] = time.perf_counter() - tick
    spec = SYSTEMS[system]
    usable = result["audio_usable"]
    model = {"system": system, "name": spec["name"], "description": spec["description"], "source": spec["source"],
             "fitted_on": spec["fitted_on"], "extractors": [EXTRACTOR_NAME[f] for f in spec["families"]],
             "mode": rule["mode"], "fusion": rule["fusion"], "audio_weight": rule["audio_weight"],
             "threshold_policy": rule["threshold_policy"], "threshold": rule["threshold"],
             "postprocessing": rule["variant"], "tolerance_ms": 2500,
             "audio_usable_windows": int(usable.sum()), "decode_gap_windows": {k: len(v) for k, v in result["gaps"].items()},
             "reference": reference_quality(root, system), "live": True}
    names = list(result["video_scores"])
    window_scores = [{"start_ms": row["start_ms"], "end_ms": row["end_ms"], "scores": [float(result["curve"][i, 0])],
                      "fused": float(result["fused"][i, 0]), "audio": float(result["audio_scores"][i, 0]),
                      "audio_usable": bool(usable[i]),
                      "video": {name: float(result["video_scores"][name][i, 0]) for name in names}}
                     for i, row in enumerate(rows)]
    cuda = result["device"].startswith("cuda")
    elapsed = time.perf_counter() - begun
    report = {"ok": True, "model": model, "video": str(video.resolve()), "head_architecture": system,
              "device": result["device"], "video_duration_ms": info["duration_ms"],
              "analysis_start_ms": start, "analysis_end_ms": end, "video_width": info["width"],
              "video_height": info["height"], "windows": len(rows), "classes": ["Goal"], "events": events,
              "clips": clips, "thresholds": [rule["threshold"]], "timing_seconds": timings,
              "elapsed_seconds": elapsed, "end_to_end_seconds": elapsed,
              "real_time_factor": elapsed / ((end - start) / 1000),
              "timing_scope": "function entry through clip export; excludes Python imports/process startup",
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
              "peak_process_working_set_bytes": peak_process_working_set(),
              "context_bounds": "full_source_video_may_extend_beyond_analysis_range"}
    atomic_write_json(output / "window_scores.json", window_scores)
    atomic_write_json(output / "events.json", report)
    return report
