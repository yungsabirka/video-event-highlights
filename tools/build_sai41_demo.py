r"""Turn the frozen SAI-41B Goal confirmation scores into demo results.

For one frozen candidate and mode (default: SlowFast-R50 binary head + audio fusion,
primary threshold ``max_1_fp_per_match``) this rebuilds exactly the predictions that
``scripts/run_sai_goal_confirmation.py`` scored, using its own functions and cached
scores. No model runs and nothing is refitted. It then writes one ``analyse-video``-style
folder per half, so ``veh serve`` lists them:

    outputs/sai41-NN-<match>-h<half>/events.json, window_scores.json, clip-NNN.mp4

The pooled TP/FP/FN are recomputed and must equal the SAI-41B report, otherwise
nothing is written. Run from the project root (it puts scripts/ and src/ on the path):

    .\.venv-dev\Scripts\python.exe toolsuild_sai41_demo.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path.cwd().resolve()
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import run_sai_goal_confirmation as confirmation  # noqa: E402  (frozen SAI-41B code)

from video_event_highlights.common.io import atomic_write_json as write_json  # noqa: E402
from video_event_highlights.inference.events import context_intervals  # noqa: E402
from video_event_highlights.video.export import export_clip, probe  # noqa: E402

frozen, runner, audio, WORK = confirmation.frozen, confirmation.runner, confirmation.audio, confirmation.WORK
PRIMARY = "max_1_fp_per_match"
DESCRIPTION = {
    "slowfast-binary": "SlowFast-R50 (Kinetics-400, frozen) full-frame features → binary Goal head",
    "x3d-binary": "X3D-S (Kinetics-400, frozen) features → binary Goal head",
    "resnet-pooling-binary": "ResNet-18 (ImageNet, frozen) frame features → temporal pooling, binary Goal head",
}


def checked(path: Path):
    """Load a cached tensor after checking it against its SHA-256 sidecar."""
    sidecar = path.with_suffix(path.suffix + ".sha.json")
    if runner.digest(path) != runner.read_json(sidecar)["sha256"]:
        raise ValueError(f"Cached file changed: {path}")
    return torch.load(path, weights_only=True, map_location="cpu")


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--candidate", default="slowfast-binary")
    parser.add_argument("--mode", default="video_plus_audio", choices=("video_only", "video_plus_audio"))
    parser.add_argument("--output-prefix", default="outputs/sai41")
    args = parser.parse_args()

    summary = runner.read_json(WORK / "summary.json")
    if not summary["all_eight_candidates_complete"] or summary["test_used"] or summary["thresholds_refitted"]:
        raise ValueError("SAI-41B is not complete")
    report_ref = summary["reports"][args.candidate]
    if runner.digest(ROOT / report_ref["path"]) != report_ref["sha256"]:
        raise ValueError("SAI-41B report changed")
    report = runner.read_json(ROOT / report_ref["path"])["results"][args.mode]
    freeze = runner.read_json(ROOT / "runs/sai-goal-confirmation-freeze/plan.json")
    plan = runner.read_json(WORK / "plan.json")
    point = freeze["candidates"][args.candidate]["modes"][args.mode]
    threshold = point["thresholds"][PRIMARY]

    grouped = {v["video_path"]: frozen.metadata_rows(v) for v in plan["videos"]}
    values, sound, usable, shifts = [], [], [], []
    for half, rows in enumerate(grouped.values()):
        values.append(checked(WORK / f"cache/scores/{args.candidate}/half-{half:02d}.pt")["scores"])
        parts = [checked(path) for path in sorted((WORK / f"cache/audio/half-{half:02d}").glob("*.pt"))]
        sound.append(torch.cat([p["scores"] for p in parts])); usable.append(torch.cat([p["usable"] for p in parts]))
        shifts.append(checked(WORK / f"cache/offsets/half-{half:02d}.pt")["offsets_ms"])
        if len(values[-1]) != len(rows) or len(sound[-1]) != len(rows):
            raise ValueError("Cached scores do not match the window schedule")
    values = torch.cat(values).double().numpy(); sound = torch.cat(sound).double().numpy()
    available = torch.cat(usable).numpy()[:, None]; shift = torch.cat(shifts).double().numpy()
    # Same fusion and post-processing as evaluate_fixed() in the SAI-41B runner.
    mixed = np.where(available, (1 - point["audio_weight"]) * values + point["audio_weight"] * sound, values)
    offsets = shift if point["offset_regressor"] else np.zeros_like(values)
    predictions = frozen.screening.candidates(grouped, mixed, point["variant"], offsets)

    truth = {v: [] for v in grouped}
    for item in runner.read_json(ROOT / plan["labels_path"])["data"]:
        video = item["inputs"][0]["path"]
        if video in grouped:
            events, _ = confirmation.normalise_events(item["events"], grouped[video][0]["duration_ms"])
            truth[video] = sorted({e["position_ms"] for e in events if e["head"] == "action" and e["label"] == "Goal"})
    pooled = audio.evaluate(predictions, truth, threshold)
    expected = report["policies"][PRIMARY]
    if any(pooled[k] != expected[k] for k in ("tp", "fp", "fn")):
        raise ValueError(f"Rebuilt predictions differ from the SAI-41B report: {pooled} vs {expected}")
    print(f"Reproduced SAI-41B {args.candidate}/{args.mode}: {pooled}", flush=True)

    ffmpeg, ffprobe = [ROOT / f".tools/ffmpeg/bin/{name}.exe" for name in ("ffmpeg", "ffprobe")]
    task = __import__("tomllib").loads((ROOT / "configs/task.toml").read_text(encoding="utf-8"))
    before, after = task["highlights"]["context_before_ms"], task["highlights"]["context_after_ms"]
    model = {
        "name": f"{args.candidate} · {args.mode.replace('_', ' ')}",
        "description": DESCRIPTION.get(args.candidate, args.candidate)
        + (f"; late fusion with the audio model (weight {point['audio_weight']})" if point["audio_weight"] else ""),
        "source": "SAI-41B Goal confirmation (frozen scores, no refitting)",
        "report": report_ref["path"], "report_sha256": report_ref["sha256"],
        "threshold_policy": PRIMARY, "threshold": threshold, "postprocessing": point["variant"],
        "tolerance_ms": 2500,
        "panel": {**{k: pooled[k] for k in ("tp", "fp", "fn")}, "f1": expected["f1"], "precision": expected["precision"],
                  "recall": expected["recall"], "halves": len(grouped), "matches": summary["matches"]},
        "selection_note": "Chosen as the demo model after the confirmation run, so these numbers are not an independent test of that choice.",
    }

    start = 0
    for half, (video, rows) in enumerate(grouped.items()):
        mine = [p for p in predictions if p["video"] == video]
        counts = audio.evaluate(mine, {video: truth[video]}, threshold)
        curve = audio.transform_scores(mixed[start:start + len(rows)], smooth_radius=point["variant"]["smooth_radius"])
        start += len(rows)
        events = sorted(({"class": "Goal", "timestamp_ms": p["timestamp_ms"], "score": p["score"]}
                         for p in mine if p["score"] >= threshold), key=lambda e: e["timestamp_ms"])
        source = ROOT / plan["dataset_root"] / video
        info = probe(source, ffprobe)
        match = Path(video).parts[-2].split(" ", 3)[-1]
        folder = ROOT / f"{args.output_prefix}-{half + 1:02d}-{slug(match)}-h{rows[0]['half']}"
        if (folder / "events.json").is_file():
            print(f"skip {folder.name} (exists)"); continue
        folder.mkdir(parents=True, exist_ok=True)
        intervals = context_intervals(events, info["duration_ms"], before, after)
        clips = []
        for i, interval in enumerate(intervals):
            name = f"clip-{i + 1:03d}.mp4"
            if not (folder / name).is_file():
                export_clip(source, folder / name, interval["start_ms"], interval["end_ms"], ffmpeg, ffprobe, "fast", 20)
            clips.append({**interval, "file": name, "actual_duration_ms": probe(folder / name, ffprobe)["duration_ms"]})
        write_json(folder / "window_scores.json",
                   [{"start_ms": r["start_ms"], "end_ms": r["end_ms"], "scores": [round(float(s), 5)]}
                    for r, s in zip(rows, curve[:, 0])])
        write_json(folder / "events.json", {
            "ok": True, "model": {**model, "half_counts": counts}, "video": str(source.resolve()),
            "head_architecture": args.candidate, "video_duration_ms": info["duration_ms"],
            "analysis_start_ms": 0, "analysis_end_ms": info["duration_ms"],
            "video_width": info["width"], "video_height": info["height"], "windows": len(rows),
            "classes": ["Goal"], "events": events, "clips": clips, "thresholds": [threshold],
            "context_bounds": "full_source_video"})
        print(f"{folder.name}: {len(events)} events, {len(clips)} clips, half counts {counts}", flush=True)


if __name__ == "__main__":
    main()
