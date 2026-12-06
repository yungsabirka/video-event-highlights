r"""Check a ``veh analyse-goal`` result of one evaluated half against the cached experiment scores.

The single-video pipeline must give what the experiments scored for the same half:

* window scores of every video model and of the audio model (max |difference| <= 1e-4);
* the same events as the frozen rule gives on the cached scores;
* cached counts of the whole match equal to the experiment report.

Panels: ``confirmation`` (SAI-41B, 12 halves) and ``fresh`` (12 matches of the retraining check, 24 halves).
The ``fusion`` system has cached scores on the fresh panel only. Run from the project root:

    .\.venv-dev\Scripts\python.exe tools\verify_goal_demo.py outputs\demo\jobs\<id>\result --panel confirmation --half 0

Nothing is fitted and no result file of the experiments is changed; the summary is printed and saved as
``verification.json`` next to the checked result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path.cwd().resolve()
if str(ROOT / "src") not in sys.path and not any(Path(p, "video_event_highlights").is_dir() for p in sys.path if p):
    sys.path.insert(0, str(ROOT / "src"))

from video_event_highlights.data.protocol import normalise_events  # noqa: E402
from video_event_highlights.inference import goal  # noqa: E402

TOLERANCE = 1e-4


def cached_audio(code, work: Path, half: int):
    parts = [code.runner.load_tensor(path) for path in sorted((work / f"cache/audio/half-{half:02d}").glob("*.pt"))]
    return (torch.cat([p["scores"] for p in parts]).double().numpy(), torch.cat([p["usable"] for p in parts]).numpy())


def cached_video(code, system: str, panel: str, work: Path, half: int, video: str) -> dict:
    load = code.runner.load_tensor
    if system == "x3d-audio":
        head = "x3d-binary" if panel == "confirmation" else "x3d-seed42"
        return {"x3d": load(work / f"cache/scores/{head}/half-{half:02d}.pt")["scores"].double().numpy()}
    if panel != "fresh":
        raise ValueError("The fusion system has cached scores on the fresh panel only")
    scores = {}
    for name in goal.MODELS:
        seeds = []
        for seed in goal.SEEDS:
            folds = [load(ROOT / goal.RETRAIN / f"fresh-scores/{name}-seed{seed}-fold{fold}.pt")["scores"][video]
                     for fold in range(goal.FOLDS)]
            seeds.append(torch.stack(folds).mean(0).double().numpy())
        scores[name] = np.mean(seeds, 0)
    return scores


def goal_truth(labels: Path, videos: dict) -> dict:
    truth = {}
    for item in json.loads(labels.read_text(encoding="utf-8"))["data"]:
        video = item["inputs"][0]["path"]
        if video in videos:
            events, _ = normalise_events(item["events"], videos[video]["duration_ms"])
            truth[video] = sorted({e["position_ms"] for e in events if e["head"] == "action" and e["label"] == "Goal"})
    return truth


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("result", type=Path, help="Folder with events.json and window_scores.json")
    parser.add_argument("--panel", choices=("confirmation", "fresh"), required=True)
    parser.add_argument("--half", type=int, required=True, help="Index of the half in the panel plan (from 0)")
    args = parser.parse_args()

    code = goal.frozen_code(ROOT)
    work = ROOT / ("runs/sai-goal-confirmation" if args.panel == "confirmation" else "runs/sai-goal-fresh-panel")
    plan = code.runner.read_json(work / "plan.json")
    item = plan["videos"][args.half]
    video = item["video_path"]
    report = json.loads((args.result / "events.json").read_text(encoding="utf-8"))
    rows = json.loads((args.result / "window_scores.json").read_text(encoding="utf-8"))
    system = report["model"]["system"]
    source = (ROOT / plan["dataset_root"] / video).resolve()
    if Path(report["video"]).resolve() != source:
        raise ValueError(f"The result is for another video: {report['video']}")
    expected_rows = code.frozen.metadata_rows(item)
    if [(r["start_ms"], r["end_ms"]) for r in rows] != [(r["start_ms"], r["end_ms"]) for r in expected_rows]:
        raise ValueError("Window schedule differs from the experiment (analyse the whole half)")

    # 1. Window scores.
    sound, usable = cached_audio(code, work, args.half)
    scores = cached_video(code, system, args.panel, work, args.half, video)
    differences = {f"video {name}": float(np.abs(np.array([r["video"][name] for r in rows]) - values[:, 0]).max())
                   for name, values in scores.items()}
    differences["audio"] = float(np.abs(np.array([r["audio"] for r in rows]) - sound[:, 0]).max())
    same_mask = bool((np.array([r["audio_usable"] for r in rows]) == usable).all())

    # 2. Events of the frozen rule on the cached scores (same half and the other half of the match).
    def cached_events(half: int, half_item: dict):
        a, u = (sound, usable) if half == args.half else cached_audio(code, work, half)
        v = scores if half == args.half else cached_video(code, system, args.panel, work, half, half_item["video_path"])
        half_rows = goal.window_rows(half_item["video_path"], half_item["duration_ms"])
        fused, _, candidates, rule = goal.decide(code, system, half_rows, v, a, u)
        return fused, [c for c in candidates if c["score"] >= rule["threshold"]], rule

    fused, expected, rule = cached_events(args.half, item)
    expected.sort(key=lambda e: e["timestamp_ms"])
    differences["fused"] = float(np.abs(np.array([r["fused"] for r in rows]) - fused[:, 0]).max())
    got = report["events"]
    same_events = (len(got) == len(expected) and all(
        abs(a["timestamp_ms"] - b["timestamp_ms"]) < 1e-6 and abs(a["score"] - b["score"]) <= TOLERANCE
        for a, b in zip(got, expected)))

    # 3. Counts of the whole match on the cached scores against the experiment report.
    halves = {i: v for i, v in enumerate(plan["videos"]) if v["match_id"] == item["match_id"]}
    labels = ROOT / plan["labels_path"] if args.panel == "confirmation" else ROOT / plan["dataset_root"] / "valid.json"
    truth = goal_truth(labels, {v["video_path"]: v for v in halves.values()})
    counts, half_counts = {"tp": 0, "fp": 0, "fn": 0}, None
    for i, half_item in halves.items():
        selected = cached_events(i, half_item)[1]
        for e in selected:
            e["video"] = half_item["video_path"]
        c = code.audio.evaluate(selected, {half_item["video_path"]: truth[half_item["video_path"]]}, rule["threshold"])
        counts = {k: counts[k] + c[k] for k in counts}
        if i == args.half:
            half_counts = c
    if system == "x3d-audio" and args.panel == "confirmation":
        reference = code.runner.read_json(work / "reports/x3d-binary.json")["results"]["video_plus_audio"]
        reported = reference["per_match_primary"][item["match_id"]]
    else:
        fresh = code.runner.read_json(ROOT / goal.RETRAIN / "fresh-report.json")["results"]
        entry = fresh["systems"]["retrained-fusion"] if system == "fusion" else fresh["baseline_frozen_sai41"]["x3d-seed42"]
        reported = entry["video_plus_audio"]["per_match_primary"][item["match_id"]]
    reported = {k: reported[k] for k in ("tp", "fp", "fn")}

    summary = {
        "system": system, "panel": args.panel, "half": args.half, "video": video, "windows": len(rows),
        "max_abs_difference": differences, "tolerance": TOLERANCE, "audio_mask_equal": same_mask,
        "scores_match": same_mask and all(value <= TOLERANCE for value in differences.values()),
        "events": len(got), "events_from_cached_scores": len(expected), "events_match": same_events,
        "threshold": rule["threshold"], "goals_annotated_in_half": len(truth[video]), "half_counts": half_counts,
        "match_counts_from_cached_scores": counts, "match_counts_in_report": reported,
        "report_reproduced": counts == reported,
        "processing_seconds": report["end_to_end_seconds"], "video_seconds": report["video_duration_ms"] / 1000,
        "timing_seconds": report["timing_seconds"], "device": report.get("device"),
        "peak_cuda_allocated_bytes": report.get("peak_cuda_allocated_bytes"),
    }
    summary["ok"] = summary["scores_match"] and same_events and summary["report_reproduced"]
    (args.result / "verification.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    raise SystemExit(0 if summary["ok"] else 1)


if __name__ == "__main__":
    main()
