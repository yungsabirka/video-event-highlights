"""Compare E2E-Spot and centered SlowFast on the same six development matches."""

import argparse
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np
import torch

import run_sai19 as runner
from check_e2e_spot_goal import FILES, ROOT, SOURCE_REV, load_model
from evaluate_quality_threshold_transfer import evaluate, fit, make_candidates
from evaluate_sai19_validation_postprocessing import summarize
from prepare_sai_quality_scale import identity
from run_sai_goal_centered import WORK as SLOWFAST, prepare
from run_sai_goal_hypotheses import BUDGET
from video_event_highlights.inference.events import select_events

WORK = ROOT / "runs/e2e-spot-reference/full-validation"
NMS = 4000


def sampled_frames(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.average_rate != 25:
            raise ValueError(f"Expected 25 fps: {path}")
        stream.thread_count = 1
        origin = stream.start_time or 0
        last = -1
        for index, frame in enumerate(container.decode(stream)):
            if frame.pts is None or frame.is_corrupt:
                raise ValueError(f"Invalid decoded frame at index {index}: {path}")
            if index % 12:
                continue
            timestamp = round(float((frame.pts - origin) * stream.time_base) * 1000, 6)
            if timestamp <= last:
                raise ValueError(f"Invalid sample timestamp: {path}")
            last = timestamp
            rgb = frame.to_ndarray(format="rgb24")
            if rgb.shape[:2] != (224, 398):
                rgb = cv2.resize(rgb, (398, 224))
            yield timestamp, rgb


def overlap_scores(frames, predict, length):
    hop = length // 2
    pad = 5
    start = -pad
    buffer = []
    timestamps = []
    totals, support = [], []

    def apply():
        scores = predict(buffer, length)
        left, right = max(0, start), min(start + length, len(timestamps))
        for i in range(left, right):
            totals[i] += float(scores[i - start])
            support[i] += 1

    for timestamp, frame in frames:
        if not timestamps:
            buffer.extend([None] * pad)
        timestamps.append(timestamp)
        totals.append(0.)
        support.append(0)
        buffer.append(frame)
        if len(buffer) == length:
            apply()
            buffer = buffer[hop:]
            start += hop
    if buffer and (len(buffer) > length - hop or start < 0):
        apply()
    if not timestamps or not all(support):
        raise ValueError("At least one video sample received no prediction")
    return timestamps, [total / n for total, n in zip(totals, support, strict=True)]


def predictor(model, goal_index):
    @torch.inference_mode()
    def predict(frames, length):
        real = [i for i, frame in enumerate(frames) if frame is not None]
        rgb = torch.from_numpy(np.stack([frames[i] for i in real])).permute(0, 3, 1, 2).float() / 255
        mean = rgb.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = rgb.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        clip = torch.zeros((1, length, 3, 224, 398))
        clip[0, real] = (rgb - mean) / std
        scores = model(clip.cuda()).softmax(-1)[0, :, goal_index].cpu()
        if scores.shape != (length,) or not torch.isfinite(scores).all():
            raise ValueError("Invalid E2E-Spot output")
        return scores.tolist()
    return predict


def comparison(inputs, candidates):
    truth = inputs["extra_truth"]["Goal"]
    group = inputs["extra_grouped"]
    by_video = {video: rows[0]["match_id"] for video, rows in group.items()}
    matches = sorted(set(by_video.values()))
    if len(matches) != 6:
        raise ValueError("Expected six validation matches")
    report = {}
    for name, pred in candidates.items():
        folds = {}
        for match in matches:
            other = [r for r in pred if by_video[r["video"]] != match]
            heldout = [r for r in pred if by_video[r["video"]] == match]
            other_truth = {v: t for v, t in truth.items() if by_video[v] != match}
            heldout_truth = {v: t for v, t in truth.items() if by_video[v] == match}
            thresholds = fit(other, other_truth, len(matches) - 1)
            folds[match] = {k: {"threshold": t, **evaluate(heldout, heldout_truth, t)} for k, t in thresholds.items()}
        totals = {policy: {key: sum(fold[policy][key] for fold in folds.values()) for key in ("tp", "fp", "fn")}
                  for policy in next(iter(folds.values()))}
        ap = summarize({"Goal": pred}, {"Goal": truth}, {"Goal": 2.}, inputs["deltas"], by_video)
        report[name] = {"local_tight_ap": ap["local_tight_average_map"], "totals": totals, "folds": folds}
    return report


def run(inputs, minutes):
    runner.torch = torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for full-match inference")
    model, config, classes = load_model()
    model.cuda()
    predict = predictor(model, classes.index("Goal"))
    report = WORK / "comparison.json"
    group = inputs["extra_grouped"]
    score_path = SLOWFAST / "assessment-scores.pt"
    centered = runner.read_json(SLOWFAST / "comparison.json")
    if runner.digest(score_path) != centered["scores_sha256"][1]:
        raise ValueError("SlowFast scores changed")
    plan = {"source_commit": SOURCE_REV, "weights": FILES["checkpoint_088.pt"], "script": runner.digest(Path(__file__)),
            "adapter": runner.digest(ROOT / "scripts/check_e2e_spot_goal.py"), "budget": runner.digest(BUDGET),
            "parent": inputs["manifest_sha256"], "slowfast_scores": centered["scores_sha256"][1],
            "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__)}
    run_id = identity(plan)
    runner.frozen_json(WORK / "plan.json", plan)
    if report.exists():
        print(f"Already completed: {report}")
        return
    guard = runner.Budget(runner.read_json(BUDGET), minutes, work=WORK, budget_file=BUDGET)
    try:
        e2e, times = [], {}
        for i, (video, rows) in enumerate(group.items(), 1):
            guard.check(boundary=True)
            cache = WORK / "cache" / f"{i:02d}.pt"
            if not cache.exists():
                path = inputs["dataset"] / video
                if path.stat().st_mtime_ns != rows[0]["source_mtime_ns"]:
                    raise ValueError(f"Source video changed: {path}")
                start = time.perf_counter()
                def frames():
                    for frame in sampled_frames(path):
                        guard.check()
                        yield frame
                timestamps, scores = overlap_scores(frames(), predict, config["clip_len"])
                guard.cache_write(cache, {"identity": run_id, "video": video, "seconds": time.perf_counter() - start,
                                          "timestamps_ms": timestamps, "scores": scores})
                print(f"Validation half {i}/{len(group)} complete", flush=True)
            saved = runner.load_tensor(cache)
            if (saved["identity"] != run_id or saved["video"] != video or not saved["timestamps_ms"]
                    or any(not 0 <= p <= 1 for p in saved["scores"])):
                raise ValueError(f"Half cache provenance changed: {cache}")
            rows_for_nms = [{"start_ms": t, "end_ms": t, "scores": [p]}
                            for t, p in zip(saved["timestamps_ms"], saved["scores"], strict=True)]
            e2e.extend({**row, "video": video} for row in select_events(rows_for_nms, ["Goal"], [0.], NMS))
            times[video] = saved["seconds"]
        guard.check(boundary=True)
        scores = torch.load(score_path, map_location="cpu", weights_only=True)
        slowfast = make_candidates(group, ["Goal"], scores.double().numpy(), NMS, smooth_radius=2)["Goal"]
        results = comparison(inputs, {"e2e_spot": e2e, "slowfast_centered": slowfast})
        runner.atomic_json(report, {"identity": run_id, "results": results, "e2e_seconds_by_half": times,
                                    "nms_ms": NMS, "e2e_step_ms_nominal": 480})
        print(f"Stage complete: {report}", flush=True)
    except runner.StopRun as error:
        print(str(error), flush=True)
    finally:
        guard.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--session-minutes", type=float)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    inputs, _, _, _, _ = prepare()
    if args.check:
        assert len(inputs["extra_grouped"]) == 12 and sum(map(len, inputs["extra_truth"]["Goal"].values())) == 16
        print("Six validation matches and 16 Goal annotations verified")
        return
    if args.session_minutes is None or not math.isfinite(args.session_minutes) or args.session_minutes <= 0:
        parser.error("Specify positive --session-minutes")
    WORK.mkdir(parents=True, exist_ok=True)
    with runner.locked_session(WORK, args.resume):
        run(inputs, args.session_minutes)


if __name__ == "__main__":
    main()
