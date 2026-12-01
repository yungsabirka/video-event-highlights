"""Compare a log-mel CNN and its score fusion with the frozen SlowFast Goal detector."""

import argparse
from collections import defaultdict
import math
from pathlib import Path
import time

import av
import numpy as np
import torch
from torch import nn

import run_sai_goal_long_context as video_control
from evaluate_quality_threshold_transfer import evaluate, fit
from evaluate_sai19_validation_postprocessing import summarize, transform_scores
from run_sai_goal_hypotheses import seed_everything, train_model

baseline = video_control.before_after
runner, ROOT = video_control.runner, video_control.ROOT
WORK = ROOT / "runs/sai-goal-audio"
BUDGET = ROOT / "configs/goal-audio-budget.json"
CLASSES = ["Goal"]
SPLITS = ("train", "calibration", "assessment")
SEED = 42
RATE = 16000
HOP_MS = 40
HOP = RATE * HOP_MS // 1000
FFT = 1024
MELS = 40
FRAMES = 8000 // HOP_MS
MIN_COVERAGE = 0.95
AUDIO_WEIGHTS = (0., 0.25, 0.5, 0.75)
PRIMARY = "max_1_fp_per_match"


class GoalAudio(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, 3, stride=2, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.BatchNorm2d(24), nn.ReLU(),
            nn.AvgPool2d((1, 5)), nn.Flatten(), nn.Linear(24 * 5 * 5, 1),
        )

    def forward(self, spectra, _mask):
        return self.features(spectra.float().unsqueeze(1) / 255)


class LogMel:
    def __init__(self):
        self.window = torch.hann_window(HOP)
        frequencies = torch.fft.rfftfreq(FFT, 1 / RATE)
        mel_max = math.log1p((RATE / 2) / 700)
        edges = 700 * torch.expm1(torch.linspace(0, mel_max, MELS + 2))
        lower = (frequencies[:, None] - edges[:-2]) / (edges[1:-1] - edges[:-2])
        upper = (edges[2:] - frequencies[:, None]) / (edges[2:] - edges[1:-1])
        self.filters = torch.minimum(lower, upper).clamp_min_(0)

    def __call__(self, samples, guard):
        frames = torch.from_numpy(samples).reshape(-1, HOP)
        spectra = []
        for block in frames.split(2048):
            guard.check()
            fft = torch.fft.rfft(block * self.window, n=FFT) / self.window.sum()
            db = 10 * (fft.abs().square() @ self.filters).clamp_min_(1e-10).log10_()
            spectra.append(((db.clamp_(-100, 0) + 100) * 2.55).round_().to(torch.uint8))
        return torch.cat(spectra)


def video_origin(stream):
    return float((stream.start_time or 0) * stream.time_base)


def decode_span(container, audio, video, origin, first, last, guard):
    """Place resampled audio on the video timeline, leaving uncovered samples empty."""
    samples = np.zeros(last - first, dtype=np.float32)
    covered = np.zeros(last - first, dtype=bool)
    seek = max(0., origin + first / RATE - 2)
    container.seek(round(seek / video.time_base), stream=video, backward=True)
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=RATE)
    previous_end = None

    def place(frame):
        nonlocal previous_end
        if frame.pts is None:
            raise ValueError("Resampled audio frame has no timestamp")
        start = round((float(frame.pts * frame.time_base) - origin) * RATE)
        if previous_end is not None and abs(start - previous_end) <= RATE // 500:
            start = previous_end
        previous_end = start + frame.samples
        lo, hi = max(first, start), min(last, previous_end)
        if lo < hi:
            samples[lo - first:hi - first] = frame.to_ndarray()[0, lo - start:hi - start]
            covered[lo - first:hi - first] = True

    for index, packet in enumerate(container.demux(audio)):
        if index % 256 == 0:
            guard.check()
        for frame in packet.decode():
            for result in resampler.resample(frame):
                place(result)
        if previous_end is not None and previous_end >= last:
            break
    for result in resampler.resample(None):
        place(result)
    return samples, covered


def window_spans(rows):
    starts = sorted((round(row["start_ms"] / HOP_MS), index) for index, row in enumerate(rows))
    span, end = [], 0
    for start, index in starts:
        if span and (start > end or start - span[0][0] >= 3000):
            yield span, end
            span = []
        span.append((start, index))
        end = start + FRAMES
    if span:
        yield span, end


def extract(path, rows, log_mel, guard):
    spectra = torch.zeros((len(rows), MELS, FRAMES), dtype=torch.uint8)
    usable = torch.zeros(len(rows), dtype=torch.bool)
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return spectra, usable
        video, audio = container.streams.video[0], container.streams.audio[0]
        origin = video_origin(video)
        for span, end in window_spans(rows):
            first = span[0][0]
            samples, covered = decode_span(container, audio, video, origin, first * HOP, end * HOP, guard)
            features = log_mel(samples, guard).T
            for start, index in span:
                lo = start - first
                hi = lo + FRAMES
                spectra[index].copy_(features[:, lo:hi])
                usable[index] = bool(covered[lo * HOP:hi * HOP].mean() >= MIN_COVERAGE)
    return spectra, usable


def read_split(dataset, blocks, split, guard, run_id):
    rows = [row for block in blocks for row in block]
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[row["video_path"]].append(index)
    spectra = torch.empty((len(rows), MELS, FRAMES), dtype=torch.uint8)
    usable = torch.empty(len(rows), dtype=torch.bool)
    log_mel = LogMel()
    extraction_seconds = 0.
    for number, (video, indices) in enumerate(grouped.items(), 1):
        guard.check(boundary=True)
        path = dataset / video
        if path.stat().st_mtime_ns != rows[indices[0]]["source_mtime_ns"]:
            raise ValueError(f"Source video changed: {path}")
        cache = WORK / "cache" / split / f"{number:04d}.pt"
        if cache.exists():
            payload = runner.load_tensor(cache)
        else:
            started = time.perf_counter()
            features, available = extract(path, [rows[i] for i in indices], log_mel, guard)
            payload = {"identity": run_id, "video": video, "spectra": features, "usable": available,
                       "extraction_seconds": time.perf_counter() - started}
            guard.cache_write(cache, payload)
        features, available = payload["spectra"], payload["usable"]
        if (payload["identity"] != run_id or payload["video"] != video
                or features.shape != (len(indices), MELS, FRAMES) or features.dtype != torch.uint8
                or available.shape != (len(indices),) or available.dtype != torch.bool):
            raise ValueError(f"Invalid audio cache: {cache}")
        spectra[indices], usable[indices] = features, available
        extraction_seconds += payload["extraction_seconds"]
        if number % 20 == 0 or number == len(grouped):
            print(f"{split}: audio cache {number}/{len(grouped)}", flush=True)
    return spectra, usable, extraction_seconds


def candidates(group, scores, available=None):
    if available is not None and not available.all():
        sizes = np.cumsum([len(rows) for rows in group.values()])
        smoothed = np.concatenate([transform_scores(block, smooth_radius=1)
                                   for block in np.split(scores, sizes[:-1])])
        return baseline.make_candidates(group, CLASSES, np.where(available, smoothed, -1.), 4000)["Goal"]
    return baseline.make_candidates(group, CLASSES, scores, 4000, smooth_radius=1)["Goal"]


def compare(inputs, video, audio, usable):
    group, truth = inputs["extra_grouped"], inputs["extra_truth"]["Goal"]
    by_video = {name: rows[0]["match_id"] for name, rows in group.items()}
    matches = sorted(set(by_video.values()))
    video_candidates = candidates(group, video)
    results = baseline.comparison(inputs, {"video_only": video_candidates,
                                           "audio_only": candidates(group, audio, usable)})
    mixed = {0.: video_candidates}
    if usable.any():
        mixed.update({weight: candidates(group, np.where(usable, (1 - weight) * video + weight * audio, video))
                      for weight in AUDIO_WEIGHTS[1:]})
    folds, heldout_candidates = {}, []
    for match in matches:
        fit_truth = {name: points for name, points in truth.items() if by_video[name] != match}
        hold_truth = {name: points for name, points in truth.items() if by_video[name] == match}
        options = []
        for weight, predictions in mixed.items():
            fit_predictions = [row for row in predictions if by_video[row["video"]] != match]
            thresholds = fit(fit_predictions, fit_truth, len(matches) - 1)
            counts = evaluate(fit_predictions, fit_truth, thresholds[PRIMARY])
            options.append((counts["tp"], -counts["fp"], -weight, thresholds))
        _, _, negative_weight, thresholds = max(options, key=lambda option: option[:3])
        weight = -negative_weight or 0.
        held = [row for row in mixed[weight] if by_video[row["video"]] == match]
        heldout_candidates.extend(held)
        folds[match] = {"audio_weight": weight, **{
            key: {"threshold": threshold, **evaluate(held, hold_truth, threshold)}
            for key, threshold in thresholds.items()
        }}
    totals = {policy: {key: sum(fold[policy][key] for fold in folds.values()) for key in ("tp", "fp", "fn")}
              for policy in results["video_only"]["totals"]}
    ap = summarize({"Goal": heldout_candidates}, {"Goal": truth}, {"Goal": 2.}, inputs["deltas"], by_video)
    results["video_plus_audio"] = {"totals": totals, "folds": folds,
                                   "local_tight_ap": ap["local_tight_average_map"]}
    return results


def prepare():
    inputs, _, parts, labels, counts = baseline.prepare()
    path = video_control.WORK / "assessment-scores.pt"
    reference = runner.read_json(video_control.WORK / "comparison.json")
    plan = runner.read_json(video_control.WORK / "plan.json")
    if (baseline.extractors.identity(plan) != reference["identity"]
            or plan["parent"] != inputs["manifest_sha256"] or plan["counts"] != counts
            or runner.digest(path) != reference["scores_sha256"]):
        raise ValueError("Frozen SlowFast comparison does not match the audio split")
    rows = [row for block in parts[2][2] for row in block]
    group = inputs["extra_grouped"]
    if rows != [row for block in group.values() for row in block]:
        raise ValueError("SlowFast and audio window order differ")
    if any(row["end_ms"] - row["start_ms"] != 8000 for part in parts for block in part[2] for row in block):
        raise ValueError("Expected 8-second audio windows")
    return inputs, parts, labels, counts, baseline.score_matrix(path, group, CLASSES), reference


@torch.inference_mode()
def score_audio(model, spectra, usable, size, guard):
    model.eval()
    device = next(model.parameters()).device
    scores = torch.zeros((len(spectra), 1))
    for indices in usable.nonzero().flatten().split(size):
        guard.check()
        if len(indices):
            batch = spectra[indices].to(device)
            scores[indices] = model(batch, None).sigmoid().cpu()
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite audio predictions")
    return scores


def run(prepared, minutes):
    inputs, parts, labels, counts, video, reference = prepared
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the manual audio pilot")
    environment = {"torch": str(torch.__version__), "pyav": av.__version__, "numpy": np.__version__,
                   "gpu": torch.cuda.get_device_name()}
    code = (Path(__file__), ROOT / "scripts/run_sai_goal_hypotheses.py",
            ROOT / "scripts/evaluate_quality_threshold_transfer.py", ROOT / "scripts/evaluate_e2e_spot_validation.py",
            ROOT / "scripts/evaluate_sai19_validation_postprocessing.py")
    plan = {"source": inputs["manifest_sha256"], "control": reference["identity"],
            "control_scores_sha256": reference["scores_sha256"], "counts": counts, "seed": SEED,
            "rate": RATE, "hop_ms": HOP_MS, "fft": FFT, "mels": MELS, "frames": FRAMES,
            "minimum_coverage": MIN_COVERAGE, "audio_weights": list(AUDIO_WEIGHTS),
            "environment": environment, "budget_sha256": runner.digest(BUDGET),
            "code_sha256": {p.name: runner.digest(p) for p in code}}
    run_id = baseline.extractors.identity(plan)
    runner.frozen_json(WORK / "plan.json", plan)
    report = WORK / "comparison.json"
    if report.exists():
        if runner.read_json(report)["identity"] != run_id:
            raise ValueError("Saved comparison belongs to a different audio run")
        print(f"Already completed: {report}")
        return
    budget = runner.read_json(BUDGET)
    guard = runner.Budget(budget, minutes, work=WORK, budget_file=BUDGET)
    best, scores_path = WORK / "best.pt", WORK / "assessment-scores.pt"
    try:
        guard.check(boundary=True)
        seed_everything(SEED)
        model = GoalAudio().cuda()

        def load(index):
            return read_split(inputs["dataset"], parts[index][2], SPLITS[index], guard, run_id)

        if not best.exists():
            data, summaries = [], {}
            for index in (0, 1):
                spectra, usable, elapsed = load(index)
                target = labels[index][usable]
                if not target.any() or target.all():
                    raise ValueError(f"Audio coverage leaves only one class in {SPLITS[index]}")
                data.append((spectra[usable], torch.zeros(int(usable.sum()), dtype=torch.bool), target))
                summaries[SPLITS[index]] = {"usable": len(target), "positive": int(target.sum()),
                                            "extraction_seconds": elapsed}
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            epoch = train_model(model, optimizer, *data, budget["head_batch_size"], budget["max_epochs"],
                                budget["patience"], guard, WORK, run_id)
            runner.atomic_bytes(best, runner.tensor_bytes({"identity": run_id, "epoch": epoch,
                                "model": model.state_dict(), "coverage": summaries}))
            del data, spectra, optimizer
        checkpoint = runner.load_tensor(best)
        if checkpoint["identity"] != run_id:
            raise ValueError("Audio checkpoint provenance changed")
        model.load_state_dict(checkpoint["model"])
        if not scores_path.exists():
            spectra, usable, elapsed = load(2)
            started = time.perf_counter()
            scores = score_audio(model, spectra, usable, budget["head_batch_size"], guard)
            runner.atomic_bytes(scores_path, runner.tensor_bytes({"identity": run_id, "scores": scores, "usable": usable,
                "extraction_seconds": elapsed, "scoring_seconds": time.perf_counter() - started}))
            del spectra
        payload = runner.load_tensor(scores_path)
        scores, usable = payload["scores"], payload["usable"]
        if (payload["identity"] != run_id or scores.shape != video.shape or usable.shape != (len(video),)
                or usable.dtype != torch.bool or not torch.isfinite(scores).all()
                or not ((0 <= scores) & (scores <= 1)).all()):
            raise ValueError("Invalid audio score cache")
        guard.check(boundary=True)
        results = compare(inputs, video, scores.numpy(), usable.numpy()[:, None])
        if results["video_only"] != reference["results"]["context_16s"]:
            raise ValueError("SlowFast reference did not reproduce")
        coverage = {**checkpoint["coverage"], "assessment": {"usable": int(usable.sum()),
            "positive": int(labels[2][usable].sum()), "extraction_seconds": payload["extraction_seconds"],
            "scoring_seconds": payload["scoring_seconds"]}}
        runner.atomic_json(report, {"identity": run_id, "best_epoch": checkpoint["epoch"], "coverage": coverage,
            "weights_sha256": runner.digest(best), "scores_sha256": runner.digest(scores_path), "results": results})
        print(f"Stage complete: {report}", flush=True)
    except runner.StopRun as error:
        print(str(error), flush=True)
    finally:
        guard.close()


def check(prepared):
    class Guard:
        def check(self):
            pass

    inputs, _, _, _, video, reference = prepared
    rows = next(iter(inputs["extra_grouped"].values()))[:4]
    spectra, usable = extract(inputs["dataset"] / rows[0]["video_path"], rows, LogMel(), Guard())
    if not usable.all() or not spectra.any():
        raise ValueError("Real audio smoke check did not produce usable spectrograms")
    seed_everything(SEED)
    model = GoalAudio()
    logits = model(spectra, None)
    loss = nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([[0.], [1.], [0.], [1.]]))
    loss.backward()
    scores = score_audio(model, spectra, usable, 2, Guard())
    if not torch.isfinite(loss) or scores.shape != logits.shape:
        raise ValueError("Audio model smoke check failed")
    results = compare(inputs, video, np.zeros_like(video), np.zeros_like(video, dtype=bool))
    if (results["video_only"] != reference["results"]["context_16s"]
            or results["video_plus_audio"]["totals"] != results["video_only"]["totals"]
            or results["video_plus_audio"]["local_tight_ap"] != results["video_only"]["local_tight_ap"]
            or any(fold["audio_weight"] for fold in results["video_plus_audio"]["folds"].values())):
        raise ValueError("SlowFast baseline or missing-audio fallback did not reproduce")
    print("Real log-mel features, CPU forward/backward, frozen SlowFast and missing-audio fallback verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true")
    action.add_argument("--resume", action="store_true")
    parser.add_argument("--session-minutes", type=float)
    args = parser.parse_args()
    if not args.check and (args.session_minutes is None or not math.isfinite(args.session_minutes)
                           or args.session_minutes <= 0):
        parser.error("Specify positive --session-minutes")
    torch.set_num_threads(1 if args.check else 2)
    runner.torch = torch
    prepared = prepare()
    if args.check:
        check(prepared)
        return
    WORK.mkdir(parents=True, exist_ok=True)
    with runner.locked_session(WORK, args.resume):
        run(prepared, args.session_minutes)


if __name__ == "__main__":
    main()
