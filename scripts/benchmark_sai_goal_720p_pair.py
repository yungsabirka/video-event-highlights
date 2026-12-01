"""Measure uncached SlowFast extraction on the same sparse windows at 224p and 720p."""

import argparse
from pathlib import Path
import statistics
import time

import torch

from evaluate_sai_goal_720p_pair import FAMILY, OUTPUT, ROOT, parent, runner
from video_event_highlights.features.video_models import FrozenVideoExtractor


def setup():
    alignment = runner.read_json(OUTPUT / "alignment.json")
    prior = runner.read_json(OUTPUT / "score-plan.json")
    plan = runner.read_json(parent.WORK / "plan.json")
    if (runner.digest(OUTPUT / "alignment.json") != prior["alignment_sha256"]
            or parent.identity(plan) != prior["pilot_identity"]):
        raise ValueError("The aligned pair or the window plan changed")
    sources = {"224p": ROOT / alignment["low"], "720p": ROOT / alignment["high"]}
    source_stats = {name: path.stat() for name, path in sources.items()}
    high_stat = source_stats["720p"]
    if (high_stat.st_size, high_stat.st_mtime_ns) != (prior["size"], prior["mtime_ns"]):
        raise ValueError("The 720p file changed after the score comparison")
    dataset = ROOT / parent.toml("task.toml")["dataset"]["root"]
    low_name = sources["224p"].relative_to(dataset).as_posix()
    rows = sorted((r["window"] for r in plan["samples"][1] if r["window"]["video_path"] == low_name),
                  key=lambda r: r["start_ms"])
    if len(rows) != 20 or any(r["source_mtime_ns"] != source_stats["224p"].st_mtime_ns for r in rows):
        raise ValueError("Expected the same 20 windows and unchanged 224p source")
    return rows, sources, source_stats, prior


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify paths and plans only")
    args = parser.parse_args()
    rows, sources, stats, prior = setup()
    if args.check:
        print(f"{len(rows)} matched windows; both sources verified")
        return
    output = OUTPUT / "speed-comparison.json"
    if output.exists():
        parser.error(f"A timing report already exists: {output}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the laptop timing comparison")
    torch.set_num_threads(2)
    runner.torch = torch
    weights = runner.read_json(ROOT / "configs/video-weights.json")[FAMILY]
    if weights["sha256"] != prior["extractor_sha256"]:
        raise ValueError("The frozen extractor differs from the score comparison")
    model = FrozenVideoExtractor(FAMILY, ROOT / weights["path"], weights["sha256"]).cuda()

    def time_window(name, row):
        source = sources[name]
        window = {**row, "video_path": source.name, "source_mtime_ns": stats[name].st_mtime_ns}
        torch.cuda.synchronize()
        start = time.perf_counter()
        features, _ = runner.extract_chunk(FAMILY, model, source.parent, [window], lambda: None, *prior["configs"])
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if tuple(features.shape) != (1, 4, 2304) or not torch.isfinite(features).all():
            raise ValueError("Invalid feature output during timing")
        return elapsed

    for row in rows[:2]:
        for name in sources:
            time_window(name, row)
    samples = []
    for i, row in enumerate(rows):
        order = tuple(sources) if i % 2 == 0 else tuple(reversed(sources))
        seconds = {name: time_window(name, row) for name in order}
        samples.append({"start_ms": row["start_ms"], "order": order, "seconds": seconds})
        print(f"{i + 1}/{len(rows)} 224p {seconds['224p']:.3f}s | 720p {seconds['720p']:.3f}s", flush=True)
    totals = {name: sum(row["seconds"][name] for row in samples) for name in sources}
    medians = {name: statistics.median(row["seconds"][name] for row in samples) for name in sources}
    result = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "cpu_threads": 2,
              "warmup_windows_per_source": 2, "total_seconds": totals, "median_seconds_per_window": medians,
              "total_720p_over_224p": totals["720p"] / totals["224p"], "samples": samples,
              "score_plan_sha256": runner.digest(OUTPUT / "score-plan.json"),
              "script_sha256": runner.digest(Path(__file__))}
    runner.frozen_json(output, result)
    print(f"Stage complete: {output}", flush=True)


if __name__ == "__main__":
    main()
