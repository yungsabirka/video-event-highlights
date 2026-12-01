"""Score the same 20 held-out Goal windows in 224p and 720p without training."""

from pathlib import Path

import torch

import run_sai_goal_full_frame as parent
from run_sai_goal_centered import prepare
from video_event_highlights.evaluation.windows import window_metrics
from video_event_highlights.features.video_models import FrozenVideoExtractor

runner = parent.runner
ROOT = parent.ROOT
FAMILY = parent.FAMILY
OUTPUT = ROOT / "runs/sai-goal-centered/dataset-audit/720p"


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    runner.torch = torch
    alignment = runner.read_json(OUTPUT / "alignment.json")
    if any(a["best_visual_lag_ms"] != 0 or not a["pts_equal"] for a in alignment["anchors"]):
        raise ValueError("The resolution pair is not aligned")
    high = ROOT / alignment["high"]
    inputs, _, parts, _, _ = prepare()
    low = (ROOT / alignment["low"]).relative_to(inputs["dataset"]).as_posix()
    plan = runner.read_json(parent.WORK / "plan.json")
    pilot = runner.read_json(parent.WORK / "comparison.json")
    if pilot["identity"] != parent.identity(plan):
        raise ValueError("The 224p pilot plan changed")
    arm = parent.WORK / "crop"
    path_224 = arm / "validation-scores.pt"
    if runner.digest(path_224) != pilot["arms"]["crop"]["scores_sha256"]:
        raise ValueError("The 224p pilot scores changed")
    checkpoint = runner.load_tensor(arm / "last.pt")
    if checkpoint["identity"] != parent.identity([pilot["identity"], "crop"]) or checkpoint["epoch"] != parent.EPOCHS:
        raise ValueError("The crop checkpoint differs from the frozen pilot")
    records = [(i, r) for i, r in enumerate(plan["samples"][1]) if r["window"]["video_path"] == low]
    if len(records) != 20 or sum(r["target"] for _, r in records) != 2:
        raise ValueError("Expected 20 matched windows including two goals")
    dataset, split, blocks, cache_id = parts[2]
    model = parent.extractors.GoalPool(runner.FAMILIES[FAMILY][1], num_outputs=1).eval()
    model.load_state_dict(checkpoint["model"])
    weights = runner.read_json(ROOT / "configs/video-weights.json")[FAMILY]
    extractor = FrozenVideoExtractor(FAMILY, ROOT / weights["path"], weights["sha256"])
    configs = [parent.toml(name) for name in ("resnet18-input.toml", "video-extractors.toml", "video-preprocessing.toml")]
    high_stat = high.stat()
    frozen = {"source_720p": alignment["high"], "size": high_stat.st_size, "mtime_ns": high_stat.st_mtime_ns,
              "alignment_sha256": runner.digest(OUTPUT / "alignment.json"), "head_sha256": runner.digest(arm / "last.pt"),
              "extractor_sha256": weights["sha256"], "pilot_identity": pilot["identity"],
              "script_sha256": runner.digest(Path(__file__)), "configs": configs}
    run_id = parent.identity(frozen)
    runner.frozen_json(OUTPUT / "score-plan.json", frozen)
    original = runner.load_tensor(path_224)
    y, low_scores, high_scores = [], [], []
    details = []
    for j, (i, record) in enumerate(records):
        block_id, row_id = record["block"], record["row"]
        row = record["window"]
        if row != blocks[block_id][row_id] or row["duration_ms"] != alignment["duration_ms"]:
            raise ValueError("Window no longer matches the aligned source")
        crop = runner.load_tensor(dataset / "cache" / FAMILY / split / f"{block_id:05d}.pt")
        if crop["identity"] != cache_id or crop["index"] != block_id:
            raise ValueError("The 224p reference cache changed")
        path = OUTPUT / "score-cache" / f"{j:02d}.pt"
        if not path.exists():
            high_row = {**row, "video_path": high.name, "source_mtime_ns": high_stat.st_mtime_ns}
            features, padded = runner.extract_chunk(FAMILY, extractor, high.parent, [high_row], lambda: None, *configs)
            runner.atomic_bytes(path, runner.tensor_bytes({"identity": run_id, "features": features, "padded": padded}))
        high_part = runner.load_tensor(path)
        if high_part["identity"] != run_id or high_part["features"].shape != (1, 4, 2304):
            raise ValueError("Invalid 720p cached features")
        with torch.inference_mode():
            score_224 = model(crop["features"][row_id:row_id + 1], crop["padded"][row_id:row_id + 1]).sigmoid()
            score_720 = model(high_part["features"], high_part["padded"]).sigmoid()
        torch.testing.assert_close(score_224[0], original[i], atol=1e-6, rtol=1e-4)
        y.append([record["target"]])
        low_scores.append(score_224)
        high_scores.append(score_720)
        details.append({"start_ms": row["start_ms"], "end_ms": row["end_ms"], "target": record["target"],
                        "224p": float(score_224.item()), "720p": float(score_720.item())})
        if (j + 1) % 4 == 0:
            print(f"Compared {j + 1}/{len(records)} windows", flush=True)
    targets = torch.tensor(y, dtype=torch.float32)
    result = {name: window_metrics(targets, torch.cat(scores), ["Goal"])["per_class"]["Goal"]
              for name, scores in (("224p", low_scores), ("720p", high_scores))}
    runner.frozen_json(OUTPUT / "score-comparison.json", {"identity": run_id, "threshold": 0.5,
                       "metrics": result, "windows": details})
    print(result, flush=True)


if __name__ == "__main__":
    main()
