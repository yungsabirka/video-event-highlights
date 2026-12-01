"""Add sparse outer context to the frozen SlowFast before/after Goal head."""

import argparse
import importlib.metadata
import math
from pathlib import Path

import torch
from torch import nn

import run_sai_goal_before_after as before_after
from run_sai_goal_hypotheses import BUDGET, predict, seed_everything, toml, train_model
from video_event_highlights.features.preprocessing_reuse import SpatialFrameReuse
from video_event_highlights.features.video_models import FrozenVideoExtractor, subclip_bounds
from video_event_highlights.video.decoder import DecodeError
from video_event_highlights.video.sequential import SequentialWindows

runner, ROOT = before_after.runner, before_after.ROOT
FAMILY = before_after.FAMILY
WORK = ROOT / "runs/sai-goal-long-context"
EXTEND_MS = 4000


class GoalWithContext(before_after.GoalBeforeAfter):
    def __init__(self, dim):
        super().__init__(dim)
        self.outer = nn.Linear(2 * dim, 1, bias=False)
        nn.init.zeros_(self.outer.weight)

    def forward(self, features, padded):
        local = super().forward(features[:, 1:5], padded[:, 1:5])
        left = features[:, 0] * (~padded[:, :1]).to(features.dtype)
        right = features[:, 5] * (~padded[:, 5:6]).to(features.dtype)
        return local + self.outer(torch.cat((left, right), dim=1))


def context_plan(blocks, recipe):
    rows = [row for block in blocks for row in block]
    native_ms = subclip_bounds(0, 8000, recipe, count=1)[0][1]
    cached = {}
    for i, row in enumerate(rows):
        for j, (start, end) in enumerate(subclip_bounds(row["start_ms"], row["end_ms"], recipe)):
            cached.setdefault((row["video_path"], start, end), (i, j))
    jobs = []
    for row in rows:
        lo, hi = row["start_ms"] - EXTEND_MS, row["end_ms"] + EXTEND_MS
        intervals = ((lo, lo + native_ms), (hi - native_ms, hi))
        jobs.append([None if a < 0 or b > row["duration_ms"] else
                     (a, b, cached.get((row["video_path"], a, b))) for a, b in intervals])
    return rows, jobs


def add_context(inputs, part, labels, jobs, split, guard, run_id, config):
    runner.torch = torch
    x, mask, _ = before_after.extractors.read_features(part, FAMILY, guard)
    rows, plan = jobs
    result = x.new_zeros((len(x), 6, x.shape[-1]))
    padded = torch.ones((len(x), 6), dtype=torch.bool)
    result[:, 1:5].copy_(x)
    padded[:, 1:5].copy_(mask)
    weights = runner.read_json(ROOT / "configs/video-weights.json")[FAMILY]
    recipe = config[FAMILY]
    model = None
    pending = 0
    for i, (row, slots) in enumerate(zip(rows, plan, strict=True)):
        guard.check(boundary=True)
        missing = []
        for index, job in zip((0, 5), slots, strict=True):
            if job is None:
                continue
            a, b, ref = job
            padded[i, index] = False
            if ref is None:
                missing.append((index, a, b))
            else:
                ri, sub = ref
                if mask[ri, sub]:
                    raise ValueError("Outer cached subclip is padded")
                result[i, index].copy_(x[ri, sub])
        if not missing:
            continue
        cache = WORK / "cache" / split / f"{i:05d}.pt"
        if not cache.exists():
            if model is None:
                model = FrozenVideoExtractor(FAMILY, ROOT / weights["path"], weights["sha256"]).cuda()
            path = inputs["dataset"] / row["video_path"]
            if path.stat().st_mtime_ns != row["source_mtime_ns"]:
                raise ValueError(f"Source video changed: {path}")
            # Separate seeks keep distant flanks from decoding the central interval again.
            fresh, usable = [], []
            for _, a, b in missing:
                guard.check()
                reuse = SpatialFrameReuse(config, FAMILY)
                try:
                    with SequentialWindows(path, [(a, b)], row["duration_ms"], recipe["frames"]) as decoder:
                        (clip,) = decoder
                except DecodeError as error:
                    if str(error) != "No frame within requested timestamp tolerance":
                        raise
                    print(f"{split}: masking unavailable outer subclip {row['video_path']} at {a} ms", flush=True)
                    fresh.append(x.new_zeros(x.shape[-1]))
                    usable.append(False)
                else:
                    fresh.append(model(reuse(clip))[0])
                    usable.append(True)
            guard.cache_write(cache, {"identity": run_id, "index": i, "features": torch.stack(fresh), "usable": usable})
            pending += 1
            if pending % 32 == 0:
                print(f"{split}: context saved through window {i + 1}/{len(rows)}", flush=True)
        payload = runner.load_tensor(cache)
        fresh = payload["features"]
        if (payload["identity"] != run_id or payload["index"] != i
                or fresh.shape != (len(missing), x.shape[-1]) or fresh.dtype != x.dtype
                or not torch.isfinite(fresh).all()):
            raise ValueError(f"Invalid outer-context cache: {cache}")
        for (index, _, _), value, usable in zip(missing, fresh, payload["usable"], strict=True):
            result[i, index].copy_(value)
            padded[i, index] = not usable
    return result, padded, labels


def run(prepared, plans, config, minutes):
    inputs, _, parts, labels, counts = prepared
    torch.set_num_threads(2)
    runner.torch = torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for manual feature extraction and training")
    env = inputs["parent"]["environment"]
    if env != {"torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
               "packages": {name: importlib.metadata.version(name) for name in env["packages"]}}:
        raise ValueError("CUDA environment differs from the SlowFast control")
    base_path = before_after.WORK / "assessment-scores.pt"
    base = runner.read_json(before_after.WORK / "comparison.json")
    if (runner.digest(base_path) != base["scores_sha256"]
            or base["identity"] != before_after.extractors.identity(runner.read_json(before_after.WORK / "plan.json"))):
        raise ValueError("The before/after control changed")
    signature = {"parent": inputs["manifest_sha256"], "base_scores_sha256": base["scores_sha256"], "env": env,
                 "counts": counts, "context_ms": EXTEND_MS, "budget_sha256": runner.digest(BUDGET),
                 "code": {p.name: runner.digest(p) for p in (Path(__file__), Path(before_after.__file__),
                          ROOT / "scripts/run_sai_goal_hypotheses.py", ROOT / "scripts/evaluate_e2e_spot_validation.py")}}
    run_id = before_after.extractors.identity(signature)
    runner.frozen_json(WORK / "plan.json", signature)
    report = WORK / "comparison.json"
    if report.exists():
        print(f"Already completed: {report}")
        return
    budget = {**runner.read_json(ROOT / "configs/budget.json"), **runner.read_json(BUDGET)}
    guard = runner.Budget(budget, minutes, work=WORK, budget_file=BUDGET)
    try:
        guard.check(boundary=True)
        seed_everything(42)
        model = GoalWithContext(runner.FAMILIES[FAMILY][1]).cuda()
        size = budget["head_batch_size"]

        def load(index):
            split = ("train", "calibration", "assessment")[index]
            return add_context(inputs, parts[index], labels[index], plans[index], split, guard, run_id, config)

        best = WORK / "best.pt"
        if not best.exists():
            train, validation = load(0), load(1)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            epoch = train_model(model, optimizer, train, validation, size, budget["max_epochs"], budget["patience"],
                                guard, WORK, run_id)
            runner.atomic_bytes(best, runner.tensor_bytes({"identity": run_id, "epoch": epoch, "model": model.state_dict()}))
            del train, validation, optimizer
        checkpoint = runner.load_tensor(best)
        if checkpoint["identity"] != run_id:
            raise ValueError("Long-context checkpoint provenance changed")
        model.load_state_dict(checkpoint["model"])
        scores_path = WORK / "assessment-scores.pt"
        guard.check(boundary=True)
        if not scores_path.exists():
            _, _, scores = predict(model, load(2), size, guard)
            runner.atomic_bytes(scores_path, runner.tensor_bytes(scores))
        group = inputs["extra_grouped"]
        candidates = {name: before_after.make_candidates(group, ["Goal"], before_after.score_matrix(path, group, ["Goal"]),
                                                         4000, smooth_radius=1)["Goal"] for name, path in
                      (("local_8s", base_path), ("context_16s", scores_path))}
        result = before_after.comparison(inputs, candidates)
        reference = runner.read_json(before_after.WORK / "smoothing-audit.json")["results"]["mean_3"]
        if result["local_8s"]["totals"] != reference["totals"]:
            raise ValueError("The three-window baseline did not reproduce")
        runner.atomic_json(report, {"identity": run_id, "results": result, "best_epoch": checkpoint["epoch"],
                                    "weights_sha256": runner.digest(best), "scores_sha256": runner.digest(scores_path)})
        print(f"Stage complete: {report}", flush=True)
    except runner.StopRun as error:
        print(str(error), flush=True)
    finally:
        guard.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true")
    action.add_argument("--resume", action="store_true")
    parser.add_argument("--session-minutes", type=float)
    args = parser.parse_args()
    if not args.check and (args.session_minutes is None or not math.isfinite(args.session_minutes) or args.session_minutes <= 0):
        parser.error("Specify positive --session-minutes")
    prepared = before_after.prepare()
    config = toml("video-extractors.toml")
    plans = [context_plan(part[2], config[FAMILY]) for part in prepared[2]]
    for name, (_, jobs) in zip(("train", "calibration", "assessment"), plans, strict=True):
        sides = [side for pair in jobs for side in pair if side is not None]
        print(f"{name}: {sum(side[2] is not None for side in sides)} cached, "
              f"{sum(side[2] is None for side in sides)} to extract, {2*len(jobs)-len(sides)} outside half", flush=True)
    if args.check:
        seed_everything(42)
        base = before_after.GoalBeforeAfter(8)
        seed_everything(42)
        model = GoalWithContext(8)
        x = torch.randn(2, 6, 8)
        mask = torch.zeros((2, 6), dtype=torch.bool)
        mask[0, 0] = True
        torch.testing.assert_close(base(x[:, 1:5], mask[:, 1:5]), model(x, mask), atol=0, rtol=0)
        print("Identical initial logits and aligned context plan verified")
        return
    WORK.mkdir(parents=True, exist_ok=True)
    with runner.locked_session(WORK, args.resume):
        run(prepared, plans, config, args.session_minutes)


if __name__ == "__main__":
    main()
