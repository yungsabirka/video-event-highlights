"""Manually run the frozen ResNet-18 + Transformer train-size pilot on CUDA."""

import argparse
import importlib.metadata
import math
from pathlib import Path
import statistics
import tomllib

import run_sai19 as runner
from prepare_sai_quality_scale import BASELINE, ROOT, WORK, identity, source_metadata

BUDGET = ROOT / "configs/quality-scale-budget.json"
HEAD = "resnet18-transformer"
FAMILY = "resnet18"
LEGACY_LAUNCHER_SHA256 = "612a22a33bee662674c8375f145716a855e2a813ca4372dcd28ad0570f7e7a08"
REPAIR_VIDEO = "spain_laliga/2015-2016/2015-09-12 - 17-00 Espanyol 0 - 6 Real Madrid/1_224p.mkv"
REPAIR_BLOCK = 2962


def group_rows(rows):
    blocks = []
    for row in sorted(rows, key=lambda r: (r["video_path"], r["start_ms"], r["end_ms"])):
        if (not blocks or len(blocks[-1]) == 32 or row["video_path"] != blocks[-1][-1]["video_path"]
                or row["start_ms"] > blocks[-1][-1]["end_ms"]):
            blocks.append([])
        blocks[-1].append(row)
    return blocks


def freeze_run_plan(run_plan):
    path = WORK / "run-plan.json"
    launcher = Path(__file__).resolve().relative_to(ROOT).as_posix()
    if path.exists():
        prior = runner.read_json(path)
        if prior["code_sha256"].get(launcher) == LEGACY_LAUNCHER_SHA256:
            # Preserve the cache ID for all blocks committed by the previous launcher.
            run_plan = {**run_plan, "code_sha256": {**run_plan["code_sha256"], launcher: LEGACY_LAUNCHER_SHA256}}
    runner.frozen_json(path, run_plan)
    return identity(run_plan)


def repaired_train_blocks(scale, old, dataset, task, run_id):
    from video_event_highlights.data.protocol import labels_for_window, normalise_events

    blocks = group_rows(scale["additional_train"])
    block = blocks[REPAIR_BLOCK]
    if (len(block) != 1 or block[0]["video_path"] != REPAIR_VIDEO
            or (block[0]["start_ms"], block[0]["end_ms"]) != (2193616, 2201616)):
        raise ValueError("Recorded timestamp repair does not match the frozen train plan")
    original = block[0]
    replacement = {**original, "start_ms": 2196300, "end_ms": 2204300}
    if any(row["video_path"] == REPAIR_VIDEO and row["start_ms"] == replacement["start_ms"]
           for chunk in blocks + old["splits"]["train"] for row in chunk):
        raise ValueError("Repaired train window already exists")
    source = dataset / task["dataset"]["train_manifest"]
    item = next(item for item in runner.read_json(source)["data"] if item["inputs"][0]["path"] == REPAIR_VIDEO)
    events, _ = normalise_events(item["events"], original["duration_ms"])

    def covered(row):
        return {(event["label"], event["position_ms"]) for event in events
                if event["head"] == "action" and event["label"] in scale["classes"]
                and row["start_ms"] <= event["position_ms"] < row["end_ms"]}

    if (covered(original) != covered(replacement)
            or labels_for_window(events, scale["classes"], replacement["start_ms"], replacement["end_ms"])
            != original["target"]):
        raise ValueError("Timestamp repair would change the selected events or labels")
    path = WORK / "train-repair.json"
    cached = WORK / "cache" / FAMILY / "train-extra" / f"{REPAIR_BLOCK:05d}.pt"
    if not path.exists() and (cached.exists() or (WORK / "heads" / HEAD / "last.pt").exists()):
        raise ValueError("The repaired block or training checkpoint predates the repair record")
    record = {"run_identity": run_id, "launcher_sha256": runner.digest(Path(__file__)),
              "block_index": REPAIR_BLOCK, "source_pts_gap_ms": [2194643, 2196083],
              "original": original, "replacement": replacement}
    runner.frozen_json(path, record)
    blocks[REPAIR_BLOCK] = [replacement]
    return blocks, runner.digest(path)


def old_cache(split, chunks, old_id, guard, torch):
    xs, masks, targets = [], [], []
    for i, block in enumerate(chunks):
        guard.check(boundary=True)
        path = BASELINE / "cache" / FAMILY / split / f"{i:05d}.pt"
        part = runner.load_tensor(path)
        x, mask = part["features"], part["padded"]
        if (part["identity"] != old_id or part["index"] != i
                or tuple(x.shape) != (len(block), *runner.FAMILIES[FAMILY]) or x.dtype != torch.float32
                or mask.shape != x.shape[:2] or mask.dtype != torch.bool or not torch.isfinite(x).all()):
            raise ValueError(f"Invalid SAI-19 cache block: {path}")
        xs.append(x)
        masks.append(mask)
        targets.extend(row["target"] for row in block)
    return torch.cat(xs), torch.cat(masks), torch.tensor(targets, dtype=torch.float32)


def comparison(grouped, truth, scores, thresholds, classes, distance, deltas, radius):
    from evaluate_sai19_spotting import RADIUS, evaluate
    from video_event_highlights.inference.events import select_events

    if radius != RADIUS:
        raise ValueError("Historical match radius changed")
    result = {}
    for label, matrix in scores.items():
        predictions = {name: [] for name in classes}
        if (matrix.shape != (sum(map(len, grouped.values())), len(classes))
                or not runner.torch.isfinite(matrix).all() or (matrix < 0).any() or (matrix > 1).any()):
            raise ValueError(f"Invalid scores for {label}")
        offset = 0
        for video, rows in grouped.items():
            scored = [{**row, "scores": score} for row, score in
                      zip(rows, matrix[offset:offset + len(rows)].tolist())]
            offset += len(rows)
            for event in select_events(scored, classes, [0.] * len(classes), distance):
                predictions[event["class"]].append({**event, "video": video})
        metrics = evaluate(predictions, truth, thresholds, deltas)
        f1 = [row["f1"] for row in metrics.values() if row["support"]]
        curve = [statistics.mean(row["ap11_by_delta"][str(delta)] for row in metrics.values()
                                 if row["support"]) for delta in deltas]
        area = sum((b - a) * (x + y) / 2 for a, b, x, y in zip(deltas, deltas[1:], curve, curve[1:]))
        count = len({row["match_id"] for rows in grouped.values() for row in rows})
        result[label] = {"event_macro_f1_at_2500ms": statistics.mean(f1),
                         "local_tight_average_map": area / (deltas[-1] - deltas[0]),
                         "false_positives_per_match": sum(row["fp"] for row in metrics.values()) / count,
                         "classes": metrics}
    return result


def new_validation(scale, classes):
    from video_event_highlights.data.protocol import labels_for_window
    from video_event_highlights.inference.events import windows

    task, dataset, rows, events, _, _ = source_metadata()
    matches = set(scale["additional_valid_matches"])
    length = task["window"]["duration_ms"]
    stride = task["window"]["inference_stride_ms"]
    selected = []
    truth = {name: {} for name in classes}
    for video, row in rows.items():
        if row["split"] != "valid" or row["match_id"] not in matches:
            continue
        stat = (dataset / video).stat()
        if stat.st_size != row["bytes"]:
            raise ValueError(f"Video size changed: {video}")
        selected.extend({**row, "start_ms": start, "end_ms": end, "source_mtime_ns": stat.st_mtime_ns,
                         "target": labels_for_window(events[video], classes, start, end)}
                        for start, end in windows(0, row["duration_ms"], length, stride))
        for event in events[video]:
            if event["head"] == "action" and event["label"] in truth:
                truth[event["label"]].setdefault(video, []).append(event["position_ms"])
    if len(selected) != scale["summary"]["panels"]["additional_validation"]["full_windows"]:
        raise ValueError("Additional validation window count changed")
    return group_rows(selected), truth


def run(args):
    import torch
    from evaluate_sai19_spotting import load_split

    runner.torch = torch
    torch.set_num_threads(2)
    scale_path = WORK / "scale-plan.json"
    scale = runner.read_json(scale_path)
    old_path = BASELINE / "train-valid-plan.json"
    old = runner.read_json(old_path)
    old_id = identity(old)
    budget_path = ROOT / "configs/budget.json"
    budget = {**runner.read_json(budget_path), **runner.read_json(BUDGET)}
    task = tomllib.loads((ROOT / "configs/task.toml").read_text(encoding="utf-8"))
    dataset = ROOT / task["dataset"]["root"]
    historical = BASELINE / "heads" / HEAD
    current = WORK / "heads" / HEAD
    recipe_path = BASELINE / "spotting-v1/frozen-recipe.json"
    recipe = runner.read_json(recipe_path)
    frozen_scores = recipe["heads"][HEAD]["validation_scores_sha256"]
    best_hash = recipe["checkpoints"][HEAD]
    hashes = {name: runner.digest(ROOT / name) for name in scale["source_sha256"]}
    if (runner.digest(old_path) != scale["baseline_plan_sha256"] or hashes != scale["source_sha256"]
            or scale["classes"] != old["classes"] or scale["classes"] != recipe["classes"]
            or runner.digest(historical / "best.pt") != best_hash
            or runner.digest(historical / "valid-scores.pt") != frozen_scores
            or runner.read_json(historical / "validation.json")["identity"] != old_id):
        raise ValueError("Historical comparison inputs changed")
    for path, expected in old["provenance"].items():
        if path.startswith(("configs", "src")) and runner.digest(ROOT / path) != expected:
            raise ValueError(f"Historical input or implementation changed: {path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the manual pilot")
    env = {"torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
           "packages": {name: importlib.metadata.version(name) for name in old["provenance"]["packages"]}}
    if any(old["provenance"][key] != val for key, val in env.items()):
        raise ValueError("Runtime differs from the baseline CUDA environment")
    source_paths = [Path(__file__), Path(runner.__file__), Path(load_split.__code__.co_filename),
                    Path(source_metadata.__code__.co_filename),
                    *sorted((ROOT / "src/video_event_highlights").rglob("*.py"))]
    run_plan = {"scale_sha256": runner.digest(scale_path), "baseline_recipe_sha256": runner.digest(recipe_path),
                "historical_weights_sha256": best_hash, "historical_scores_sha256": frozen_scores,
                "budget_sha256": runner.digest(BUDGET), "environment": env,
                "code_sha256": {path.resolve().relative_to(ROOT).as_posix(): runner.digest(path)
                                for path in source_paths}}
    run_id = freeze_run_plan(run_plan)
    stage = "additional-validation" if args.additional_validation else "pilot"
    report_path = WORK / f"{stage}.json"
    if report_path.exists():
        print(f"Already completed: {report_path}", flush=True)
        return

    guard = runner.Budget(budget, args.session_minutes, work=WORK, budget_file=BUDGET)
    status = WORK / "session-status.json"
    classes = scale["classes"]
    try:
        guard.check(boundary=True)
        runner.atomic_json(status, {"stage": stage, "status": "running"})
        extra, repair_hash = repaired_train_blocks(scale, old, dataset, task, run_id)
        if args.additional_validation:
            if not (WORK / "pilot.json").is_file():
                raise ValueError("Complete the 8192-window pilot first")
            chunks, truth = new_validation(scale, classes)
            valid_id = identity([run_id, chunks])
            runner.frozen_json(WORK / "additional-validation-plan.json", {"identity": valid_id, "chunks": chunks})
            valid = runner.cache_split(FAMILY, dataset, "additional-valid", chunks, guard, valid_id, work=WORK)
            grouped = {}
            for block in chunks:
                grouped.setdefault(block[0]["video_path"], []).extend(block)
            scores = {}
            for label, folder, expected in (("4096", historical, old_id), ("8192", current, run_id)):
                guard.check(boundary=True)
                model, forward = runner.make_head(FAMILY, "transformer")
                checkpoint = runner.load_tensor(folder / "best.pt")
                if checkpoint["identity"] != expected:
                    raise ValueError(f"Checkpoint identity changed: {folder}")
                model.load_state_dict(checkpoint["model"])
                _, matrix = runner.evaluate(model, forward, valid, budget["head_batch_size"], guard)
                runner.atomic_bytes(WORK / f"additional-valid-{label}-scores.pt", runner.tensor_bytes(matrix))
                scores[label] = matrix
        else:
            if not (current / "validation.json").exists():
                added = runner.cache_split(FAMILY, dataset, "train-extra", extra, guard, run_id, work=WORK)
                train = old_cache("train", old["splits"]["train"], old_id, guard, torch)
                valid = old_cache("valid", old["splits"]["valid"], old_id, guard, torch)
                train = tuple(torch.cat((a, b)) for a, b in zip(train, added))
                runner.train_head(FAMILY, "transformer", train, valid, budget, guard, run_id, classes, work=WORK)
            if runner.read_json(current / "validation.json")["identity"] != run_id:
                raise ValueError("Pilot result identity changed")
            grouped, truth, _ = load_split("valid", old, task)
            scores = {"4096": runner.load_tensor(historical / "valid-scores.pt"),
                      "8192": runner.load_tensor(current / "valid-scores.pt")}
        guard.check(boundary=True)
        thresholds = recipe["heads"][HEAD]["thresholds"]
        result = comparison(grouped, truth, scores, thresholds, classes, recipe["nms_ms"],
                            recipe["delta_grids_seconds"][0], recipe["radius_ms"])
        for count, folder in (("4096", historical), ("8192", current)):
            training = runner.read_json(folder / "validation.json")
            steps = math.ceil(int(count) / budget["head_batch_size"])
            result[count]["training"] = {"best_epoch": training["epoch"], "steps_per_epoch": steps,
                                         "steps_at_best": steps * training["epoch"],
                                         "steps_total": steps * len(training["history"])}
        runner.atomic_json(report_path, {"identity": run_id, "train_repair_sha256": repair_hash,
                                         "thresholds": thresholds, "arms": result})
        runner.atomic_json(status, {"stage": stage, "status": "completed"})
        print(f"Stage complete: {report_path}", flush=True)
    except runner.StopRun as error:
        runner.atomic_json(status, {"stage": stage, "status": "stopped", "reason": str(error)})
        print(str(error), flush=True)
    except Exception as error:
        runner.atomic_json(status, {"stage": stage, "status": "failed", "reason": str(error)})
        raise
    finally:
        guard.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--pause", action="store_true")
    action.add_argument("--resume", action="store_true")
    parser.add_argument("--additional-validation", action="store_true")
    parser.add_argument("--session-minutes", required=False, type=float)
    args = parser.parse_args()
    if args.pause:
        if not WORK.is_dir():
            parser.error("Prepare the metadata plan first")
        (WORK / runner.PAUSE.name).touch()
        print("Pause requested. Wait for the running process to exit.")
        return
    if args.session_minutes is None or not math.isfinite(args.session_minutes) or args.session_minutes <= 0:
        parser.error("Specify positive --session-minutes")
    if not (WORK / "scale-plan.json").exists():
        parser.error("Run prepare_sai_quality_scale.py first")
    with runner.locked_session(WORK, args.resume):
        run(args)


if __name__ == "__main__":
    main()
