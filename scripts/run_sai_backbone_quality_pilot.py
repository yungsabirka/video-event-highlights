"""H08 paired frozen/suffix quality screening; manual CUDA execution only."""
import argparse
from contextlib import ExitStack
import gc
import hashlib
import importlib.metadata
import math
from pathlib import Path
import shutil
import time

import torch
from torch.nn import functional as F

import run_sai_window_probe as probe
from video_event_highlights.training.state import restore_rng, rng_state, seed_everything
from video_event_highlights.training.streamed_window import streamed_window

ROOT, runner = probe.ROOT, probe.runner
WORK = ROOT / "runs/sai-backbone-quality-pilot"
BUDGET = ROOT / "configs/backbone-quality-pilot-budget.json"
FAMILIES = probe.isolated.FAMILIES
ARMS = ("frozen", "adapt")
identity = probe.isolated.previous.audio.baseline.extractors.identity
metrics = probe.isolated.previous.pilot


def prepare():
    prepared, parent = probe.prepare()
    if parent != runner.read_json(probe.WORK / "plan.json"):
        raise ValueError("Full-window resource protocol changed")
    verification = runner.read_json(probe.WORK / "verification.json")
    if not verification["all_eight_cases_verified"] or verification["identity"] != identity(parent):
        raise ValueError("Verify all full-window resource cases first")
    if verification["protocol_sha256"] != runner.digest(probe.WORK / "plan.json"):
        raise ValueError("Resource verification protocol changed")
    for name, report in verification["cases"].items():
        if report["report_sha256"] != runner.digest(probe.WORK / f"{name}.json"):
            raise ValueError("Verified resource report changed")
    sample_path = ROOT / "runs/sai-goal-frame-pilot/plan.json"
    samples = runner.read_json(sample_path)["samples"]
    validate_samples(samples)
    budget = runner.read_json(BUDGET)
    if budget["max_epochs"] != 3 or budget["accumulation_steps"] != 16:
        raise ValueError("Keep the bounded three-epoch/effective-batch16 pilot")
    paths = [Path(__file__), BUDGET, ROOT / "tests/test_backbone_quality_pilot.py",
        sample_path, probe.WORK / "plan.json", probe.WORK / "verification.json",
        ROOT / "scripts/run_sai_goal_frame_pilot.py", ROOT / "scripts/run_sai19.py",
        ROOT / "src/video_event_highlights/evaluation/windows.py",
        ROOT / "src/video_event_highlights/data/clips.py",
        ROOT / "src/video_event_highlights/video/sequential.py",
        ROOT / "configs/resnet18-weights.json", ROOT / "configs/video-weights.json"]
    return prepared, {"hypothesis": "H08", "phase": "paired_suffix_quality_screening",
        "families": list(FAMILIES), "arms": list(ARMS), "budget": budget,
        "samples": samples, "heads": parent["heads"], "environment": parent["environment"],
        "context_seconds": 32, "spatial": {"resnet18": "crop", "slowfast_r50": "full_frame"},
        "initialization": "Same verified trained head and original ImageNet/Kinetics backbone within each family; fresh Adam",
        "training": "Unweighted BCE, FP32, head train; backbone eval with fixed BN/dropout; layer4 or blocks[4] only",
        "gradient_method": parent["method"],
        "determinism": {"default": "strict", "slowfast_adapt_backward": "scoped warn_only; only avg_pool3d_backward_cuda allowed; warnings recorded; prior policy restored", "bitwise_cuda_reproducibility_claimed": False},
        "selection": "Calibration-window BCE, epoch0 eligible, at most three epochs; no assessment-based checkpoint selection",
        "evaluation": "Selected-window AP/BCE/F1 and per-match results; threshold from calibration only; not full-match event metrics",
        "screening_primary": "Paired assessment selected-window AP; also report BCE/F1/per-match changes; mixed evidence is not automatic adoption",
        "limitations": "Previously reused development subset, positives enriched; warm-started heads; single seed; pilot not independent confirmation or production evidence",
        "audio_retrained_or_fused": False, "test_used": False, "confirmation_panel_used": False,
        "provenance": {**parent["provenance"], **{p.relative_to(ROOT).as_posix(): runner.digest(p) for p in paths}}}


def validate_samples(samples):
    sets = []
    for split, total, positive in (("train", 384, 128), ("calibration", 84, 20), ("assessment", 144, 16)):
        rows = samples[split]
        if len(rows) != total or sum(row["target"] for row in rows) != positive:
            raise ValueError(f"Changed pilot support: {split}")
        keys = {(r["window"]["video_path"], r["window"]["start_ms"], r["window"]["end_ms"]) for r in rows}
        if len(keys) != total or any(r["target"] not in (0, 1) for r in rows):
            raise ValueError("Duplicate or invalid pilot rows")
        if any(r["window"]["split"] != ("train" if split == "train" else "valid") for r in rows):
            raise ValueError("Unexpected data split")
        sets.append({r["window"]["match_id"] for r in rows})
    if any(a & b for i, a in enumerate(sets) for b in sets[i + 1:]):
        raise ValueError("Pilot match leakage")


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_copy(v) for v in value)
    return value


def buffer_digest(backbone):
    result = hashlib.sha256()
    for name, value in backbone.named_buffers():
        result.update(name.encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def write_weights(path, value, budget):
    data = runner.tensor_bytes(value)
    used = sum(p.stat().st_size for p in WORK.rglob("*") if p.is_file())
    temporary = path.with_suffix(path.suffix + ".tmp")
    used -= temporary.stat().st_size if temporary.exists() else 0
    # The previous checkpoint still exists while its replacement is written.
    if used + len(data) > budget["artifact_cap_bytes"]:
        raise runner.StopRun("Quality-pilot artifact cap reached; last committed checkpoint retained")
    if shutil.disk_usage(WORK).free < len(data) + 128 * 2**20:
        raise runner.StopRun("Insufficient disk space; last committed checkpoint retained")
    runner.atomic_bytes(path, data)


def models(plan, family, adapt):
    seed_everything(plan["budget"]["seed"])
    backbone = probe.isolated.previous.cache.make_extractor(family).backbone
    parameters = probe.isolated.configure(backbone, family, adapt)
    suffix = backbone.layer4 if family == "resnet18" else backbone.blocks[4]
    source = plan["heads"][family]
    if runner.digest(ROOT / source["path"]) != source["sha256"]:
        raise ValueError("Initial production head changed")
    checkpoint = runner.load_tensor(ROOT / source["path"])
    if checkpoint["identity"] != source["identity"]:
        raise ValueError("Initial production head identity changed")
    head = metrics.base.make_head(source["name"])
    head.load_state_dict(checkpoint["model"], strict=True)
    head = head.cuda()
    optimizer = torch.optim.Adam([{"params": head.parameters(), "lr": plan["budget"]["head_lr"]},
        {"params": parameters, "lr": plan["budget"]["suffix_lr"]}])
    def embed(data):
        return backbone(data.cuda()) if family == "resnet18" else backbone([x[None].cuda() for x in data])
    return head, backbone, suffix, optimizer, embed


def predict_window(head, jobs, mask, feature_dim, embed):
    head.eval()
    device = next(head.parameters()).device
    with torch.no_grad():
        features = torch.zeros(len(mask), feature_dim, device=device)
        for start, end, data in jobs:
            value = embed(data)
            if value.shape != (end - start, feature_dim) or not torch.isfinite(value).all():
                raise ValueError("Invalid quality-pilot embedding")
            features[start:end] = value
        logits = head(features[None], mask[None].to(device))
    if logits.shape != (1, 1) or not torch.isfinite(logits).all():
        raise ValueError("Invalid quality-pilot logit")
    return float(logits.item())


def fit_case(prepared, plan, family, adapt, guard, folder, stage_id):
    head, backbone, suffix, optimizer, embed = models(plan, family, adapt)
    budget, rows = plan["budget"], plan["samples"]
    feature_dim = 512 if family == "resnet18" else 2304
    initial_head = metrics.base.state_digest(head)
    initial_suffix = metrics.base.state_digest(suffix)
    initial_buffers = buffer_digest(backbone)
    path = folder / "last.pt"

    def capture():
        if buffer_digest(backbone) != initial_buffers:
            raise ValueError("Quality training changed fixed backbone buffers")
        return {"head": cpu_copy(head.state_dict()), "suffix": cpu_copy(suffix.state_dict()) if adapt else {}}

    def load_weights(weights):
        head.load_state_dict(weights["head"], strict=True)
        if adapt:
            suffix.load_state_dict(weights["suffix"], strict=True)
        elif weights["suffix"]:
            raise ValueError("Frozen case contains adapted suffix weights")

    def save():
        state.update(weights=capture(), optimizer=cpu_copy(optimizer.state_dict()), rng=rng_state())
        write_weights(path, state, budget)

    def best(epoch, loss):
        target = folder / f"best-epoch-{epoch}.pt"
        snapshot = {"identity": stage_id, "epoch": epoch, "calibration_bce": loss,
                    "weights": capture()}
        write_weights(target, snapshot, budget)
        state.update(best_epoch=epoch, best_loss=loss, best_path=target.name, best_sha256=runner.digest(target))

    if path.exists():
        state = runner.load_tensor(path)
        if (state["identity"] != stage_id or state["initial_head_sha256"] != initial_head
                or state["initial_suffix_sha256"] != initial_suffix or state["initial_buffers_sha256"] != initial_buffers):
            raise ValueError("Quality checkpoint identity/initialization changed")
        load_weights(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"])
        if state["best_path"] and runner.digest(folder / state["best_path"]) != state["best_sha256"]:
            raise ValueError("Best checkpoint changed")
    else:
        state = {"identity": stage_id, "phase": "initial_calibration", "epoch": 0, "cursor": 0,
            "eval_logits": [], "history": [], "train_loss_sum": 0., "best_path": None,
            "initial_head_sha256": initial_head, "initial_suffix_sha256": initial_suffix,
            "initial_buffers_sha256": initial_buffers, "backward_warnings": [], "decode_warnings": []}
        save()

    def decode(record):
        jobs, mask, warnings = probe.decode_jobs(prepared, {"row": record["window"]}, family)
        state["decode_warnings"] = list({identity(x): x for x in [*state["decode_warnings"], *warnings]}.values())
        return jobs, mask

    while state["phase"] != "complete":
        guard.check(boundary=True)
        phase = state["phase"]
        if phase == "train":
            head.train()
            order = torch.randperm(len(rows["train"]), generator=torch.Generator().manual_seed(budget["seed"] + state["epoch"]))
            cursor = state["cursor"]
            indices = order[cursor:cursor + budget["accumulation_steps"]].tolist()
            if indices:
                optimizer.zero_grad(set_to_none=True)
                losses = []
                for index in indices:
                    guard.check()
                    record = rows["train"][index]
                    jobs, mask = decode(record)
                    loss, warnings = streamed_window(head, jobs, mask, record["target"], feature_dim,
                        embed, adapt, 1 / len(indices), lambda x: probe.isolated.backward_loss(x, family, adapt))
                    state["backward_warnings"] = sorted(set(state["backward_warnings"]) | set(warnings))
                    losses.append(loss)
                    del jobs
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for group in optimizer.param_groups for p in group["params"]):
                    raise ValueError("Nonfinite quality-pilot parameter gradient")
                optimizer.step()
                state["cursor"] += len(indices)
                state["train_loss_sum"] += sum(losses)
                save()  # Atomic optimizer/RNG/data-cursor commit; partial groups never committed.
                print(f"H08 {family} {'adapt' if adapt else 'frozen'} epoch {state['epoch']}/{budget['max_epochs']}: train {state['cursor']}/{len(rows['train'])}", flush=True)
                continue
            state.update(phase="calibration", cursor=0, eval_logits=[])
            save()
            continue

        split = "assessment" if phase == "assessment" else "calibration"
        group = rows[split][state["cursor"]:state["cursor"] + budget["evaluation_checkpoint_windows"]]
        if group:
            for record in group:
                guard.check()
                jobs, mask = decode(record)
                state["eval_logits"].append(predict_window(head, jobs, mask, feature_dim, embed))
                del jobs
            state["cursor"] += len(group)
            save()
            print(f"H08 {family} {'adapt' if adapt else 'frozen'} {phase}: {state['cursor']}/{len(rows[split])}", flush=True)
            continue
        logits = torch.tensor(state["eval_logits"])[:, None]
        target = torch.tensor([[float(row["target"])] for row in rows[split]])
        loss = float(F.binary_cross_entropy_with_logits(logits, target))
        if not math.isfinite(loss):
            raise ValueError("Nonfinite quality-pilot evaluation loss")
        if phase == "initial_calibration":
            state["initial_calibration_bce"] = loss
            best(0, loss)
            state.update(phase="train", epoch=1, cursor=0, eval_logits=[])
        elif phase == "calibration":
            state["history"].append({"epoch": state["epoch"], "train_bce": state["train_loss_sum"] / len(rows["train"]), "calibration_bce": loss})
            if loss < state["best_loss"]:
                best(state["epoch"], loss)
            print(f"H08 {family} {'adapt' if adapt else 'frozen'} epoch {state['epoch']}: calibration BCE {loss:.6f}; best epoch {state['best_epoch']}", flush=True)
            if state["epoch"] < budget["max_epochs"]:
                state.update(phase="train", epoch=state["epoch"] + 1, cursor=0, eval_logits=[], train_loss_sum=0.)
            else:
                chosen = runner.load_tensor(folder / state["best_path"])
                if chosen["identity"] != stage_id:
                    raise ValueError("Best checkpoint identity changed")
                load_weights(chosen["weights"])
                state.update(phase="final_calibration", cursor=0, eval_logits=[])
        elif phase == "final_calibration":
            if not math.isclose(loss, state["best_loss"], rel_tol=1e-5, abs_tol=1e-7):
                raise ValueError("Selected checkpoint calibration did not reproduce")
            state["calibration_logits"] = state["eval_logits"]
            state.update(phase="assessment", cursor=0, eval_logits=[])
        elif phase == "assessment":
            state["assessment_logits"] = state["eval_logits"]
            state.update(phase="complete", cursor=0, eval_logits=[])
        else:
            raise ValueError("Unknown quality-pilot phase")
        save()
    labels = {split: torch.tensor([[float(row["target"])] for row in rows[split]]) for split in ("calibration", "assessment")}
    scores = {split: torch.tensor(state[f"{split}_logits"])[:, None].sigmoid() for split in labels}
    results = metrics.evaluate(labels["calibration"], scores["calibration"], labels["assessment"], scores["assessment"], rows["assessment"])
    return {"identity": stage_id, "family": family, "adapt_suffix": adapt, "outcome": "complete",
        "best_epoch": state["best_epoch"], "best_calibration_bce": state["best_loss"],
        "initial_calibration_bce": state["initial_calibration_bce"], "history": state["history"],
        "weights_path": (folder / state["best_path"]).relative_to(ROOT).as_posix(), "weights_sha256": state["best_sha256"],
        "checkpoint_sha256": runner.digest(path), "initial_head_sha256": initial_head,
        "initial_suffix_sha256": initial_suffix, "bn_buffers_unchanged": buffer_digest(backbone) == initial_buffers,
        "selected_suffix_changed": metrics.base.state_digest(suffix) != initial_suffix,
        "backward_warnings": state["backward_warnings"], "decode_warnings": state["decode_warnings"],
        "results": results, "test_used": False, "confirmation_panel_used": False}


def stage(prepared, plan, family, adapt, guard, run_id):
    arm = "adapt" if adapt else "frozen"
    folder = WORK / family / arm
    folder.mkdir(parents=True, exist_ok=True)
    stage_id = identity([run_id, family, arm])
    report = folder / "comparison.json"
    if report.exists():
        result = runner.read_json(report)
        if (result["identity"] != stage_id or runner.digest(ROOT / result["weights_path"]) != result["weights_sha256"]
                or runner.digest(folder / "last.pt") != result["checkpoint_sha256"]):
            raise ValueError("Completed quality-pilot stage changed")
        print(f"Already complete: {family}/{arm}", flush=True)
        return
    timing_path = folder / "runtime.json"
    timing = runner.read_json(timing_path) if timing_path.exists() else {
        "identity": stage_id, "active_seconds": 0., "attempts": 0, "peak_cuda_allocated_bytes": 0, "peak_cuda_reserved_bytes": 0}
    if timing["identity"] != stage_id:
        raise ValueError("Runtime identity changed")
    guard.check(boundary=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    try:
        result = fit_case(prepared, plan, family, adapt, guard, folder, stage_id)
    finally:
        timing["active_seconds"] += time.monotonic() - started
        timing["attempts"] += 1
        timing["peak_cuda_allocated_bytes"] = max(timing["peak_cuda_allocated_bytes"], torch.cuda.max_memory_allocated())
        timing["peak_cuda_reserved_bytes"] = max(timing["peak_cuda_reserved_bytes"], torch.cuda.max_memory_reserved())
        runner.atomic_json(timing_path, timing)
        gc.collect()
        torch.cuda.empty_cache()
    runner.atomic_json(report, {**result, "runtime": timing})
    print(f"Stage complete: {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--resume", action="store_true")
    parser.add_argument("--session-minutes", type=float)
    args = parser.parse_args()
    if not args.prepare and (args.session_minutes is None or not math.isfinite(args.session_minutes) or args.session_minutes <= 0):
        parser.error("Specify positive --session-minutes")
    torch.set_num_threads(1 if args.prepare else 2)
    prepared, plan = prepare()
    WORK.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for work, resume in ((ROOT / "runs/sai-goal-test", False), (probe.isolated.previous.WORK, False),
                             (probe.isolated.WORK, False), (probe.WORK, False), (WORK, args.resume)):
            locks.enter_context(runner.locked_session(work, resume))
        runner.frozen_json(WORK / "plan.json", plan)
        if args.prepare:
            print("H08 quality-pilot protocol frozen; no CUDA work started")
            return
        if not torch.cuda.is_available():
            parser.error("CUDA required")
        environment = plan["environment"]
        if torch.cuda.get_device_name() != environment["gpu"] or str(torch.__version__) != environment["torch"]:
            raise ValueError("Quality-pilot environment changed")
        if any(importlib.metadata.version(name) != version for name, version in environment["packages"].items()):
            raise ValueError("Quality-pilot package versions changed")
        run_id = identity(plan)
        guard = runner.Budget(plan["budget"], args.session_minutes, work=WORK, budget_file=BUDGET)
        try:
            runner.atomic_json(WORK / "session-status.json", {"status": "running", "identity": run_id})
            for family in FAMILIES:
                for adapt in (False, True):
                    stage(prepared, plan, family, adapt, guard, run_id)
            runner.atomic_json(WORK / "session-status.json", {"status": "complete", "identity": run_id})
            print(f"H08 paired quality pilot complete: {WORK}", flush=True)
        except runner.StopRun as error:
            runner.atomic_json(WORK / "session-status.json", {"status": "paused", "identity": run_id, "reason": str(error)})
            print(str(error), flush=True)
        except BaseException as error:
            runner.atomic_json(WORK / "session-status.json", {"status": "failed", "identity": run_id, "reason": str(error)})
            raise
        finally:
            guard.close()


if __name__ == "__main__":
    main()
