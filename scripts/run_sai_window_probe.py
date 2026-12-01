"""H08 full-window resource probe, streamed suffix gradients, no quality claims."""
import argparse
import gc
import math
from pathlib import Path
import time

import torch

import run_sai_backbone_probe as isolated
from video_event_highlights.data.clips import transform_frames
from video_event_highlights.features.full_frame import video_full_frame
from video_event_highlights.training.streamed_window import streamed_window
from video_event_highlights.video.decoder import DecodeError
from video_event_highlights.video.sequential import SequentialWindows

ROOT, runner = isolated.ROOT, isolated.runner
WORK = ROOT / "runs/sai-window-probe"
BUDGET = ROOT / "configs/window-probe-budget.json"


def prepare():
    runner.torch = torch
    prepared, parent = isolated.prepare()
    if parent != runner.read_json(isolated.WORK / "plan.json"):
        raise ValueError("Isolated H08 protocol changed")
    verified = runner.read_json(isolated.WORK / "verification.json")
    if not verified["all_four_resource_cases_verified"] or verified["identity"] != isolated.execution_identity(parent):
        raise ValueError("Verify isolated H08 cases first")
    for name, item in verified["cases"].items():
        if runner.digest(isolated.WORK / f"{name}.json") != item["report_sha256"]:
            raise ValueError("Verified resource case changed")
    budget = runner.read_json(BUDGET)
    full = runner.read_json(isolated.previous.WORK / "plan.json")
    labels = prepared[2][0].flatten().tolist()
    identity = isolated.previous.audio.baseline.extractors.identity
    chosen = []
    for label in (1., 0.):
        pool = [i for i, value in enumerate(labels) if value == label]
        pool.sort(key=lambda i: identity([budget["selection_seed"], i, full["train_rows"][i]]))
        chosen.extend(pool[:8])
    rows = [{"row": full["train_rows"][i], "target": int(labels[i]), "source_index": i} for i in chosen]
    heads = {"resnet18": {"name": "resnet-pooling", "path": "runs/sai-goal-context-loss/resnet-pooling/binary-control/best.pt"},
             "slowfast_r50": {"name": "slowfast", "path": "runs/sai-goal-frame-full/slowfast/full_frame/best.pt"}}
    for value in heads.values():
        value["sha256"] = runner.digest(ROOT / value["path"])
        reference = runner.read_json((ROOT / value["path"]).parent / "comparison.json")
        if value["sha256"] != reference["weights_sha256"]:
            raise ValueError("Verified production head changed")
        value["identity"] = reference["identity"]
    paths = [Path(__file__), BUDGET, ROOT / "src/video_event_highlights/training/streamed_window.py",
        ROOT / "tests/test_window_probe.py", isolated.WORK / "plan.json", isolated.WORK / "verification.json",
        ROOT / "scripts/run_sai_backbone_probe.py", ROOT / "src/video_event_highlights/training/state.py",
        ROOT / "configs/resnet18-input.toml", ROOT / "configs/video-extractors.toml",
        ROOT / "src/video_event_highlights/features/full_frame.py"]
    return prepared, {"hypothesis": "H08", "phase": "full_window_resource_probe", "rows": rows, "heads": heads,
        "budget": budget, "environment": parent["environment"], "context_seconds": 32,
        "method": "No-grad full window, head backward, recompute each backbone chunk with embedding VJP; BN/dropout eval in backbone",
        "determinism": isolated.BACKWARD_POLICY, "effective_batch": "Microbatch1, true gradient accumulation over 1 or 16 distinct windows",
        "quality_training_complete": False, "test_used": False, "confirmation_panel_used": False,
        "provenance": {p.relative_to(ROOT).as_posix(): runner.digest(p) for p in paths}}


def decode_jobs(prepared, record, family):
    row = record["row"]
    config, _ = isolated.previous.cache.configs(family)
    source = isolated.previous.cache.check_source(prepared[0]["dataset"], row)
    left, center, right = isolated.previous.cache.windows_for(row, family, config)
    count, flank = (32, 8) if family == "resnet18" else (6, 1)
    schedule = ([(8, 24, center[0], 16)] if family == "resnet18" else
                [(i + 1, i + 2, interval, config[family]["frames"]) for i, interval in enumerate(center)])
    schedule += [(0, flank, left, 8 if family == "resnet18" else config[family]["frames"]),
                 (count - flank, count, right, 8 if family == "resnet18" else config[family]["frames"])]
    jobs, mask, warnings = [], torch.ones(count, dtype=torch.bool), []
    for start, end, interval, frames in schedule:
        if interval is None:
            continue
        try:
            with SequentialWindows(source, [interval], row["duration_ms"], frames) as decoder:
                (clip,) = decoder
            if any(clip.padded):
                raise DecodeError("Unexpected padding in full-window probe")
        except DecodeError as error:
            if start not in (0, count - flank) or str(error) != "No frame within requested timestamp tolerance":
                raise
            warnings.append({"interval": interval, "error": str(error)})
            continue
        x = transform_frames(clip.frames, config) if family == "resnet18" else video_full_frame(clip.frames, config, family)
        jobs.append((start, end, x))
        mask[start:end] = False
    return jobs, mask, warnings


def case(prepared, plan, family, adapt, accumulation, guard):
    isolated.previous.pilot.seed_everything(plan["budget"]["seed"])
    extractor = isolated.previous.cache.make_extractor(family)
    backbone = extractor.backbone
    parameters = isolated.configure(backbone, family, adapt)
    source = plan["heads"][family]
    if runner.digest(ROOT / source["path"]) != source["sha256"]:
        raise ValueError("Production head checkpoint changed")
    head = isolated.previous.pilot.base.make_head(source["name"])
    checkpoint = runner.load_tensor(ROOT / source["path"])
    if checkpoint["identity"] != source["identity"]:
        raise ValueError("Production head identity changed")
    head.load_state_dict(checkpoint["model"], strict=True)
    head = head.cuda().train()
    optimizer = torch.optim.Adam([{"params": head.parameters(), "lr": plan["budget"]["head_lr"]},
        {"params": parameters, "lr": plan["budget"]["suffix_lr"]}])
    buffers = {name: value.cpu().clone() for name, value in backbone.named_buffers()}
    initial = parameters[0].detach().clone() if parameters else None
    def embed(x):
        if family == "resnet18":
            return backbone(x.cuda())
        return backbone([value[None].cuda() for value in x])
    torch.cuda.reset_peak_memory_stats()
    steps, warning_messages, decode_warnings = [], [], []
    for step in range(plan["budget"]["warmup_steps"] + plan["budget"]["measured_steps"]):
        guard.check(boundary=True)
        optimizer.zero_grad(set_to_none=True)
        started, decode_seconds, compute_seconds, losses = time.monotonic(), 0., 0., []
        for record in plan["rows"][:accumulation]:
            guard.check()
            before = time.monotonic()
            jobs, padded, warnings = decode_jobs(prepared, record, family)
            decode_seconds += time.monotonic() - before
            decode_warnings.extend(warnings)
            torch.cuda.synchronize()
            before = time.monotonic()
            loss, warnings = streamed_window(head, jobs, padded, record["target"], 512 if family == "resnet18" else 2304,
                embed, adapt, 1 / accumulation, lambda value: isolated.backward_loss(value, family, adapt))
            torch.cuda.synchronize()
            compute_seconds += time.monotonic() - before
            losses.append(loss)
            warning_messages.extend(warnings)
            del jobs
        before = time.monotonic()
        optimizer.step()
        torch.cuda.synchronize()
        compute_seconds += time.monotonic() - before
        if step >= plan["budget"]["warmup_steps"]:
            steps.append({"wall_seconds_including_decode": time.monotonic() - started, "decode_seconds": decode_seconds,
                          "compute_seconds": compute_seconds, "mean_mechanical_loss": sum(losses) / len(losses)})
    if any(not torch.equal(value.cpu(), buffers[name]) for name, value in backbone.named_buffers()):
        raise ValueError("Full-window probe changed BN buffers")
    return {"outcome": "complete", "family": family, "adapt_suffix": adapt, "effective_batch": accumulation,
        "steps": steps, "backward_warnings": list(dict.fromkeys(warning_messages)), "decode_warnings": decode_warnings,
        "bn_buffers_unchanged": True, "sampled_suffix_parameter_updated": bool(parameters and not torch.equal(initial, parameters[0].detach())),
        "trainable_backbone_parameters": sum(p.numel() for p in parameters),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
        "production_weights_saved": False, "quality_metrics_available": False}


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
    with runner.locked_session(WORK, args.resume), runner.locked_session(isolated.WORK, False), runner.locked_session(ROOT / "runs/sai-goal-test", False):
        runner.frozen_json(WORK / "plan.json", plan)
        if args.prepare:
            print("Full-window resource protocol frozen; CUDA work not started")
            return
        if not torch.cuda.is_available():
            parser.error("CUDA required")
        if torch.cuda.get_device_name() != plan["environment"]["gpu"] or str(torch.__version__) != plan["environment"]["torch"]:
            raise ValueError("Probe environment changed")
        identity = isolated.previous.audio.baseline.extractors.identity(plan)
        guard = runner.Budget(plan["budget"], args.session_minutes, work=WORK, budget_file=BUDGET)
        try:
            for family in isolated.FAMILIES:
                for adapt in (False, True):
                    for accumulation in plan["budget"]["accumulation_steps"]:
                        path = WORK / f"{family}-{'adapt' if adapt else 'frozen'}-batch{accumulation}.json"
                        if path.exists():
                            if runner.read_json(path)["identity"] != identity:
                                raise ValueError("Different full-window resource protocol")
                            continue
                        guard.check(boundary=True)
                        print(f"H08 full window: {family}, adapt={adapt}, effective batch={accumulation}", flush=True)
                        try:
                            result = case(prepared, plan, family, adapt, accumulation, guard)
                        except RuntimeError as error:
                            if "out of memory" not in str(error).lower():
                                raise
                            result = {"outcome": "oom", "family": family, "adapt_suffix": adapt, "effective_batch": accumulation, "error": str(error)}
                        finally:
                            gc.collect()
                            torch.cuda.empty_cache()
                        runner.atomic_json(path, {"identity": identity, **result})
            print(f"H08 full-window resource probe complete: {WORK}", flush=True)
        except runner.StopRun as error:
            print(str(error), flush=True)
        finally:
            guard.close()


if __name__ == "__main__":
    main()
