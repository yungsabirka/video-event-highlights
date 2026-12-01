"""H08 phase 1: manual isolated suffix-training capacity probe, not quality training."""
import argparse
from copy import deepcopy
import gc
import math
import time
import warnings
from pathlib import Path

import torch
from torch import nn

import run_sai_goal_frame_full as previous
from video_event_highlights.data.clips import transform_frames
from video_event_highlights.features.full_frame import video_full_frame
from video_event_highlights.video.sequential import SequentialWindows

ROOT, runner = previous.ROOT, previous.runner
WORK = ROOT / "runs/sai-backbone-probe"
BUDGET = ROOT / "configs/backbone-probe-budget.json"
FAMILIES = ("resnet18", "slowfast_r50")
BACKWARD_POLICY = {"default": "strict", "slowfast_adapt_only": "warn_only during backward, restore afterwards",
                   "allowed_warning": "avg_pool3d_backward_cuda", "quality_training_policy": "not determined by this resource probe"}


def backward_loss(loss, family, adapt):
    if family != "slowfast_r50" or not adapt:
        loss.backward()
        return []
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.use_deterministic_algorithms(True, warn_only=True)
            loss.backward()
        messages = list(dict.fromkeys(str(w.message) for w in caught))
        if any(BACKWARD_POLICY["allowed_warning"] not in message for message in messages):
            raise RuntimeError(f"Unexpected backward warning: {messages}")
        return messages
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def execution_identity(plan):
    path = WORK / "backward-fix.json"
    if not path.exists():
        return previous.audio.baseline.extractors.identity(plan)
    change = runner.read_json(path)
    archived = ROOT / change["original_plan"]
    if runner.digest(archived) != change["original_plan_sha256"]:
        raise ValueError("H08 backward-fix archive changed")
    original = runner.read_json(archived)
    expected = deepcopy(original)
    expected["backward_determinism"] = BACKWARD_POLICY
    for key in ("scripts/run_sai_backbone_probe.py", "tests/test_backbone_probe.py"):
        expected["provenance"][key] = runner.digest(ROOT / key)
    identity = previous.audio.baseline.extractors.identity(original)
    if plan != expected or change["artifact_identity"] != identity:
        raise ValueError("H08 backward fix cannot change data or training parameters")
    if any(runner.digest(WORK / name) != sha for name, sha in change["preserved_reports"].items()):
        raise ValueError("A preserved strict-mode probe report changed")
    return identity


def configure(backbone, family, adapt):
    backbone.eval().requires_grad_(False)
    suffix = backbone.layer4 if family == "resnet18" else backbone.blocks[4]
    suffix.requires_grad_(adapt)
    # BN running statistics remain fixed, even in the trainable suffix.
    return [p for p in backbone.parameters() if p.requires_grad]


def forward(backbone, family, x):
    values = backbone(x if family == "resnet18" else list(x))
    return values.mean(0, keepdim=True) if family == "resnet18" else values


def prepare():
    runner.torch = torch
    prepared, parent = previous.preparation.prepare()
    if parent != runner.read_json(previous.WORK / "plan.json"):
        raise ValueError("H07 full protocol changed")
    verified = runner.read_json(previous.WORK / "verification.json")
    if not verified["all_four_event_reports_reproduced_exactly"] or verified["identity"] != previous.execution_identity(parent):
        raise ValueError("Verify full H07 first")
    budget = runner.read_json(BUDGET)
    index = next(i for i, y in enumerate(prepared[2][0].flatten().tolist()) if y)
    row = parent["train_rows"][index]
    paths = (Path(__file__), BUDGET, previous.WORK / "verification.json", previous.WORK / "plan.json",
        ROOT / "configs/resnet18-weights.json", ROOT / "configs/video-weights.json",
        ROOT / "configs/resnet18-input.toml", ROOT / "configs/video-extractors.toml",
        ROOT / "src/video_event_highlights/features/full_frame.py", ROOT / "tests/test_backbone_probe.py")
    return prepared, {"hypothesis": "H08", "phase": "isolated_resource_probe", "budget": budget,
        "row": row, "environment": parent["environment"], "families": list(FAMILIES),
        "scope": "ResNet one 8s/16-frame clip; SlowFast one native clip, NOT full 32s window or effective batch16",
        "head": "Temporary linear Goal probe; no production head/checkpoint is trained",
        "spatial": "ResNet crop; SlowFast full-frame, matching retained candidates",
        "selection": "First positive base4096 train row; labels used only to exercise a loss, not assess quality",
        "bn_running_stats": "fixed", "test_used": False, "confirmation_panel_used": False,
        "backward_determinism": BACKWARD_POLICY,
        "provenance": {p.relative_to(ROOT).as_posix(): runner.digest(p) for p in paths}}


def input_clip(prepared, plan, family):
    row = plan["row"]
    source = previous.cache.check_source(prepared[0]["dataset"], row)
    config, _ = previous.cache.configs(family)
    intervals = previous.cache.windows_for(row, family, config)[1]
    interval = intervals[0] if family == "resnet18" else intervals[1]
    frames = 16 if family == "resnet18" else config[family]["frames"]
    with SequentialWindows(source, [interval], row["duration_ms"], frames) as decoder:
        (clip,) = decoder
    if any(clip.padded):
        raise ValueError("Probe interval unexpectedly padded")
    x = transform_frames(clip.frames, config) if family == "resnet18" else video_full_frame(clip.frames, config, family)
    return x.cuda() if family == "resnet18" else [v.unsqueeze(0).cuda() for v in x]


def case(prepared, plan, family, adapt, guard):
    previous.pilot.seed_everything(plan["budget"]["seed"])
    model = previous.cache.make_extractor(family)
    backbone = model.backbone
    trainable = configure(backbone, family, adapt)
    dim = 512 if family == "resnet18" else 2304
    head = nn.Linear(dim, 1).cuda()
    optimizer = torch.optim.Adam([{"params": head.parameters(), "lr": plan["budget"]["head_lr"]},
        {"params": trainable, "lr": plan["budget"]["suffix_lr"]}])
    x = input_clip(prepared, plan, family)
    bn = {name: value.detach().cpu().clone() for name, value in backbone.named_buffers()}
    suffix_before = trainable[0].detach().clone() if trainable else None
    torch.cuda.reset_peak_memory_stats()
    elapsed, losses, backward_warnings = [], [], []
    for step in range(plan["budget"]["warmup_steps"] + plan["budget"]["measured_steps"]):
        guard.check(boundary=True)
        torch.cuda.synchronize()
        started = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        logits = head(forward(backbone, family, x))
        loss = nn.functional.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite resource probe loss")
        backward_warnings.extend(backward_loss(loss, family, adapt))
        optimizer.step()
        torch.cuda.synchronize()
        seconds = time.monotonic() - started
        if step >= plan["budget"]["warmup_steps"]:
            elapsed.append(seconds)
            losses.append(float(loss.detach()))
    if any(not torch.equal(value.cpu(), bn[name]) for name, value in backbone.named_buffers()):
        raise ValueError("Probe changed frozen BN statistics")
    changed = bool(trainable and not torch.equal(trainable[0].detach(), suffix_before))
    if adapt and not changed:
        raise ValueError("Trainable suffix did not update")
    return {"outcome": "complete", "family": family, "adapt_suffix": adapt,
        "backward_determinism_policy": BACKWARD_POLICY if family == "slowfast_r50" and adapt else "strict",
        "backward_warnings": list(dict.fromkeys(backward_warnings)),
        "trainable_backbone_parameters": sum(p.numel() for p in trainable), "suffix_updated": changed,
        "bn_buffers_unchanged": True, "step_seconds": elapsed, "losses_mechanical_only": losses,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(), "free_total_cuda_bytes": list(torch.cuda.mem_get_info()),
        "mean_step_seconds": sum(elapsed) / len(elapsed), "production_weights_saved": False}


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
    with runner.locked_session(WORK, args.resume), runner.locked_session(previous.WORK, False), runner.locked_session(ROOT / "runs/sai-goal-test", False):
        runner.frozen_json(WORK / "plan.json", plan)
        if args.prepare:
            print("H08 resource protocol frozen; CUDA work not started")
            return
        if not torch.cuda.is_available():
            parser.error("CUDA required for the manual resource probe")
        if torch.cuda.get_device_name() != plan["environment"]["gpu"] or str(torch.__version__) != plan["environment"]["torch"]:
            raise ValueError("Resource probe environment changed")
        run_id = execution_identity(plan)
        guard = runner.Budget(plan["budget"], args.session_minutes, work=WORK, budget_file=BUDGET)
        try:
            for family in FAMILIES:
                for adapt in (False, True):
                    path = WORK / f"{family}-{'adapt' if adapt else 'frozen'}.json"
                    if path.exists():
                        if runner.read_json(path)["identity"] != run_id:
                            raise ValueError("Probe belongs to another protocol")
                        continue
                    guard.check(boundary=True)
                    print(f"H08 probe: {family}, suffix adaptation={adapt}", flush=True)
                    try:
                        result = case(prepared, plan, family, adapt, guard)
                    except RuntimeError as error:
                        if "out of memory" not in str(error).lower():
                            raise
                        result = {"outcome": "oom", "family": family, "adapt_suffix": adapt, "error": str(error)}
                    finally:
                        gc.collect()
                        torch.cuda.empty_cache()
                    runner.atomic_json(path, {"identity": run_id, **result})
            print(f"H08 resource probe complete: {WORK}", flush=True)
        except runner.StopRun as error:
            print(str(error), flush=True)
        finally:
            guard.close()


if __name__ == "__main__":
    main()
