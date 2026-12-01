"""H05: train constant/conditional score fusion; frozen H01 experts and old audio CNN."""

import argparse
from contextlib import ExitStack
import importlib.metadata
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

import run_sai_goal_context_loss as previous
from video_event_highlights.models.score_fusion import ScoreFusion, pack_inputs
from video_event_highlights.training.state import restore_rng, rng_state, seed_everything

ROOT, runner, audio, context32 = previous.ROOT, previous.runner, previous.audio, previous.context32
WORK = ROOT / "runs/sai-goal-fusion"
BUDGET = ROOT / "configs/goal-fusion-budget.json"
MODELS = previous.MODELS
ARMS = ("learned-constant", "conditional-gate")
SPLITS = ("train", "calibration", "assessment")


def make_head(arm, budget):
    return ScoreFusion(arm, budget["hidden_dim"])


def audio_cache_paths(prepared, index):
    videos = dict.fromkeys(row["video_path"] for block in prepared[1][index][2] for row in block)
    return [audio.WORK / "cache" / SPLITS[index] / f"{i:04d}.pt" for i in range(1, len(videos) + 1)]


def prepare():
    prepared, sound, _, parent = previous.prepare()
    if parent != runner.read_json(previous.WORK / "plan.json"):
        raise ValueError("H04 protocol changed")
    verified = runner.read_json(previous.WORK / "verification.json")
    if (verified["identity"] != audio.baseline.extractors.identity(parent)
            or not verified["all_eight_reports_reproduced_exactly"] or verified["test_used"] is not False):
        raise ValueError("Complete and verify H04 before H05")
    for index in (0, 1):
        for path in audio_cache_paths(prepared, index):
            if not path.is_file():
                raise FileNotFoundError(f"Restore the existing audio cache; H05 never decodes media: {path}")
    budget = runner.read_json(BUDGET)
    paths = (Path(__file__), BUDGET, ROOT / "src/video_event_highlights/models/score_fusion.py",
        ROOT / "scripts/run_sai_goal_context_loss.py", ROOT / "src/video_event_highlights/training/contextual.py",
        previous.WORK / "plan.json", previous.WORK / "verification.json",
        ROOT / "scripts/run_sai_goal_vlad.py", ROOT / "scripts/run_sai_goal_audio.py",
        ROOT / "scripts/run_sai_goal_matched.py", ROOT / "src/video_event_highlights/training/state.py",
        ROOT / "scripts/run_sai19.py", audio.WORK / "plan.json", audio.WORK / "best.pt",
        audio.WORK / "comparison.json", audio.WORK / "assessment-scores.pt")
    parameters = {arm: sum(p.numel() for p in make_head(arm, budget).parameters()) for arm in ARMS}
    audio_report = runner.read_json(audio.WORK / "comparison.json")
    plan = {"hypothesis": "H05", "models": list(MODELS), "arms": list(ARMS), "parameters": parameters,
        "experts": "Frozen H01 sparse 32s video classifiers and the original audio CNN; no H03/H04 combination",
        "method": "p=(1-w)*video+w*audio, w=0.75*sigmoid(g); constant g or 4->8->1 confidence gate",
        "gate_inputs": ["video probability", "audio probability", "absolute disagreement", "probability product"],
        "initialization": "Both arms output weight 0.5 with available sound; random hidden layers, zero output weights",
        "missing_audio": "Exactly the unmodified video probability, weight zero; unavailable audio is sanitized",
        "training": "Train fusion only on existing 4096 train windows; all minibatch loss weights 1",
        "selection": "Unweighted calibration BCE, same for both learned arms; epoch 0 eligible",
        "evaluation": "Frozen old LOMO grid reference, fixed 0.5 baseline, learned scalar and learned gate; "
                      "learned arms use LOMO only for thresholds, not for fitting weights",
        "limitation": "Base expert predictions are in-sample on train, not cross-fitted; old grid uses a different "
                      "development fitting procedure; scalar/gate share the new train/calibration protocol",
        "precision": "FP32 frozen expert scoring on CUDA; tiny fusion heads and direct mixture FP64 on CPU",
        "sources": parent["sources"], "environment": parent["environment"], "budget": budget,
        "counts": prepared[3], "audio_coverage": audio_report["coverage"],
        "h01_identity": parent["h01_identity"], "matched_identity": parent["matched_identity"],
        "test_used": False, "media_decoding": False,
        "provenance": {path.relative_to(ROOT).as_posix(): runner.digest(path) for path in paths}}
    return prepared, sound, plan


def read_audio_cache(prepared, index, guard, expected_identity):
    rows = [row for block in prepared[1][index][2] for row in block]
    grouped = {}
    for i, row in enumerate(rows):
        grouped.setdefault(row["video_path"], []).append(i)
    spectra = torch.empty((len(rows), audio.MELS, audio.FRAMES), dtype=torch.uint8)
    usable = torch.empty(len(rows), dtype=torch.bool)
    for path, (video, indices) in zip(audio_cache_paths(prepared, index), grouped.items(), strict=True):
        guard.check(boundary=True)
        payload = runner.load_tensor(path)  # No decoder or missing-cache extraction path.
        values, available = payload["spectra"], payload["usable"]
        if (payload["identity"] != expected_identity or payload["video"] != video
                or values.shape != (len(indices), audio.MELS, audio.FRAMES) or values.dtype != torch.uint8
                or available.shape != (len(indices),) or available.dtype != torch.bool):
            raise ValueError(f"Invalid frozen audio cache: {path}")
        spectra[indices], usable[indices] = values, available
    return spectra, usable


def cached_audio(prepared, sound, plan, index, guard, run_id):
    if index == 2:
        return sound["scores"], sound["usable"]
    path = WORK / "cache" / "audio" / f"{SPLITS[index]}.pt"
    cache_id = audio.baseline.extractors.identity([run_id, "audio", SPLITS[index]])
    if not path.exists():
        started = time.monotonic()
        spectra, usable = read_audio_cache(prepared, index, guard, sound["identity"])
        model = audio.GoalAudio().cuda().eval().requires_grad_(False)
        state = runner.load_tensor(audio.WORK / "best.pt")
        if state["identity"] != sound["identity"]:
            raise ValueError("Frozen audio weights changed")
        model.load_state_dict(state["model"], strict=True)
        scores = audio.score_audio(model, spectra, usable, plan["budget"]["head_batch_size"], guard)
        guard.cache_write(path, {"identity": cache_id, "scores": scores, "usable": usable,
            "creation_seconds": time.monotonic() - started})
        del model, spectra
        torch.cuda.empty_cache()
    saved = runner.load_tensor(path)
    scores, usable = saved["scores"], saved["usable"]
    expected = plan["audio_coverage"][SPLITS[index]]
    if (saved["identity"] != cache_id or scores.shape != prepared[2][index].shape
            or usable.shape != (len(scores),) or usable.dtype != torch.bool
            or int(usable.sum()) != expected["usable"]
            or int(prepared[2][index][usable].sum()) != expected["positive"]):
        raise ValueError("Frozen audio scores/availability changed")
    return scores, usable


def cached_video(prepared, plan, name, index, guard, run_id):
    source = ROOT / plan["sources"][name]["folder"]
    if index == 2:
        path = source / "assessment-scores.pt"
        if runner.digest(path) != plan["sources"][name]["scores_sha256"]:
            raise ValueError("Frozen assessment classifier probabilities changed")
        return runner.load_tensor(path)["scores"]
    path = WORK / "cache" / name / f"{SPLITS[index]}.pt"
    cache_id = audio.baseline.extractors.identity([run_id, name, SPLITS[index]])
    if not path.exists():
        started = time.monotonic()
        data = previous.previous.cache_source.load_data(prepared, name, index, guard, plan)
        model = previous.make_head(name).cuda().eval().requires_grad_(False)
        state = runner.load_tensor(source / "best.pt")
        if state["identity"] != plan["sources"][name]["identity"]:
            raise ValueError("Frozen video checkpoint changed")
        model.load_state_dict(state["model"], strict=True)
        scores = previous.predict(model, data, plan["budget"]["expert_batch_size"], guard)[1]
        guard.cache_write(path, {"identity": cache_id, "scores": scores,
                                "creation_seconds": time.monotonic() - started})
        del model, data
        torch.cuda.empty_cache()
    saved = runner.load_tensor(path)
    if saved["identity"] != cache_id or saved["scores"].shape != prepared[2][index].shape:
        raise ValueError("Frozen video score cache changed")
    return saved["scores"]


def load_inputs(prepared, sound, plan, name, index, guard, run_id):
    video = cached_video(prepared, plan, name, index, guard, run_id)
    audio_scores, usable = cached_audio(prepared, sound, plan, index, guard, run_id)
    features = pack_inputs(video, audio_scores, usable)
    return features, torch.zeros(features.shape[:2], dtype=torch.bool), prepared[2][index].double()


@torch.inference_mode()
def score(model, features, size, guard):
    model.eval()
    probabilities, weights = [], []
    for start in range(0, len(features), size):
        guard.check()
        values, weight = model.mix(features[start:start + size])
        probabilities.append(values)
        weights.append(weight)
    return torch.cat(probabilities), torch.cat(weights)


@torch.inference_mode()
def calibration_loss(model, data, size, guard):
    model.eval()
    logits = []
    for start in range(0, len(data[0]), size):
        guard.check()
        logits.append(model(data[0][start:start + size], data[1][start:start + size]))
    loss = float(F.binary_cross_entropy_with_logits(torch.cat(logits), data[2]))
    if not math.isfinite(loss):
        raise ValueError("Nonfinite fusion calibration BCE")
    return loss


def fit(model, optimizer, train, calibration, guard, folder, stage_id, budget):
    path = folder / "last.pt"
    if path.exists():
        state = runner.load_tensor(path)
        if state["identity"] != stage_id:
            raise ValueError("Fusion training checkpoint identity changed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"])
    else:
        initial = calibration_loss(model, calibration, budget["head_batch_size"], guard)
        state = {"identity": stage_id, "epoch": 0, "best_epoch": 0, "history": [],
            "initial_validation_bce": initial, "best_loss": initial,
            "best": {key: value.detach().clone() for key, value in model.state_dict().items()},
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng_state()}
        runner.atomic_bytes(path, runner.tensor_bytes(state))
    while state["epoch"] < budget["max_epochs"] and state["epoch"] - state["best_epoch"] < budget["patience"]:
        guard.check(boundary=True)
        epoch = state["epoch"] + 1
        order = torch.randperm(len(train[0]), generator=torch.Generator().manual_seed(budget["seed"] + epoch))
        model.train()
        total = 0.
        for indices in order.split(budget["head_batch_size"]):
            guard.check()
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(train[0][indices], train[1][indices]), train[2][indices])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite fusion training BCE")
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(indices)
        value = calibration_loss(model, calibration, budget["head_batch_size"], guard)
        state["history"].append({"train_bce": total / len(train[0]), "calibration_bce": value})
        if value < state["best_loss"]:
            state.update(best_epoch=epoch, best_loss=value,
                best={key: parameter.detach().clone() for key, parameter in model.state_dict().items()})
        state.update(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(), rng=rng_state())
        runner.atomic_bytes(path, runner.tensor_bytes(state))
        print(f"H05 epoch {epoch}: calibration BCE {value:.6f}", flush=True)
    guard.check(boundary=True)
    model.load_state_dict(state["best"])
    return state["best_epoch"]


def input_provenance(name, plan):
    paths = [WORK / "cache" / family / f"{split}.pt"
             for family in (name, "audio") for split in SPLITS[:2]]
    paths += [ROOT / plan["sources"][name]["folder"] / "assessment-scores.pt",
              audio.WORK / "assessment-scores.pt"]
    return {path.relative_to(ROOT).as_posix(): runner.digest(path) for path in paths}


def run_stage(prepared, sound, plan, name, arm, guard, stage_id, folder, run_id):
    budget = plan["budget"]
    seed_everything(budget["seed"])
    model = make_head(arm, budget)  # Fusion training is CPU only.
    best = folder / "best.pt"
    input_seconds, fit_seconds = 0., 0.
    if not best.exists():
        started = time.monotonic()
        train = load_inputs(prepared, sound, plan, name, 0, guard, run_id)
        calibration = load_inputs(prepared, sound, plan, name, 1, guard, run_id)
        runner.frozen_json(WORK / name / "input-scores.json", input_provenance(name, plan))
        input_seconds = time.monotonic() - started
        optimizer = torch.optim.Adam(model.parameters(), lr=budget["learning_rate"])
        started = time.monotonic()
        epoch = fit(model, optimizer, train, calibration, guard, folder, stage_id, budget)
        fit_seconds = time.monotonic() - started
        runner.atomic_bytes(best, runner.tensor_bytes({"identity": stage_id, "epoch": epoch, "model": model.state_dict()}))
        del train, calibration, optimizer
    checkpoint = runner.load_tensor(best)
    if checkpoint["identity"] != stage_id:
        raise ValueError("Fusion checkpoint identity changed")
    model.load_state_dict(checkpoint["model"], strict=True)
    if input_provenance(name, plan) != runner.read_json(WORK / name / "input-scores.json"):
        raise ValueError("Fusion experts' cached input probabilities changed")
    data = load_inputs(prepared, sound, plan, name, 2, guard, run_id)
    features = data[0]
    scores_path = folder / "assessment-scores.pt"
    guard.check(boundary=True)
    if not scores_path.exists():
        started = time.monotonic()
        values, weights = score(model, features, budget["head_batch_size"], guard)
        runner.atomic_bytes(scores_path, runner.tensor_bytes({"identity": stage_id, "scores": values,
            "audio_weights": weights, "scoring_seconds": time.monotonic() - started}))
    saved = runner.load_tensor(scores_path)
    values, weights = saved["scores"], saved["audio_weights"]
    if (saved["identity"] != stage_id or values.shape != sound["scores"].shape or weights.shape != values.shape
            or not torch.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all()
            or not torch.isfinite(weights).all() or not ((weights >= 0) & (weights <= .75)).all()):
        raise ValueError("Invalid fusion probabilities or weights")
    # Test actual learned weights under complete audio loss, including expert probabilities 0/1.
    video = features[:, 0, :1]
    unavailable = pack_inputs(video, video, torch.zeros(len(video), dtype=torch.bool))
    fallback, fallback_weights = score(model, unavailable, budget["head_batch_size"], guard)
    if not torch.equal(fallback, video) or torch.count_nonzero(fallback_weights):
        raise ValueError("Missing-audio fallback changed video probabilities")
    fixed = make_head(ARMS[0], budget).mix(features)[0].detach()
    group = prepared[0]["extra_grouped"]
    guard.check(boundary=True)
    results = audio.baseline.comparison(prepared[0], {
        "learned_fusion": audio.candidates(group, values.numpy()),
        "fixed_half": audio.candidates(group, fixed.numpy()),
        "missing_audio": audio.candidates(group, fallback.numpy())})
    source = runner.read_json(ROOT / plan["sources"][name]["folder"] / "comparison.json")
    if results["missing_audio"] != source["results"]["video_only"]:
        raise ValueError("Missing-audio event report does not reproduce H01 video")
    available_weights = weights[features[:, 0, 2].bool()]
    statistics = {"available_windows": len(available_weights), "unavailable_windows": len(weights) - len(available_weights),
        "mean": float(available_weights.mean()) if len(available_weights) else None,
        "quantiles_10_50_90": torch.quantile(available_weights.flatten(), weights.new_tensor([.1, .5, .9])).tolist()
                              if len(available_weights) else []}
    return {"identity": stage_id, "name": name, "arm": arm, "best_epoch": checkpoint["epoch"],
        "parameters": plan["parameters"][arm], "weights_sha256": runner.digest(best),
        "input_scores_sha256": runner.digest(WORK / name / "input-scores.json"),
        "scores_sha256": runner.digest(scores_path), "results": results, "grid_reference": source["results"],
        "audio_weight_statistics": statistics, "all_audio_missing_equals_video_exactly": True,
        "input_loading_seconds_this_attempt": input_seconds, "fit_seconds_this_attempt": fit_seconds,
        "assessment_scoring_seconds": saved["scoring_seconds"]}


def stage(prepared, sound, plan, name, arm, guard, run_id):
    folder = WORK / name / arm
    folder.mkdir(parents=True, exist_ok=True)
    stage_id = audio.baseline.extractors.identity([run_id, name, arm])
    path = folder / "comparison.json"
    if path.exists():
        saved = runner.read_json(path)
        if (saved["identity"] != stage_id or runner.digest(folder / "best.pt") != saved["weights_sha256"]
                or runner.digest(folder / "assessment-scores.pt") != saved["scores_sha256"]):
            raise ValueError("Completed H05 stage changed")
        print(f"Already completed H05 {name} / {arm}", flush=True)
        return
    runtime_path = folder / "runtime.json"
    runtime = runner.read_json(runtime_path) if runtime_path.exists() else {
        "identity": stage_id, "active_seconds": 0., "attempts": 0, "peak_cuda_allocated_bytes": 0}
    if runtime["identity"] != stage_id:
        raise ValueError("H05 runtime identity changed")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print(f"Starting H05 {name} / {arm}", flush=True)
    started = time.monotonic()
    try:
        result = run_stage(prepared, sound, plan, name, arm, guard, stage_id, folder, run_id)
    finally:
        runtime["active_seconds"] += time.monotonic() - started
        runtime["attempts"] += 1
        runtime["peak_cuda_allocated_bytes"] = max(runtime["peak_cuda_allocated_bytes"], torch.cuda.max_memory_allocated())
        runner.atomic_json(runtime_path, runtime)
    runner.atomic_json(path, {**result, "runtime": runtime})
    print(f"Stage complete: {path}", flush=True)


def summary(plan, run_id):
    reports = {}
    for name in MODELS:
        for arm in ARMS:
            path = WORK / name / arm / "comparison.json"
            if path.exists():
                report = runner.read_json(path)
                if report["identity"] != audio.baseline.extractors.identity([run_id, name, arm]):
                    raise ValueError("Incompatible fusion summary stage")
                reports[f"{name}-{arm}"] = {"report": path.relative_to(ROOT).as_posix(), "sha256": runner.digest(path),
                    "results": report["results"], "grid_reference": report["grid_reference"],
                    "audio_weight_statistics": report["audio_weight_statistics"]}
    runner.atomic_json(WORK / "summary.json", {"identity": run_id, "completed": reports,
        "all_stages_complete": len(reports) == 8, "test_used": False})


def check(prepared, sound, plan):
    for name in MODELS:
        source = ROOT / plan["sources"][name]["folder"]
        video = runner.load_tensor(source / "assessment-scores.pt")["scores"][:8]
        features = pack_inputs(video, sound["scores"][:8], sound["usable"][:8])
        values = [make_head(arm, plan["budget"]).mix(features)[0] for arm in ARMS]
        torch.testing.assert_close(values[0], values[1], atol=0, rtol=0)
    print(f"H05 identical 50/50 initial mixtures on real scores verified. Parameters {plan['parameters']}")
    print("Frozen audio caches present; train/calibration expert scoring and fusion training were not launched.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true")
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--resume", action="store_true")
    parser.add_argument("--session-minutes", type=float)
    args = parser.parse_args()
    if not (args.check or args.prepare) and (args.session_minutes is None or not math.isfinite(args.session_minutes)
                                           or args.session_minutes <= 0):
        parser.error("Specify positive --session-minutes")
    runner.torch = torch
    torch.set_num_threads(1 if args.check or args.prepare else 2)
    prepared, sound, plan = prepare()
    if args.check:
        check(prepared, sound, plan)
        return
    WORK.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        with runner.locked_session(WORK, False):
            runner.frozen_json(WORK / "plan.json", plan)
        print(f"H05 protocol frozen: {WORK / 'plan.json'}")
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required to score the frozen train/calibration experts")
    environment = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "packages": {name: importlib.metadata.version(name) for name in plan["environment"]["packages"]}}
    if environment != plan["environment"]:
        raise ValueError("Environment differs from the frozen experts")
    with ExitStack() as locks:
        for folder, resume in ((ROOT / "runs/sai-goal-test", False), (previous.previous.matched.WORK, False),
            (context32.WORK, False), (previous.previous.cache_source.WORK, False),
            (previous.previous.WORK, False), (previous.WORK, False), (audio.WORK, False), (WORK, args.resume)):
            locks.enter_context(runner.locked_session(folder, resume))
        runner.frozen_json(WORK / "plan.json", plan)
        run_id = audio.baseline.extractors.identity(plan)
        guard = runner.Budget(plan["budget"], args.session_minutes, work=WORK, budget_file=BUDGET)
        try:
            for name in (args.model,) if args.model else MODELS:
                for arm in ARMS:
                    guard.check(boundary=True)
                    stage(prepared, sound, plan, name, arm, guard, run_id)
                    summary(plan, run_id)
            print(f"Selected H05 models complete: {WORK / 'summary.json'}", flush=True)
        except runner.StopRun as error:
            print(str(error), flush=True)
        finally:
            guard.close()


if __name__ == "__main__":
    main()
