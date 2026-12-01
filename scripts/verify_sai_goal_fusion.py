"""Reproduce H05 fusion predictions and reports on CPU without running any expert."""

from contextlib import ExitStack
import math

import torch

import run_sai_goal_fusion as experiment
from video_event_highlights.models.score_fusion import pack_inputs


class Guard:
    def check(self, **kwargs):
        pass


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metrics(result):
    totals = result["totals"]["max_f1"]
    tp, fp, fn = (totals[key] for key in ("tp", "fp", "fn"))
    require(tp + fn == 16, "Goal support changed")
    return {**totals, "f1": 2 * tp / (2 * tp + fp + fn), "local_tight_ap": result["local_tight_ap"]}


def read_inputs(prepared, sound, plan, run_id, name, index):
    # Direct readers deliberately have no CUDA, decoder, or cache-generation path.
    runner, work = experiment.runner, experiment.WORK
    if index == 2:
        path = experiment.ROOT / plan["sources"][name]["folder"] / "assessment-scores.pt"
        video = runner.load_tensor(path)
        require(video["identity"] == plan["sources"][name]["identity"], "Assessment video identity changed")
        video, scores, usable = video["scores"], sound["scores"], sound["usable"]
    else:
        split = experiment.SPLITS[index]
        video = runner.load_tensor(work / "cache" / name / f"{split}.pt")
        audio = runner.load_tensor(work / "cache/audio" / f"{split}.pt")
        require(video["identity"] == experiment.audio.baseline.extractors.identity([run_id, name, split])
                and audio["identity"] == experiment.audio.baseline.extractors.identity([run_id, "audio", split]),
                "Expert input cache identity changed")
        video, scores, usable = video["scores"], audio["scores"], audio["usable"]
        expected = plan["audio_coverage"][split]
        require(int(usable.sum()) == expected["usable"]
                and int(prepared[2][index][usable].sum()) == expected["positive"], "Audio coverage changed")
    require(video.shape == scores.shape == prepared[2][index].shape, "Input score shapes changed")
    features = pack_inputs(video, scores, usable)
    return features, torch.zeros(features.shape[:2], dtype=torch.bool), prepared[2][index].double()


def main():
    root, work, runner = experiment.ROOT, experiment.WORK, experiment.runner
    runner.torch = torch
    torch.set_num_threads(2)
    with ExitStack() as locks:
        for folder in (root / "runs/sai-goal-test", experiment.previous.previous.matched.WORK,
            experiment.context32.WORK, experiment.previous.previous.cache_source.WORK,
            experiment.previous.previous.WORK, experiment.previous.WORK, experiment.audio.WORK, work):
            locks.enter_context(runner.locked_session(folder, False))
        prepared, sound, plan = experiment.prepare()
        require(plan == runner.read_json(work / "plan.json"), "H05 protocol changed")
        run_id = experiment.audio.baseline.extractors.identity(plan)
        summary = runner.read_json(work / "summary.json")
        expected = {f"{name}-{arm}" for name in experiment.MODELS for arm in experiment.ARMS}
        require(summary["identity"] == run_id and summary["all_stages_complete"]
                and set(summary["completed"]) == expected and summary["test_used"] is False, "Incomplete H05 summary")
        ledger = runner.read_json(work / "budget-ledger.json")
        require(ledger["budget_sha256"] == runner.digest(experiment.BUDGET), "H05 budget changed")
        guard, stages = Guard(), {}
        for name in experiment.MODELS:
            input_path = work / name / "input-scores.json"
            require(experiment.input_provenance(name, plan) == runner.read_json(input_path), "Input score hashes changed")
            calibration = read_inputs(prepared, sound, plan, run_id, name, 1)
            assessment = read_inputs(prepared, sound, plan, run_id, name, 2)
            train = read_inputs(prepared, sound, plan, run_id, name, 0)
            source = runner.read_json(root / plan["sources"][name]["folder"] / "comparison.json")
            initial_losses = []
            for arm in experiment.ARMS:
                folder = work / name / arm
                key = f"{name}-{arm}"
                report_path = folder / "comparison.json"
                report = runner.read_json(report_path)
                reference = summary["completed"][key]
                best, last, saved = (runner.load_tensor(folder / item)
                                     for item in ("best.pt", "last.pt", "assessment-scores.pt"))
                stage_id = experiment.audio.baseline.extractors.identity([run_id, name, arm])
                require(all(item["identity"] == stage_id for item in (report, best, last, saved)), "Fusion identity changed")
                require(root / reference["report"] == report_path and runner.digest(report_path) == reference["sha256"],
                        "Fusion report hash changed")
                require(report["weights_sha256"] == runner.digest(folder / "best.pt")
                        and report["scores_sha256"] == runner.digest(folder / "assessment-scores.pt")
                        and report["input_scores_sha256"] == runner.digest(input_path), "Fusion artifact hash changed")
                experiment.seed_everything(plan["budget"]["seed"])
                model = experiment.make_head(arm, plan["budget"])
                initial_state = {param: value.detach().clone() for param, value in model.state_dict().items()}
                initial_loss = experiment.calibration_loss(model, calibration, plan["budget"]["head_batch_size"], guard)
                require(initial_loss == last["initial_validation_bce"], "Initial calibration loss did not reproduce")
                initial_losses.append(initial_loss)
                model.load_state_dict(best["model"], strict=True)
                require(sum(p.numel() for p in model.parameters()) == plan["parameters"][arm] == report["parameters"],
                        "Fusion parameter count changed")
                require(all(torch.isfinite(value).all() for value in best["model"].values()), "Nonfinite fusion weights")
                require(len(last["history"]) == last["epoch"] and last["epoch"] > 0, "Invalid fusion history")
                losses = [initial_loss, *[row["calibration_bce"] for row in last["history"]]]
                require(all(math.isfinite(value) for value in losses), "Nonfinite fusion calibration history")
                selected = min(range(len(losses)), key=losses.__getitem__)
                require(selected == best["epoch"] == last["best_epoch"] == report["best_epoch"]
                        and losses[selected] == last["best_loss"], "Fusion best epoch changed")
                require(all(torch.equal(value, last["best"][param]) for param, value in best["model"].items()),
                        "Best fusion checkpoint differs from selected state")
                if selected == 0:
                    require(all(torch.equal(value, initial_state[param]) for param, value in best["model"].items()),
                            "Epoch 0 differs from initial fusion state")
                actual_loss = experiment.calibration_loss(model, calibration, plan["budget"]["head_batch_size"], guard)
                require(actual_loss == losses[selected], "Selected calibration BCE did not reproduce from weights")
                probabilities, weights = experiment.score(model, assessment[0], plan["budget"]["head_batch_size"], guard)
                require(torch.equal(probabilities, saved["scores"]) and torch.equal(weights, saved["audio_weights"]),
                        "Fusion predictions did not reproduce bit for bit")
                video = assessment[0][:, 0, :1]
                missing = pack_inputs(video, video, torch.zeros(len(video), dtype=torch.bool))
                fallback, no_audio_weight = experiment.score(model, missing, plan["budget"]["head_batch_size"], guard)
                require(torch.equal(fallback, video) and torch.count_nonzero(no_audio_weight) == 0,
                        "Missing audio does not produce exact video fallback")
                fixed = experiment.make_head(experiment.ARMS[0], plan["budget"]).mix(assessment[0])[0].detach()
                group = prepared[0]["extra_grouped"]
                result = experiment.audio.baseline.comparison(prepared[0], {
                    "learned_fusion": experiment.audio.candidates(group, probabilities.numpy()),
                    "fixed_half": experiment.audio.candidates(group, fixed.numpy()),
                    "missing_audio": experiment.audio.candidates(group, fallback.numpy())})
                require(result == report["results"] == reference["results"], "Fusion event report did not reproduce")
                require(result["missing_audio"] == source["results"]["video_only"]
                        and report["grid_reference"] == reference["grid_reference"] == source["results"],
                        "Historical reference or no-audio report changed")
                available_weights = weights[assessment[0][:, 0, 2].bool()]
                statistics = {"available_windows": len(available_weights),
                    "unavailable_windows": len(weights) - len(available_weights),
                    "mean": float(available_weights.mean()) if len(available_weights) else None,
                    "quantiles_10_50_90": torch.quantile(available_weights.flatten(), weights.new_tensor([.1, .5, .9])).tolist()
                                          if len(available_weights) else []}
                require(statistics == report["audio_weight_statistics"] == reference["audio_weight_statistics"],
                        "Audio coefficient statistics changed")
                runtime = runner.read_json(folder / "runtime.json")
                require(runtime == report["runtime"] and runtime["identity"] == stage_id, "Runtime changed")
                stages[key] = {"name": name, "arm": arm, "best_epoch": selected, "epochs_trained": last["epoch"],
                    "initial_validation_bce": initial_loss, "selected_validation_bce": actual_loss,
                    "metrics": {mode: metrics(value) for mode, value in result.items()},
                    "grid_reference": metrics(source["results"]["video_plus_audio"]),
                    "audio_weight_statistics": statistics, "runtime": runtime,
                    "last_tensors_different_from_best": sum(not torch.equal(value, best["model"][param])
                                                            for param, value in last["model"].items()),
                    "weights_sha256": report["weights_sha256"], "scores_sha256": report["scores_sha256"],
                    "report_sha256": runner.digest(report_path), "input_scores_sha256": report["input_scores_sha256"]}
                print(f"Verified {name} / {arm}: selected {selected} / {last['epoch']} epochs", flush=True)
            require(initial_losses[0] == initial_losses[1], "Paired initial fusion probabilities differ")
        runner.atomic_json(work / "verification.json", {"identity": run_id, "checked_on": "2026-11-14",
            "checked_on_cpu": True, "source_and_code_hashes_verified": True, "input_hashes_verified": True,
            "all_eight_score_vectors_reproduced_bitwise": True, "selected_calibration_bce_reproduced_exactly": True,
            "all_eight_event_reports_reproduced_exactly": True, "all_missing_audio_fallbacks_verified": True,
            "charged_seconds": ledger["charged_seconds"], "stages": stages,
            "cache_bytes": sum(path.stat().st_size for path in (work / "cache").rglob("*.pt")),
            "development_matches": 6, "goal_support": 16, "seed": plan["budget"]["seed"], "test_used": False,
            "verifier_sha256": runner.digest(root / "scripts/verify_sai_goal_fusion.py")})
        print(f"All H05 scores, losses and reports verified: {work / 'verification.json'}", flush=True)


if __name__ == "__main__":
    main()
