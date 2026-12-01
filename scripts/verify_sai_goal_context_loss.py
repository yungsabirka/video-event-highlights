"""Audit the completed H04 loss ablation and reproduce development reports on CPU."""

from contextlib import ExitStack
import math

import torch

import run_sai_goal_context_loss as experiment


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metrics(results):
    summary = {}
    for mode in ("video_only", "video_plus_audio"):
        values = results[mode]
        totals = values["totals"]["max_f1"]
        tp, fp, fn = (totals[key] for key in ("tp", "fp", "fn"))
        require(tp + fn == 16, "Development goal support changed")
        summary[mode] = {**totals, "f1": 2 * tp / (2 * tp + fp + fn),
            "precision": tp / (tp + fp) if tp + fp else 0, "recall": tp / (tp + fn),
            "local_tight_ap": values["local_tight_ap"]}
    return summary


def main():
    root, work, runner = experiment.ROOT, experiment.WORK, experiment.runner
    runner.torch = torch
    torch.set_num_threads(2)
    with ExitStack() as locks:
        for folder in (root / "runs/sai-goal-test", experiment.previous.matched.WORK, experiment.context32.WORK,
                       experiment.previous.cache_source.WORK, experiment.previous.WORK, work):
            locks.enter_context(runner.locked_session(folder, False))
        prepared, sound, weights, plan = experiment.prepare()
        require(plan == runner.read_json(work / "plan.json"), "H04 frozen protocol changed")
        run_id = experiment.audio.baseline.extractors.identity(plan)
        summary = runner.read_json(work / "summary.json")
        expected = {f"{name}-{arm}" for name in experiment.MODELS for arm in experiment.ARMS}
        require(summary["identity"] == run_id and summary["all_stages_complete"]
                and set(summary["completed"]) == expected and summary["test_used"] is False,
                "H04 summary is incomplete or incompatible")
        ledger = runner.read_json(work / "budget-ledger.json")
        require(ledger["budget_sha256"] == runner.digest(experiment.BUDGET), "H04 budget changed")
        require(experiment.audio.baseline.extractors.identity(weights.tolist())
                == plan["weight_summary"]["weights_identity"], "Context weights changed")
        original = runner.read_json(experiment.context32.WORK / "summary.json")
        sources = {name: original["completed"][f"{name}-32s"]["results"] for name in experiment.MODELS}
        require(sources == summary["original_h01_32s"], "Historical reference results changed")
        stages = {}
        for name in experiment.MODELS:
            initial_losses = []
            for arm in experiment.ARMS:
                key = f"{name}-{arm}"
                folder = work / name / arm
                report_path = folder / "comparison.json"
                report = runner.read_json(report_path)
                reference = summary["completed"][key]
                stage_id = experiment.audio.baseline.extractors.identity([run_id, name, arm])
                best, last, saved = (runner.load_tensor(folder / filename)
                                     for filename in ("best.pt", "last.pt", "assessment-scores.pt"))
                require(all(item["identity"] == stage_id for item in (report, best, last, saved)),
                        "H04 stage identity changed")
                require(root / reference["report"] == report_path and runner.digest(report_path) == reference["sha256"],
                        "H04 report hash changed")
                require(report["weights_sha256"] == runner.digest(folder / "best.pt")
                        and report["scores_sha256"] == runner.digest(folder / "assessment-scores.pt"),
                        "H04 checkpoint or scores hash changed")
                experiment.seed_everything(plan["budget"]["seed"])
                model = experiment.make_head(name)
                require(experiment.state_digest(model) == plan["initial_state_sha256"][name]
                        == last["initial_state_sha256"] == report["initial_state_sha256"],
                        "H04 paired initialization changed")
                require(sum(p.numel() for p in model.parameters()) == plan["parameters"][name]
                        == report["parameters"], "H04 parameter count changed")
                model.load_state_dict(best["model"], strict=True)
                require(all(torch.isfinite(value).all() for value in best["model"].values()), "Nonfinite H04 weights")
                require(len(last["history"]) == last["epoch"] and last["epoch"] > 0, "Invalid H04 history")
                losses = [last["initial_validation_bce"], *[row["calibration_bce"] for row in last["history"]]]
                require(all(math.isfinite(value) for value in losses), "Nonfinite calibration BCE")
                selected = min(range(len(losses)), key=losses.__getitem__)
                require(selected == last["best_epoch"] == best["epoch"] == report["best_epoch"]
                        and losses[selected] == last["best_loss"], "H04 selected epoch changed")
                require(all(torch.equal(value, last["best"][param]) for param, value in best["model"].items()),
                        "H04 best checkpoint does not match selected weights")
                initial_losses.append(losses[0])
                scores = saved["scores"]
                require(scores.shape == sound["scores"].shape and torch.isfinite(scores).all()
                        and ((scores >= 0) & (scores <= 1)).all(), "Invalid H04 scores")
                result = experiment.audio.compare(prepared[0], scores.double().numpy(), sound["scores"].numpy(),
                                                   sound["usable"].numpy()[:, None])
                require(result == report["results"] == reference["results"], "H04 report did not reproduce")
                runtime = runner.read_json(folder / "runtime.json")
                require(runtime == report["runtime"] == reference["runtime"]
                        and runtime["identity"] == stage_id, "H04 runtime changed")
                stages[key] = {"name": name, "arm": arm, "epochs_trained": last["epoch"], "best_epoch": selected,
                    "initial_validation_bce": losses[0], "selected_validation_bce": losses[selected],
                    "metrics": metrics(result), "runtime": runtime, "weights_sha256": report["weights_sha256"],
                    "scores_sha256": report["scores_sha256"], "report_sha256": runner.digest(report_path)}
                print(f"Verified {name} / {arm}: selected {selected} / {last['epoch']} epochs", flush=True)
            require(initial_losses[0] == initial_losses[1], "Paired initial calibration BCE differs")
        runner.atomic_json(work / "verification.json", {"identity": run_id, "checked_on": "2026-11-14",
            "checked_on_cpu": True, "all_eight_reports_reproduced_exactly": True,
            "source_and_code_hashes_verified": True, "paired_initial_states_verified": True,
            "paired_initial_calibration_bce_identical": True, "best_epoch_selection_verified": True,
            "charged_seconds": ledger["charged_seconds"], "stages": stages,
            "original_h01_32s": {name: metrics(results) for name, results in sources.items()},
            "development_matches": 6, "goal_support": 16, "seed": plan["budget"]["seed"], "test_used": False,
            "verifier_sha256": runner.digest(root / "scripts/verify_sai_goal_context_loss.py")})
        print(f"All eight H04 reports verified: {work / 'verification.json'}", flush=True)


if __name__ == "__main__":
    main()
