"""Validate H03 checkpoints and reproduce all paired event/timing reports on CPU."""

from contextlib import ExitStack
import math

import numpy as np
import torch

import run_sai_goal_offset as experiment


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metrics(report):
    result = {}
    for mode in ("video_only", "video_plus_audio"):
        values = report["results"][mode]
        totals = values["totals"]["max_f1"]
        tp, fp, fn = (totals[key] for key in ("tp", "fp", "fn"))
        require(tp + fn == 16, "Development goal support changed")
        result[mode] = {**totals, "f1": 2 * tp / (2 * tp + fp + fn),
            "local_tight_ap": values["local_tight_ap"],
            "matched_tp_mae_ms": report["timing"][mode]["mean_absolute_error_ms"]}
    return result


def main():
    root, work, runner = experiment.ROOT, experiment.WORK, experiment.runner
    runner.torch = torch
    torch.set_num_threads(2)
    with ExitStack() as locks:
        for folder in (root / "runs/sai-goal-test", experiment.matched.WORK, experiment.context32.WORK,
                       experiment.cache_source.WORK, work):
            locks.enter_context(runner.locked_session(folder, False))
        prepared, sound, targets, plan = experiment.prepare()
        require(plan == runner.read_json(work / "plan.json"), "H03 protocol changed")
        run_id = experiment.audio.baseline.extractors.identity(plan)
        summary = runner.read_json(work / "summary.json")
        require(summary["identity"] == run_id and summary["all_stages_complete"]
                and set(summary["completed"]) == set(experiment.MODELS) and summary["test_used"] is False,
                "H03 summary is incomplete or incompatible")
        ledger = runner.read_json(work / "budget-ledger.json")
        require(ledger["budget_sha256"] == runner.digest(experiment.BUDGET), "Offset budget changed")
        families, offset_values = {}, {}
        for family in experiment.FAMILIES:
            folder = work / family
            report = runner.read_json(folder / "complete.json")
            best, last, saved = (runner.load_tensor(folder / name)
                                 for name in ("best.pt", "last.pt", "assessment-offsets.pt"))
            stage_id = experiment.audio.baseline.extractors.identity([run_id, family])
            require(all(item["identity"] == stage_id for item in (report, best, last, saved)),
                    "Offset family identity changed")
            require(report["weights_sha256"] == runner.digest(folder / "best.pt")
                    and report["offsets_sha256"] == runner.digest(folder / "assessment-offsets.pt"),
                    "Offset family checkpoint/prediction hash changed")
            model = experiment.make_head(family, plan["budget"])
            model.load_state_dict(best["model"], strict=True)
            require(all(torch.isfinite(value).all() for value in best["model"].values()), "Nonfinite offset weights")
            require(report["parameters"] == plan["parameters"][family] == sum(p.numel() for p in model.parameters()),
                    "Offset parameter count changed")
            require(len(last["history"]) == last["epoch"] and last["epoch"] > 0, "Invalid offset training history")
            losses = [last["initial_mae_ms"], *[row["calibration_mae_ms"] for row in last["history"]]]
            require(all(math.isfinite(value) for value in losses), "Nonfinite calibration errors")
            selected = min(range(len(losses)), key=losses.__getitem__)
            require(selected == last["best_epoch"] == best["epoch"] == report["best_epoch"]
                    and losses[selected] == last["best_mae_ms"], "Offset best-epoch selection changed")
            require(all(torch.equal(value, last["best"][key]) for key, value in best["model"].items()),
                    "Best checkpoint does not contain selected weights")
            offsets = saved["offsets_ms"]
            require(offsets.shape == targets[2].shape and torch.isfinite(offsets).all()
                    and (offsets.abs() <= plan["budget"]["radius_ms"] + .001).all(), "Invalid assessment offsets")
            positive = prepared[2][2][:, 0].bool()
            diagnostic = {"positive_window_mae_ms": float((offsets[positive] - targets[2][positive]).abs().mean()),
                          "center_positive_window_mae_ms": plan["support"][2]["center_mae_ms"]}
            require(diagnostic == report["assessment_diagnostic"], "Offset MAE diagnostic changed")
            runtime = runner.read_json(folder / "runtime.json")
            require(runtime == report["runtime"] and runtime["identity"] == stage_id, "Offset runtime changed")
            families[family] = {"epochs_trained": last["epoch"], "best_epoch": selected,
                "initial_calibration_mae_ms": losses[0], "best_calibration_mae_ms": losses[selected],
                "assessment_diagnostic": diagnostic, "runtime": runtime,
                "weights_sha256": report["weights_sha256"], "offsets_sha256": report["offsets_sha256"],
                "complete_sha256": runner.digest(folder / "complete.json")}
            offset_values[family] = offsets.double().numpy()
            print(f"Verified {family}: selected {selected} / {last['epoch']} epochs", flush=True)
        comparisons = {}
        for name in experiment.MODELS:
            path = work / "comparisons" / name / "comparison.json"
            report = runner.read_json(path)
            reference = summary["completed"][name]
            family = experiment.context32.family_for(name)
            require(report["identity"] == experiment.audio.baseline.extractors.identity([run_id, name])
                    and report["test_used"] is False, "Comparison identity changed")
            require(root / reference["path"] == path and runner.digest(path) == reference["sha256"],
                    "Comparison report hash changed")
            require(report["offsets_sha256"] == families[family]["offsets_sha256"]
                    and report["best_epoch"] == families[family]["best_epoch"], "Comparison uses another regressor")
            source, original = experiment.cache_source.source_for(name)
            require(report["source"] == plan["sources"][name], "Comparison source changed")
            scores = runner.load_tensor(source / "assessment-scores.pt")["scores"].double().numpy()
            offsets = offset_values[family]
            arguments = (prepared[0], scores, sound["scores"].numpy(), sound["usable"].numpy()[:, None])
            control = experiment.evaluation.compare(*arguments, np.zeros_like(offsets))
            shifted = experiment.evaluation.compare(*arguments, offsets)
            require(control == report["center"] == reference["center"]
                    and control["results"] == original["results"], "Zero control does not reproduce H01")
            require(shifted == report["offset"] == reference["offset"], "Offset report did not reproduce")
            common = experiment.evaluation.common_event_errors(control, shifted)
            require(common == report["common_event_errors"] == reference["common_event_errors"],
                    "Common-event timing metrics changed")
            comparisons[name] = {"center": metrics(control), "offset": metrics(shifted),
                "common_event_errors": common, "report_sha256": runner.digest(path),
                "evaluation_seconds": report["evaluation_seconds"]}
            print(f"Reproduced paired comparison: {name}", flush=True)
        runner.atomic_json(work / "verification.json", {"identity": run_id, "checked_on": "2026-11-14",
            "checked_on_cpu": True, "all_four_paired_reports_reproduced_exactly": True,
            "source_and_code_hashes_verified": True, "best_epoch_selection_verified": True,
            "charged_seconds": ledger["charged_seconds"], "families": families, "comparisons": comparisons,
            "development_matches": 6, "goal_support": 16, "seed": plan["budget"]["seed"], "test_used": False,
            "verifier_sha256": runner.digest(root / "scripts/verify_sai_goal_offset.py")})
        print(f"H03 verified: {work / 'verification.json'}", flush=True)


if __name__ == "__main__":
    main()
