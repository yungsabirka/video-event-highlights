"""Verify completed H02 artifacts and reproduce development reports on CPU."""

from contextlib import ExitStack
import math

import torch

import run_sai_goal_vlad as experiment


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    runner, root, work = experiment.runner, experiment.ROOT, experiment.WORK
    runner.torch = torch
    torch.set_num_threads(2)
    with ExitStack() as locks:
        for folder in (root / "runs/sai-goal-test", experiment.matched.WORK, experiment.context32.WORK, work):
            locks.enter_context(runner.locked_session(folder, False))
        prepared, sound, plan = experiment.prepare()
        require(plan == runner.read_json(work / "plan.json"), "H02 protocol changed")
        run_id = experiment.audio.baseline.extractors.identity(plan)
        summary = runner.read_json(work / "summary.json")
        expected_keys = {f"{name}-{arm}" for name in experiment.MODELS for arm in experiment.ARMS}
        require(summary["identity"] == run_id and summary["all_stages_complete"]
                and set(summary["completed"]) == expected_keys and summary["test_used"] is False,
                "H02 summary is incomplete or incompatible")
        ledger = runner.read_json(work / "budget-ledger.json")
        require(ledger["budget_sha256"] == runner.digest(experiment.BUDGET), "Budget changed")
        stages = []
        reproduced = {}
        for name in experiment.MODELS:
            source_folder, _ = experiment.source_for(name)
            source_state = runner.load_tensor(source_folder / "best.pt")["model"]
            source_scores = runner.load_tensor(source_folder / "assessment-scores.pt")["scores"]
            for arm in experiment.ARMS:
                folder = work / name / arm
                stage_id = experiment.audio.baseline.extractors.identity([run_id, name, arm])
                report_path = folder / "comparison.json"
                report = runner.read_json(report_path)
                reference = summary["completed"][f"{name}-{arm}"]
                require(root / reference["report"] == report_path
                        and reference["sha256"] == runner.digest(report_path), "Stage report hash changed")
                best = runner.load_tensor(folder / "best.pt")
                last = runner.load_tensor(folder / "last.pt")
                saved = runner.load_tensor(folder / "assessment-scores.pt")
                require(all(item["identity"] == stage_id for item in (report, best, last, saved)),
                        "Stage artifact identity changed")
                for filename, key in (("best.pt", "weights_sha256"), ("assessment-scores.pt", "scores_sha256")):
                    require(runner.digest(folder / filename) == report[key], f"Hash changed: {folder / filename}")
                model = experiment.make_head(name, arm, plan["budget"])
                model.load_state_dict(best["model"], strict=True)
                require(all(torch.isfinite(value).all() for value in best["model"].values()), "Nonfinite weights")
                require(report["parameters"] == sum(p.numel() for p in model.parameters())
                        == plan["parameters"][name][arm], "Parameter count changed")
                require(len(last["history"]) == last["epoch"]
                        and all(math.isfinite(value) for value in last["history"]), "Invalid training history")
                losses = [last["initial_validation_bce"], *last["history"]]
                selected = min(range(len(losses)), key=losses.__getitem__)
                require(selected == last["best_epoch"] == best["epoch"] == report["best_epoch"]
                        and last["best_loss"] == losses[selected], "Best-epoch selection changed")
                require(all(torch.equal(value, last["best"][key]) for key, value in best["model"].items()),
                        "Best checkpoint differs from saved selected weights")
                scores = saved["scores"]
                require(scores.shape == sound["scores"].shape and torch.isfinite(scores).all()
                        and ((scores >= 0) & (scores <= 1)).all(), "Invalid scores")
                identical_source = torch.equal(scores, source_scores)
                if selected == 0:
                    prefix = "base." if arm == "vlad-adapter" else ""
                    require(all(torch.equal(value, best["model"][prefix + key])
                                for key, value in source_state.items()), "Epoch 0 differs from its source")
                    if arm == "vlad-adapter":
                        require(torch.count_nonzero(best["model"]["correction.weight"]) == 0,
                                "Epoch 0 has a nonzero correction")
                    require(identical_source, "Epoch-0 scores differ from source scores")
                # Reuse only when the exact probability tensors match, still check both full reports.
                cache_key = runner.digest(folder / "assessment-scores.pt")
                match = next((value for previous, value in reproduced.values()
                              if torch.equal(previous, scores)), None)
                if match is None:
                    match = experiment.audio.compare(prepared[0], scores.double().numpy(),
                        sound["scores"].numpy(), sound["usable"].numpy()[:, None])
                    reproduced[cache_key] = (scores, match)
                require(match == report["results"] == reference["results"], "Recomputed report differs")
                metrics = {}
                for mode in ("video_only", "video_plus_audio"):
                    totals = match[mode]["totals"]["max_f1"]
                    tp, fp, fn = (totals[key] for key in ("tp", "fp", "fn"))
                    require(tp + fn == 16, "Goal support changed")
                    metrics[mode] = {**totals, "f1": 2 * tp / (2 * tp + fp + fn),
                                    "precision": tp / (tp + fp) if tp + fp else 0,
                                    "recall": tp / (tp + fn), "local_tight_ap": match[mode]["local_tight_ap"]}
                runtime = runner.read_json(folder / "runtime.json")
                require(runtime == report["runtime"] == reference["runtime"], "Runtime record changed")
                changed = sum(not torch.equal(value, best["model"][key]) for key, value in last["model"].items())
                item = {"name": name, "arm": arm, "epochs_trained": last["epoch"], "best_epoch": selected,
                    "initial_validation_bce": losses[0], "lowest_trained_validation_bce": min(losses[1:]),
                    "last_validation_bce": losses[-1], "last_tensors_different_from_best": changed,
                    "scores_identical_to_h01": identical_source, "metrics": metrics, "runtime": runtime,
                    "weights_sha256": report["weights_sha256"], "scores_sha256": report["scores_sha256"],
                    "report_sha256": runner.digest(report_path)}
                if arm == "vlad-adapter":
                    item["last_correction_weight_norm"] = last["model"]["correction.weight"].norm().item()
                stages.append(item)
                print(f"Verified {name} / {arm}: trained {last['epoch']}, selected {selected}", flush=True)
        result = {"identity": run_id, "checked_on": "2026-11-14", "checked_on_cpu": True,
            "source_and_code_hashes_verified": True, "all_six_reports_reproduced_exactly": True,
            "initial_checkpoint_preservation_verified": True, "development_matches": 6, "goal_support": 16,
            "seed": plan["budget"]["seed"], "charged_seconds": ledger["charged_seconds"],
            "stages": stages, "test_used": False, "verifier_sha256": runner.digest(root / "scripts/verify_sai_goal_vlad.py")}
        runner.atomic_json(work / "verification.json", result)
        print(f"Verified all six H02 stages: {work / 'verification.json'}", flush=True)


if __name__ == "__main__":
    main()
