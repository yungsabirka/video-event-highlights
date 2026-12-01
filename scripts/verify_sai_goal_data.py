"""Reproduce completed H06 reports and audit train mining/caches on CPU only."""

from contextlib import ExitStack
from datetime import date
import math

import torch

import run_sai_goal_data as experiment
from verify_sai_goal_context_loss import metrics, require


class NoWork:
    def check(self, **kwargs):
        raise AssertionError("Verification must not start extraction, inference or training")


def audit_cache(prepared, labels, plan, run_id):
    results = {}
    rows = plan["samples"]["extra4096"]
    for family, shape in (("resnet18", (32, 512)), ("x3d_s", (6, 2048)), ("slowfast_r50", (6, 2304))):
        folder = experiment.WORK / "cache" / family
        expected_files = {f"{i:05d}.pt" for i in range(len(rows))}
        require({p.name for p in folder.iterdir()} == expected_files, "Missing or unexpected H06 cache rows")
        cache_id = experiment.audio.baseline.extractors.identity([run_id, family, "extra32"])
        invalid_tokens, unavailable, boundary_flanks = 0, [], 0
        config = experiment.base.previous.matched.toml("resnet18-input.toml" if family == "resnet18" else "video-extractors.toml")
        flank = 8 if family == "resnet18" else 1
        hashes = {}
        for index, row in enumerate(rows):
            path = folder / f"{index:05d}.pt"
            saved = experiment.runner.load_tensor(path)
            features, mask = saved["features"], saved["padded"]
            require(saved["identity"] == cache_id and saved["index"] == index
                    and saved["row_key"] == list(experiment.preparation.key(row)), "H06 cache row identity changed")
            require(features.shape == shape and features.dtype == torch.float32 and torch.isfinite(features).all()
                    and mask.shape == (shape[0],) and mask.dtype == torch.bool, "Invalid H06 cached features")
            require(not mask[flank:-flank].any(), "Unexpected padding in full central train window")
            require(not features[mask].count_nonzero(), "Masked H06 features are not zero")
            require((prepared[0]["dataset"] / row["video_path"]).stat().st_mtime_ns == row["source_mtime_ns"],
                    "H06 source video changed")
            left, _, right = experiment.cache.windows_for(row, family, config)
            warnings = saved["unavailable_flanks"]
            for start, interval in ((0, left), (shape[0] - flank, right)):
                actual_mask = mask[start:start + flank]
                require(bool(actual_mask.all()) or not bool(actual_mask.any()), "Partially masked H06 flank")
                matching = [w for w in warnings if interval is not None
                            and (w["start_ms"], w["end_ms"]) == interval]
                if interval is None:
                    require(bool(actual_mask.all()), "Out-of-bounds flank is not masked")
                    boundary_flanks += 1
                elif matching:
                    require(len(matching) == 1 and matching[0]["reason"] == "No frame within requested timestamp tolerance"
                            and bool(actual_mask.all()), "Invalid H06 gap warning")
                else:
                    require(not bool(actual_mask.any()), "In-bounds flank masked without a recorded gap")
            require(all((w["start_ms"], w["end_ms"]) in (left, right) for w in warnings), "Unknown flank warning")
            invalid_tokens += int(mask.sum())
            if warnings:
                unavailable.append({"extra_index": index, "warnings": warnings})
            hashes[path.relative_to(experiment.ROOT).as_posix()] = experiment.runner.digest(path)
            if (index + 1) % 1024 == 0:
                print(f"Verified H06 {family} cache {index + 1}/{len(rows)}", flush=True)
        results[family] = {"rows": len(rows), "bytes": sum(p.stat().st_size for p in folder.iterdir()),
            "masked_tokens": invalid_tokens, "boundary_flanks": boundary_flanks,
            "unavailable_flank_rows": unavailable, "row_sha256": hashes}
    return results


def main():
    root, work, runner = experiment.ROOT, experiment.WORK, experiment.runner
    runner.torch = torch
    torch.set_num_threads(2)
    with ExitStack() as locks:
        for folder in (root / "runs/sai-goal-test", experiment.base.previous.matched.WORK,
            experiment.previous.context32.WORK, experiment.base.previous.cache_source.WORK,
            experiment.base.previous.WORK, experiment.base.WORK, experiment.previous.WORK, work):
            locks.enter_context(runner.locked_session(folder, False))
        prepared, sound, events, labels, plan = experiment.preparation.prepare()
        require(plan == runner.read_json(work / "plan.json"), "H06 frozen protocol changed")
        require(all(runner.digest(root / path) == value for path, value in plan["provenance"].items()),
                "H06 pinned source or metadata changed")
        run_id = experiment.audio.baseline.extractors.identity(plan)
        summary = runner.read_json(work / "summary.json")
        expected = {f"{name}-{arm}" for name in experiment.MODELS for arm in experiment.ARMS}
        require(summary["identity"] == run_id and summary["all_stages_complete"]
                and set(summary["completed"]) == expected and summary["new_training_count"] == 8
                and summary["reused_control_count"] == 4 and summary["test_used"] is False, "H06 is incomplete")
        mining = experiment.ensure_mining(prepared, events, labels, plan, NoWork(), run_id)
        require(len(mining["pairs"]) == plan["budget"]["hard_negatives"] == 256, "H06 replacement count changed")
        cache = audit_cache(prepared, labels, plan, run_id)
        cache_bytes = sum(item["bytes"] for item in cache.values())
        require(cache_bytes <= plan["budget"]["cache_cap_bytes"], "H06 cache exceeds approved budget")
        ledger = runner.read_json(work / "budget-ledger.json")
        require(ledger["budget_sha256"] == runner.digest(experiment.BUDGET)
                and 0 < ledger["charged_seconds"] <= plan["budget"]["runtime_cap_seconds"], "H06 time budget changed")
        stages = {}
        for name in experiment.MODELS:
            for arm in experiment.ARMS:
                key = f"{name}-{arm}"
                folder = work / name / arm
                reference = summary["completed"][key]
                report_path = folder / "comparison.json"
                report = runner.read_json(report_path)
                require(root / reference["report"] == report_path and runner.digest(report_path) == reference["sha256"],
                        "H06 report hash changed")
                if arm == "base4096":
                    source = root / plan["controls"][name]["folder"]
                    control = runner.read_json(source / "comparison.json")
                    stage_id = experiment.audio.baseline.extractors.identity([run_id, name, arm])
                    require(report["reused_control"] is True and reference["reused_control"] is True
                            and report["results"] == control["results"] and report["source"] == plan["controls"][name]
                            and report["best_epoch"] == control["best_epoch"]
                            and report["historical_runtime"] == control["runtime"], "H06 reused control changed")
                    scores = runner.load_tensor(source / "assessment-scores.pt")["scores"]
                    epochs = None
                else:
                    stage_id = experiment.audio.baseline.extractors.identity([run_id, name, arm, runner.digest(work / "mining-plan.json")])
                    best, last, saved = (runner.load_tensor(folder / f) for f in ("best.pt", "last.pt", "assessment-scores.pt"))
                    require(all(item["identity"] == stage_id for item in (best, last, saved)), "H06 stage identity changed")
                    require(report["weights_sha256"] == runner.digest(folder / "best.pt")
                            and report["scores_sha256"] == runner.digest(folder / "assessment-scores.pt")
                            and report["mining_sha256"] == runner.digest(work / "mining-plan.json"), "H06 weights/scores/mining changed")
                    experiment.seed_everything(plan["budget"]["seed"])
                    model = experiment.base.make_head(name).cpu()
                    require(experiment.base.state_digest(model) == last["initial_state_sha256"]
                            == plan["initial_state_sha256"][name], "H06 fresh initialization changed")
                    model.load_state_dict(best["model"], strict=True)
                    require(all(torch.isfinite(v).all() for v in best["model"].values()), "Nonfinite H06 weights")
                    losses = [last["initial_validation_bce"], *[h["calibration_bce"] for h in last["history"]]]
                    require(len(last["history"]) == last["epoch"] and 0 < last["epoch"] <= plan["budget"]["max_epochs"]
                            and all(math.isfinite(v) for v in losses), "Invalid H06 training history")
                    selected = min(range(len(losses)), key=losses.__getitem__)
                    require(selected == last["best_epoch"] == best["epoch"] == report["best_epoch"]
                            and losses[selected] == last["best_loss"]
                            and all(torch.equal(v, last["best"][k]) for k, v in best["model"].items()), "H06 selected weights changed")
                    require(report["support"] == (plan["support"]["expanded8192"] if arm == "expanded8192" else mining["after"]),
                            "H06 train support changed")
                    require(report["runtime"] == runner.read_json(folder / "runtime.json")
                            and report["runtime"]["identity"] == stage_id and not report["reused_control"], "H06 runtime changed")
                    scores, epochs = saved["scores"], last["epoch"]
                    del model, best, last
                require(report["identity"] == stage_id, "H06 report identity changed")
                require(scores.shape == sound["scores"].shape and torch.isfinite(scores).all()
                        and ((scores >= 0) & (scores <= 1)).all(), "Invalid H06 probabilities")
                results = experiment.audio.compare(prepared[0], scores.double().numpy(), sound["scores"].numpy(),
                                                    sound["usable"].numpy()[:, None])
                require(results == report["results"] == reference["results"], "H06 event report did not reproduce")
                stages[key] = {"name": name, "arm": arm, "reused_control": report["reused_control"],
                    "epochs_trained": epochs, "best_epoch": report["best_epoch"], "metrics": metrics(results),
                    "runtime": report["runtime"], "report_sha256": runner.digest(report_path)}
                print(f"Verified H06 {key}: selected epoch {report['best_epoch']}", flush=True)
        mining_runtime = runner.read_json(work / "mining-runtime.json")
        require(mining_runtime["identity"] == run_id, "H06 mining runtime changed")
        runner.atomic_json(work / "verification.json", {"identity": run_id, "checked_on": date.today().isoformat(),
            "checked_on_cpu": True, "all_twelve_event_reports_reproduced_exactly": True,
            "all_eight_initializations_and_best_epoch_selection_verified": True,
            "mining_reproduced_exactly_without_inference": True, "train_support": plan["support"],
            "hard4096_support": mining["after"], "source_and_code_hashes_verified": True,
            "charged_seconds": ledger["charged_seconds"], "mining_runtime": mining_runtime, "cache_bytes": cache_bytes,
            "feature_caches": cache, "stages": stages, "development_matches": 6, "goal_support": 16,
            "seed": plan["budget"]["seed"], "test_used": False, "confirmation_panel_used": False,
            "replay_status": mining["replay_status"], "verifier_sha256": runner.digest(root / "scripts/verify_sai_goal_data.py")})
        print(f"All twelve H06 reports verified: {work / 'verification.json'}", flush=True)


if __name__ == "__main__":
    main()
