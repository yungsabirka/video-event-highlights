"""Audit completed full H07, including budget-extension identities, on CPU."""
from contextlib import ExitStack
import math
import torch

import run_sai_goal_frame_full as experiment
from verify_sai_goal_context_loss import require, metrics


def audit_features(prepared, plan, run_id):
    cache, runner, root, work = experiment.cache, experiment.runner, experiment.ROOT, experiment.WORK
    hashes, banks, train = {}, {}, {}
    for family in ("resnet18", "slowfast_r50"):
        count, flank = (32, 8) if family == "resnet18" else (6, 1)
        dim = cache.DIMENSIONS[family]
        expected_files = set()
        for i, row in enumerate(plan["train_rows"]):
            cache.check_source(prepared[0]["dataset"], row)
            reuse = plan["pilot_train_reuse"][family].get(str(i))
            if reuse:
                path = root / reuse["path"]
                require(runner.digest(path) == reuse["sha256"], "Pilot train SHA changed")
                saved = runner.load_tensor(path)
                require(saved["identity"] == reuse["identity"], "Pilot train identity changed")
                value = saved["features"]["full_frame"]
            else:
                path = work / "cache/train" / family / f"{i:05d}.pt"
                expected_files.add(path.name)
                saved = runner.load_tensor(path)
                require(saved["identity"] == experiment.audio.baseline.extractors.identity([run_id, family, "train"])
                        and saved["index"] == i, "Train cache identity changed")
                value = saved["features"]
                hashes[path.relative_to(root).as_posix()] = runner.digest(path)
            require(saved["row_key"] == list(experiment.pilot.previous.preparation.key(row)), "Train window changed")
            cache.valid_features(value, saved["padded"], count, dim)
            require(not saved["padded"][flank:-flank].any(), "Central train padding")
        require({p.name for p in (work / "cache/train" / family).iterdir()} == expected_files, "Unexpected train files")
        train[family] = {"rows": 4096, "pilot_reused": len(plan["pilot_train_reuse"][family]), "new_rows": len(expected_files)}
        print(f"Verified full H07 {family} train", flush=True)
        config, _ = cache.configs(family)
        banks[family] = {}
        for split, halves in plan["validation_rows"].items():
            missing, total = 0, 0
            for i, rows in enumerate(halves.values()):
                cache.check_source(prepared[0]["dataset"], rows[0])
                keys, indices = cache.layout(rows, family, config)
                available = torch.zeros(len(keys) + 1, dtype=torch.bool)
                identity = experiment.audio.baseline.extractors.identity([run_id, family, split, rows[0]["video_path"]])
                folder = work / "cache/banks" / family / split / f"half-{i:02d}"
                expected = set()
                size = plan["budget"]["bank_chunk_size"]
                for offset in range(0, len(keys), size):
                    path = folder / f"{offset:06d}.pt"
                    expected.add(path.name)
                    saved = runner.load_tensor(path)
                    current = keys[offset:offset + size]
                    serialized = [list(k) if isinstance(k, tuple) else k for k in current]
                    require(saved["identity"] == identity and saved["offset"] == offset and saved["keys"] == serialized,
                            "Bank token order or identity changed")
                    cache.valid_features(saved["features"], ~saved["usable"], len(current), dim)
                    available[offset + 1:offset + 1 + len(current)] = saved["usable"]
                    hashes[path.relative_to(root).as_posix()] = runner.digest(path)
                require({p.name for p in folder.iterdir()} == expected, "Missing or unexpected bank chunks")
                require(available[indices[:, flank:-flank]].all(), "Unusable central validation token")
                total += len(keys)
                missing += int((~available[1:]).sum())
            banks[family][split] = {"unique_tokens": total, "unavailable_tokens": missing, "halves": len(halves)}
            print(f"Verified full H07 {family} {split} banks", flush=True)
    return {"train": train, "banks": banks, "file_sha256": hashes,
            "cache_bytes": sum(p.stat().st_size for p in (work / "cache").rglob('*') if p.is_file())}


def main():
    runner, work, root = experiment.runner, experiment.WORK, experiment.ROOT
    runner.torch = torch
    torch.set_num_threads(2)
    base, previous = experiment.pilot.base, experiment.pilot.previous
    with ExitStack() as locks:
        for folder in (root / "runs/sai-goal-test", base.previous.matched.WORK, previous.previous.context32.WORK,
            base.previous.cache_source.WORK, base.previous.WORK, base.WORK, previous.previous.WORK,
            previous.WORK, experiment.pilot.WORK, work):
            locks.enter_context(runner.locked_session(folder, False))
        prepared, plan = experiment.preparation.prepare()
        require(plan == runner.read_json(work / "plan.json"), "Full H07 protocol changed")
        require(all(runner.digest(root / p) == sha for p, sha in plan["provenance"].items()), "Dependencies changed")
        run_id = experiment.execution_identity(plan)
        summary = runner.read_json(work / "summary.json")
        require(summary["identity"] == run_id and summary["all_stages_complete"]
                and summary["full_development_evaluation_complete"] and summary["test_used"] is False
                and summary["confirmation_panel_used"] is False
                and set(summary["completed"]) == {f"{n}-{a}" for n in experiment.MODELS for a in experiment.ARMS}, "Incomplete full H07")
        cache = audit_features(prepared, plan, run_id)
        ledger = runner.read_json(work / "budget-ledger.json")
        require(ledger["budget_sha256"] == runner.digest(experiment.BUDGET)
                and ledger["charged_seconds"] <= plan["budget"]["runtime_cap_seconds"]
                and cache["cache_bytes"] <= plan["budget"]["cache_cap_bytes"], "Budget mismatch")
        sound = runner.load_tensor(experiment.audio.WORK / "assessment-scores.pt")
        stages = {}
        for name in experiment.MODELS:
            for arm in experiment.ARMS:
                key = f"{name}-{arm}"
                folder = work / name / arm
                reference = summary["completed"][key]
                report = runner.read_json(folder / "comparison.json")
                stage_id = experiment.audio.baseline.extractors.identity([run_id, name, arm])
                require(report["identity"] == stage_id and runner.digest(folder / "comparison.json") == reference["sha256"], "Report changed")
                if arm == "crop":
                    source = root / plan["controls"][name]["folder"]
                    original = runner.read_json(source / "comparison.json")
                    require(report["source"] == plan["controls"][name] and report["results"] == original["results"]
                            and report["best_epoch"] == original["best_epoch"] and report["reused_control"], "Crop control changed")
                    scores = runner.load_tensor(source / "assessment-scores.pt")["scores"]
                    epochs = None
                else:
                    best, last, saved = (runner.load_tensor(folder / f) for f in ("best.pt", "last.pt", "assessment-scores.pt"))
                    require(all(item["identity"] == stage_id for item in (best, last, saved)), "Stage identity changed")
                    require(runner.digest(folder / "best.pt") == report["weights_sha256"]
                            and runner.digest(folder / "assessment-scores.pt") == report["scores_sha256"], "Weights or scores changed")
                    experiment.pilot.seed_everything(plan["budget"]["seed"])
                    model = base.make_head(name).cpu()
                    require(base.state_digest(model) == last["initial_state_sha256"] == plan["initial_state_sha256"][name], "Initialization changed")
                    model.load_state_dict(best["model"], strict=True)
                    losses = [last["initial_validation_bce"], *[h["calibration_bce"] for h in last["history"]]]
                    require(len(last["history"]) == last["epoch"] and all(math.isfinite(v) for v in losses), "Invalid history")
                    selected = min(range(len(losses)), key=losses.__getitem__)
                    require(selected == best["epoch"] == last["best_epoch"] == report["best_epoch"]
                            and losses[selected] == last["best_loss"] and all(torch.equal(v, last["best"][k])
                            and torch.isfinite(v).all() for k, v in best["model"].items()), "Selected checkpoint changed")
                    require(last["epoch"] == plan["budget"]["max_epochs"] or last["epoch"] - selected >= plan["budget"]["patience"], "Training unfinished")
                    parts = []
                    for i, rows in enumerate(plan["validation_rows"]["assessment"].values()):
                        part = runner.load_tensor(work / "cache/scores" / name / f"{i:02d}.pt")
                        require(part["identity"] == stage_id and part["half_index"] == i and part["video"] == rows[0]["video_path"]
                                and part["scores"].shape == (len(rows), 1), "Half scores changed")
                        parts.append(part["scores"])
                    require(torch.equal(torch.cat(parts), saved["scores"]), "Concatenated half scores differ")
                    scores, epochs = saved["scores"], last["epoch"]
                    require(report["runtime"] == runner.read_json(folder / "runtime.json"), "Runtime changed")
                require(scores.shape == sound["scores"].shape and torch.isfinite(scores).all()
                        and ((scores >= 0) & (scores <= 1)).all(), "Invalid probabilities")
                result = experiment.audio.compare(prepared[0], scores.double().numpy(), sound["scores"].numpy(), sound["usable"].numpy()[:, None])
                require(result == report["results"] == reference["results"], "Event report did not reproduce")
                stages[key] = {"name": name, "arm": arm, "metrics": metrics(result), "best_epoch": report["best_epoch"],
                    "epochs_trained": epochs, "runtime": report["runtime"], "report_sha256": runner.digest(folder / "comparison.json")}
                print(f"Verified full H07 {key}", flush=True)
        runner.atomic_json(work / "verification.json", {"checked_on": "2026-11-17", "identity": run_id,
            "protocol_sha256": runner.digest(work / "plan.json"), "all_four_event_reports_reproduced_exactly": True,
            "source_and_code_hashes_verified": True, "initial_states_and_checkpoint_selection_verified": True,
            "feature_cache_audit": cache, "stages": stages, "charged_seconds": ledger["charged_seconds"],
            "test_used": False, "confirmation_panel_used": False, "development_matches": 6, "goal_support": 16,
            "seed": plan["budget"]["seed"], "verifier_sha256": runner.digest(root / "scripts/verify_sai_goal_frame_full.py")})
        print("Full H07 verified", flush=True)


if __name__ == "__main__":
    main()
