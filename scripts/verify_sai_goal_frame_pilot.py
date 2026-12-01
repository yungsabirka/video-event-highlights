"""Audit H07 paired caches, selected checkpoints and window reports on CPU."""

from contextlib import ExitStack
from datetime import date
import math

import torch

import run_sai_goal_frame_pilot as experiment
from verify_sai_goal_context_loss import require


class Guard:
    def check(self, **kwargs):
        pass


def audit_cache(prepared, plan, run_id):
    data, audit = {}, {}
    for family, shape in (("resnet18", (32, 512)), ("x3d_s", (6, 2048)), ("slowfast_r50", (6, 2304))):
        data[family], audit[family] = {}, {}
        config = experiment.base.previous.matched.toml("resnet18-input.toml" if family == "resnet18" else "video-extractors.toml")
        flank = 8 if family == "resnet18" else 1
        for split in experiment.preparation.SPLITS:
            records = plan["samples"][split]
            folder = experiment.WORK / "cache" / family / split
            require({p.name for p in folder.iterdir()} == {f"{i:05d}.pt" for i in range(len(records))},
                    "Missing or unexpected H07 paired cache rows")
            cache_id = experiment.audio.baseline.extractors.identity([run_id, family, split])
            features = {arm: [] for arm in experiment.ARMS}
            masks, hashes, warnings = [], {}, []
            masked_tokens, boundaries = 0, 0
            timings = {"decode_seconds": 0., "crop_seconds": 0., "full_frame_seconds": 0.}
            for index, record in enumerate(records):
                row = record["window"]
                path = folder / f"{index:05d}.pt"
                saved = experiment.runner.load_tensor(path)
                require(saved["identity"] == cache_id and saved["index"] == index
                        and saved["row_key"] == list(experiment.previous.preparation.key(row)), "H07 cache row changed")
                require(set(saved["features"]) == set(experiment.ARMS), "H07 paired spatial data incomplete")
                mask = saved["padded"]
                require(mask.shape == (shape[0],) and mask.dtype == torch.bool and not mask[flank:-flank].any(),
                        "Invalid H07 shared mask or masked central features")
                require((prepared[0]["dataset"] / row["video_path"]).stat().st_mtime_ns == row["source_mtime_ns"],
                        "H07 source video changed")
                for arm in experiment.ARMS:
                    value = saved["features"][arm]
                    require(value.shape == shape and value.dtype == torch.float32 and torch.isfinite(value).all()
                            and not value[mask].count_nonzero(), "Invalid H07 embedding")
                    features[arm].append(value)
                left, _, right = experiment.cache.windows_for(row, family, config)
                for start, interval in ((0, left), (shape[0] - flank, right)):
                    missing = mask[start:start + flank]
                    require(bool(missing.all()) or not bool(missing.any()), "Partially masked H07 flank")
                    matching = [w for w in saved["unavailable_flanks"] if interval is not None
                                and (w["start_ms"], w["end_ms"]) == interval]
                    if interval is None:
                        require(bool(missing.all()), "Boundary flank not masked")
                        boundaries += 1
                    elif matching:
                        require(len(matching) == 1 and matching[0]["reason"] == "No frame within requested timestamp tolerance"
                                and bool(missing.all()), "Invalid H07 gap warning")
                    else:
                        require(not bool(missing.any()), "H07 flank masked without recorded gap")
                require(all((w["start_ms"], w["end_ms"]) in (left, right) for w in saved["unavailable_flanks"]),
                        "H07 unknown gap warning")
                if saved["unavailable_flanks"]:
                    warnings.append({"index": index, "warnings": saved["unavailable_flanks"]})
                require(set(saved["timing"]) == set(timings), "H07 timer fields changed")
                for key in timings:
                    value = saved["timing"][key]
                    require(math.isfinite(value) and value >= 0, "Invalid H07 timer")
                    timings[key] += value
                masked_tokens += int(mask.sum())
                masks.append(mask)
                hashes[path.relative_to(experiment.ROOT).as_posix()] = experiment.runner.digest(path)
            labels = torch.tensor([[record["target"]] for record in records], dtype=torch.float32)
            data[family][split] = {arm: (torch.stack(values), torch.stack(masks), labels) for arm, values in features.items()}
            audit[family][split] = {"paired_rows": len(records), "bytes": sum(p.stat().st_size for p in folder.iterdir()),
                "masked_tokens": masked_tokens, "boundary_flanks": boundaries, "unavailable_flanks": warnings,
                "timing": timings, "row_sha256": hashes}
            print(f"Verified H07 paired cache: {family} / {split}, {len(records)} rows", flush=True)
    return data, audit


def main():
    root, work, runner = experiment.ROOT, experiment.WORK, experiment.runner
    runner.torch = torch
    torch.set_num_threads(2)
    with ExitStack() as locks:
        for folder in (root / "runs/sai-goal-test", experiment.base.previous.matched.WORK,
            experiment.previous.previous.context32.WORK, experiment.base.previous.cache_source.WORK,
            experiment.base.previous.WORK, experiment.base.WORK, experiment.previous.previous.WORK,
            experiment.previous.WORK, work):
            locks.enter_context(runner.locked_session(folder, False))
        prepared, plan = experiment.preparation.prepare()
        require(plan == runner.read_json(work / "plan.json"), "H07 frozen protocol changed")
        require(all(runner.digest(root / p) == sha for p, sha in plan["provenance"].items()), "H07 dependencies changed")
        run_id = experiment.audio.baseline.extractors.identity(plan)
        summary = runner.read_json(work / "summary.json")
        require(summary["identity"] == run_id and summary["all_stages_complete"]
                and summary["selected_window_pilot_only"] and not summary["full_development_evaluation_complete"]
                and summary["test_used"] is False
                and set(summary["completed"]) == {f"{n}-{a}" for n in experiment.MODELS for a in experiment.ARMS},
                "H07 pilot is incomplete or has incompatible scope")
        data, caches = audit_cache(prepared, plan, run_id)
        ledger = runner.read_json(work / "budget-ledger.json")
        cache_bytes = sum(item["bytes"] for family in caches.values() for item in family.values())
        require(ledger["budget_sha256"] == runner.digest(experiment.BUDGET)
                and 0 < ledger["charged_seconds"] <= plan["budget"]["runtime_cap_seconds"]
                and cache_bytes <= plan["budget"]["cache_cap_bytes"], "H07 budget changed or exceeded")
        stages = {}
        for name in experiment.MODELS:
            family = experiment.previous.previous.context32.family_for(name)
            for arm in experiment.ARMS:
                key = f"{name}-{arm}"
                folder = work / name / arm
                report = runner.read_json(folder / "comparison.json")
                reference = summary["completed"][key]
                stage_id = experiment.audio.baseline.extractors.identity([run_id, name, arm])
                require(root / reference["report"] == folder / "comparison.json"
                        and runner.digest(folder / "comparison.json") == reference["sha256"], "H07 report hash changed")
                best, last, saved = (runner.load_tensor(folder / f) for f in ("best.pt", "last.pt", "scores.pt"))
                require(all(item["identity"] == stage_id for item in (report, best, last, saved)), "H07 stage changed identity")
                require(report["weights_sha256"] == runner.digest(folder / "best.pt")
                        and report["scores_sha256"] == runner.digest(folder / "scores.pt"), "H07 weights or scores changed")
                experiment.seed_everything(plan["budget"]["seed"])
                model = experiment.base.make_head(name).cpu()
                require(experiment.base.state_digest(model) == plan["initial_state_sha256"][name]
                        == last["initial_state_sha256"], "H07 initial states differ")
                model.load_state_dict(best["model"], strict=True)
                require(all(torch.isfinite(v).all() for v in best["model"].values()), "Nonfinite H07 weights")
                losses = [last["initial_validation_bce"], *[h["calibration_bce"] for h in last["history"]]]
                require(len(last["history"]) == last["epoch"] and 0 < last["epoch"] <= plan["budget"]["max_epochs"]
                        and all(math.isfinite(v) for v in losses), "Invalid H07 history")
                selected = min(range(len(losses)), key=losses.__getitem__)
                require(selected == best["epoch"] == last["best_epoch"] == report["best_epoch"]
                        and losses[selected] == last["best_loss"]
                        and all(torch.equal(v, last["best"][k]) for k, v in best["model"].items()), "H07 best weights not selected by calibration")
                require(last["epoch"] == plan["budget"]["max_epochs"]
                        or last["epoch"] - selected >= plan["budget"]["patience"], "H07 fit is unfinished")
                differences = {}
                for split in ("calibration", "assessment"):
                    values = saved[split]
                    source = data[family][split][arm]
                    require(values.shape == source[2].shape and values.dtype == torch.float32
                            and torch.isfinite(values).all() and ((values >= 0) & (values <= 1)).all(), "Invalid H07 probabilities")
                    bce, predicted = experiment.base.predict(model, source, plan["budget"]["head_batch_size"], Guard())
                    torch.testing.assert_close(predicted, values, atol=2e-6, rtol=1e-5)
                    differences[split] = float((predicted - values).abs().max())
                    if split == "calibration":
                        require(abs(bce - last["best_loss"]) <= 2e-6, "H07 selected calibration BCE did not reproduce on CPU")
                result = experiment.evaluate(data[family]["calibration"][arm][2], saved["calibration"],
                    data[family]["assessment"][arm][2], saved["assessment"], plan["samples"]["assessment"])
                require(result == report["results"] == reference["results"], "H07 window report did not reproduce exactly")
                require(report["runtime"] == runner.read_json(folder / "runtime.json")
                        and report["runtime"]["identity"] == stage_id, "H07 runtime changed")
                stages[key] = {"name": name, "arm": arm, "epochs_trained": last["epoch"], "best_epoch": selected,
                    "selected_calibration_bce": last["best_loss"], "cpu_max_probability_differences": differences,
                    "assessment_bce": result["assessment_bce"], "calibration_threshold": result["calibration_selected_threshold"],
                    "metrics": result["assessment"]["per_class"]["Goal"],
                    "fixed_0_5_metrics": result["assessment_fixed_0_5"]["per_class"]["Goal"],
                    "per_match": result["per_match"], "runtime": report["runtime"],
                    "weights_sha256": report["weights_sha256"], "scores_sha256": report["scores_sha256"],
                    "report_sha256": runner.digest(folder / "comparison.json")}
                print(f"Verified H07 {key}: selected {selected}/{last['epoch']} epochs; window AP {stages[key]['metrics']['ap']:.6f}", flush=True)
        runner.atomic_json(work / "verification.json", {"identity": run_id, "checked_on": date.today().isoformat(),
            "checked_on_cpu": True, "all_eight_window_reports_reproduced_exactly": True,
            "all_selected_head_probabilities_reproduced_on_cpu": True,
            "cpu_probability_tolerance": {"atol": 2e-6, "rtol": 1e-5},
            "source_and_code_hashes_verified": True, "paired_initial_states_and_best_epochs_verified": True,
            "feature_caches": caches, "cache_bytes": cache_bytes, "stages": stages,
            "charged_seconds": ledger["charged_seconds"], "support": plan["support"],
            "full_development_evaluation_complete": False, "selected_window_metrics_only": True,
            "test_used": False, "confirmation_panel_used": False,
            "verifier_sha256": runner.digest(root / "scripts/verify_sai_goal_frame_pilot.py")})
        print(f"All eight H07 pilot reports verified: {work / 'verification.json'}", flush=True)


if __name__ == "__main__":
    main()
