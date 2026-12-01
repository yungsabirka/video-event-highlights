"""Audit H08 ResNet banks and reproduce saved full-match reports on CPU only."""
from contextlib import ExitStack
import math

import torch

import run_sai_backbone_full as experiment


def metric(counts, ap=None):
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
    return {**counts, "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.,
        "precision": tp / (tp + fp) if tp + fp else 0., "recall": tp / (tp + fn),
        "fp_per_match": fp / 6, "local_tight_ap": ap}


class Guard:
    def check(self, **kwargs):
        pass


def main():
    root, work, r, cache = experiment.ROOT, experiment.WORK, experiment.runner, experiment.cache
    r.torch = torch
    torch.set_num_threads(1)
    with ExitStack() as locks:
        for folder in (root / "runs/sai-goal-test", experiment.pilot.WORK, work):
            locks.enter_context(r.locked_session(folder, False))
        prepared, current = experiment.prepare()
        plan = r.read_json(work / "plan.json")
        assert current == plan
        assert all(r.digest(root / path) == digest for path, digest in plan["provenance"].items())
        run_id = experiment.pilot.identity(plan)
        report = r.read_json(work / "comparison.json")
        assert report["identity"] == run_id and report["sources"] == plan["sources"]
        assert not report["new_training"] and not report["test_used"] and not report["confirmation_panel_used"]
        assert r.read_json(work / "session-status.json") == {"identity": run_id, "status": "complete"}
        preparation = r.read_json(work / "preparation-verification.json")
        assert preparation["protocol_sha256"] == r.digest(work / "plan.json")
        parity = r.read_json(work / "parity.json")
        assert report["parity_sha256"] == r.digest(work / "parity.json")
        assert parity["identity"] == run_id and parity["passed"] and parity["tolerances"] == plan["parity"]
        first = plan["validation_rows"]["calibration"][plan["half_order"]["calibration"][0]]
        assert [case["window_index"] for case in parity["cases"]] == [0, len(first) // 2, len(first) - 1]
        for case in parity["cases"]:
            assert set(case["errors"]) == set(experiment.ARMS)
            for errors in case["errors"].values():
                assert all(math.isfinite(x) and x >= 0 for x in errors.values())
                assert errors["probability_max_abs"] <= plan["parity"]["score_atol"] + plan["parity"]["score_rtol"]
        heads = {}
        for arm in experiment.ARMS:
            source = plan["sources"][arm]
            assert r.digest(root / source["path"]) == source["sha256"]
            saved = r.load_tensor(root / source["path"])
            assert saved["identity"] == source["identity"] and saved["epoch"] == source["epoch"]
            head = experiment.pilot.metrics.base.make_head("resnet-pooling").cpu().eval().requires_grad_(False)
            head.load_state_dict(saved["weights"]["head"], strict=True)
            assert experiment.pilot.metrics.base.state_digest(head) == preparation["head_state_sha256"][arm]
            heads[arm] = (None, head)
        matrices, score_files, half_audits, file_hashes = {}, [], {}, {}
        expected_files = set()
        for split in ("calibration", "assessment"):
            order = plan["half_order"][split]
            assert len(order) == len(set(order)) and set(order) == set(plan["validation_rows"][split])
            accumulated = {arm: [] for arm in experiment.ARMS}
            half_audits[split] = []
            for i, video in enumerate(order):
                rows = plan["validation_rows"][split][video]
                cache.layout_source.check_source(prepared[0]["dataset"], rows[0])
                keys, indices = cache.layout(rows, plan["input_config"])
                usable = torch.zeros(len(keys) + 1, dtype=torch.bool)
                banks = {arm: torch.zeros(len(keys) + 1, 512) for arm in experiment.ARMS}
                size = plan["budget"]["bank_chunk_size"]
                cache_id = experiment.pilot.identity([run_id, split, video])
                manifests, unavailable, extraction_seconds = [], 0, 0.
                for offset in range(0, len(keys), size):
                    path = work / "cache/banks" / split / f"half-{i:02d}" / f"{offset:06d}.pt"
                    expected_files.add(path.resolve())
                    saved = r.load_tensor(path)
                    current_keys = keys[offset:offset + size]
                    cache.validate_chunk(saved, cache_id, offset, current_keys)
                    assert math.isfinite(saved["extraction_seconds"]) and saved["extraction_seconds"] >= 0
                    missing = (~saved["usable"]).nonzero().flatten().tolist()
                    assert [failure["index"] for failure in saved["failures"]] == missing
                    assert all(failure["key"] == current_keys[failure["index"]]
                        and failure["error"] == "No frame within requested timestamp tolerance" for failure in saved["failures"])
                    for arm in experiment.ARMS:
                        banks[arm][offset + 1:offset + 1 + len(current_keys)] = saved["features"][arm]
                    usable[offset + 1:offset + 1 + len(current_keys)] = saved["usable"]
                    digest = r.digest(path)
                    file_hashes[path.relative_to(root).as_posix()] = digest
                    manifests.append({"path": path.relative_to(root).as_posix(), "sha256": digest, "unavailable_frames": len(missing)})
                    unavailable += len(missing)
                    extraction_seconds += saved["extraction_seconds"]
                mask = cache.window_masks(usable, indices)
                assert not mask[:, 8:24].any()
                score_path = work / "cache/scores" / split / f"half-{i:02d}.pt"
                expected_files.add(score_path.resolve())
                saved_scores = r.load_tensor(score_path)
                experiment.validate_scores(saved_scores, run_id, split, i, rows)
                assert saved_scores["banks"] == manifests
                cpu_logits = cache.predict_banks(heads, banks, indices, mask, plan["budget"]["head_batch_size"], Guard())
                errors = {}
                for arm in experiment.ARMS:
                    original = saved_scores["logits"][arm]
                    torch.testing.assert_close(cpu_logits[arm], original, rtol=1e-5, atol=1e-5)
                    torch.testing.assert_close(cpu_logits[arm].sigmoid(), original.sigmoid(), rtol=1e-5, atol=1e-6)
                    errors[arm] = {"logit_max_abs": float((cpu_logits[arm] - original).abs().max()),
                        "probability_max_abs": float((cpu_logits[arm].sigmoid() - original.sigmoid()).abs().max())}
                    accumulated[arm].append(original)
                digest = r.digest(score_path)
                score_files.append({"path": score_path.relative_to(root).as_posix(), "sha256": digest})
                file_hashes[score_path.relative_to(root).as_posix()] = digest
                half_audits[split].append({"video": video, "windows": len(rows), "unique_frames": len(keys),
                    "unavailable_frames": unavailable, "bank_chunks": len(manifests),
                    "extraction_seconds": extraction_seconds, "cpu_head_reproduction": errors})
                print(f"Verified H08 {split} half {i + 1}/{len(order)}", flush=True)
            matrices[split] = {arm: torch.cat(parts) for arm, parts in accumulated.items()}
            assert sum(item["unique_frames"] for item in half_audits[split]) == plan["support"][split]["unique_frames"]
            assert sum(item["windows"] for item in half_audits[split]) == plan["support"][split]["windows"]
        assert score_files == report["score_files"]
        assert {path.resolve() for path in (work / "cache").rglob("*") if path.is_file()} == expected_files
        sound = r.load_tensor(experiment.audio.WORK / "assessment-scores.pt")
        sound_report = r.read_json(experiment.audio.WORK / "comparison.json")
        assert sound["identity"] == sound_report["identity"] and sound["scores"].shape == (33107, 1)
        assert torch.isfinite(sound["scores"]).all() and sound["usable"].shape == (33107,)
        reproduced = experiment.evaluate(plan, matrices, sound)
        assert reproduced == report["results"]
        summary = {}
        for arm, result in reproduced.items():
            summary[arm] = {"lomo": {mode: {policy: metric(counts, value["local_tight_ap"])
                for policy, counts in value["totals"].items()} for mode, value in result["lomo"].items()},
                "calibration_transfer": {policy: {"threshold": value["threshold"], **metric(value["counts"], value["summary"]["local_tight_average_map"])}
                    for policy, value in result["calibration_transfer"].items()}}
            for value in result["calibration_transfer"].values():
                assert value["counts"] == {key: value["summary"]["classes"]["Goal"][key] for key in ("tp", "fp", "fn")}
        # The historical source has a different head-training history: context only, not the paired control.
        historical_path = root / "runs/sai-goal-context-loss/resnet-pooling/binary-control/comparison.json"
        historical = r.read_json(historical_path)
        historical_verified = r.read_json(root / "runs/sai-goal-context-loss/verification.json")
        assert r.digest(historical_path) == historical_verified["stages"]["resnet-pooling-binary-control"]["report_sha256"]
        historical_metrics = {mode: metric(value["totals"]["max_1_fp_per_match"], value["local_tight_ap"])
            for mode, value in historical["results"].items()}
        ledger, runtime = r.read_json(work / "budget-ledger.json"), r.read_json(work / "runtime.json")
        assert ledger["budget_sha256"] == r.digest(experiment.BUDGET)
        assert 0 < ledger["charged_seconds"] < plan["budget"]["runtime_cap_seconds"]
        assert runtime["identity"] == run_id and 0 < runtime["active_seconds"] <= ledger["charged_seconds"]
        assert 0 < runtime["peak_cuda_allocated_bytes"] <= runtime["peak_cuda_reserved_bytes"]
        cache_bytes = sum(path.stat().st_size for path in (work / "cache").rglob("*") if path.is_file())
        assert cache_bytes <= plan["budget"]["cache_cap_bytes"]
        verification = {"date": "2026-11-17", "identity": run_id, "protocol_sha256": r.digest(work / "plan.json"),
            "verifier_sha256": r.digest(root / "scripts/verify_sai_backbone_full.py"),
            "comparison_sha256": r.digest(work / "comparison.json"), "source_hashes_verified": True,
            "all_event_reports_reproduced_exactly": True, "all_sixteen_half_heads_reproduced_on_cpu": True,
            "head_reproduction_tolerances": {"logit_rtol": 1e-5, "logit_atol": 1e-5, "probability_rtol": 1e-5, "probability_atol": 1e-6},
            "halves": half_audits, "file_sha256": file_hashes, "metrics": summary,
            "historical_h04_reference": {"report_sha256": r.digest(historical_path), "metrics": historical_metrics},
            "runtime": runtime, "charged_seconds": ledger["charged_seconds"], "cache_bytes": cache_bytes,
            "parity_sha256": r.digest(work / "parity.json"), "new_training": False,
            "video_forward_rerun": False, "gpu_work_started_by_verifier": False,
            "test_used": False, "confirmation_panel_used": False,
            "decision": "Modest paired ResNet improvement; fusion ties historical H04 F1 with slightly lower AP; keep optional adapted candidate, no universal replacement. H08 bounded investigation complete; next H09. SlowFast remains mixed at pilot scale, full adaptation evaluation not performed."}
        r.atomic_json(work / "verification.json", verification)
        registry_path = root / "experiments/quality-cycle/registry.json"
        registry = r.read_json(registry_path)
        entry = next(item for item in registry["hypotheses"] if item["code"] == "H08")
        entry.update(status="complete", phase="bounded_adaptation_investigation_complete", metrics=summary,
            conclusion=verification["decision"], next_phase="H09 postprocessing on existing development scores; no new training or test")
        entry["full_development"].update(gpu_started=True, actual_results_available=True, real_video_cuda_parity_pending=False,
            verification="runs/sai-backbone-full/verification.json", verification_sha256=r.digest(work / "verification.json"),
            charged_seconds=ledger["charged_seconds"], cache_bytes=cache_bytes, metrics=summary)
        registry.update(next_action="Prepare H09/SAI-49 postprocessing ablation on frozen development scores, retaining controls and closed test", next_manual_command=None)
        r.atomic_json(registry_path, registry)
        print({"metrics": summary, "charged_seconds": ledger["charged_seconds"], "cache_mib": cache_bytes / 2**20})


if __name__ == "__main__":
    main()
