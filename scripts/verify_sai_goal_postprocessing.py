"""Reproduce all H09 CPU ablations without overwriting the original case cache."""
from contextlib import ExitStack
import math
from unittest.mock import patch

import numpy as np
import torch

import run_sai_goal_postprocessing as experiment


class MemoryGuard:
    def check(self, **kwargs):
        pass
    def cache_write(self, path, value):
        # run_case computes fresh results; verification never publishes new case files.
        pass


def analyze(plan, cases):
    comparisons = {}
    for source in ["audio-only", *plan["sources"]]:
        controls = cases[f"{source}/control"]["results"]
        comparisons[source] = {}
        for variant in plan["budget"]["variants"]:
            result = cases[f"{source}/{variant}"]
            comparisons[source][variant] = {}
            for mode, values in result["results"].items():
                baseline = controls[mode]
                a, b = baseline["summary"][experiment.PRIMARY], values["summary"][experiment.PRIMARY]
                per_match = {match: {key: fold[experiment.PRIMARY][key] - baseline["folds"][match][experiment.PRIMARY][key]
                    for key in ("tp", "fp", "fn")} for match, fold in values["folds"].items()}
                comparisons[source][variant][mode] = {
                    "metrics": b, "local_tight_ap": values["local_tight_ap"],
                    "delta": {key: b[key] - a[key] for key in ("tp", "fp", "fn", "f1", "precision", "recall")},
                    "local_tight_ap_delta": values["local_tight_ap"] - baseline["local_tight_ap"],
                    "duplicate_fp": values["duplicate_fp"], "duplicate_fp_delta": values["duplicate_fp"] - baseline["duplicate_fp"],
                    "other_fp": values["other_fp"], "selected_pairs_within4s": values["close_selected_pairs"],
                    "case_seconds_both_modes": result["seconds"], "per_match_counts_delta": per_match}
    return comparisons


def main():
    root, work, runner = experiment.ROOT, experiment.WORK, experiment.runner
    runner.torch = torch
    torch.set_num_threads(1)
    with ExitStack() as locks:
        for folder in (root / "runs/sai-goal-test", experiment.audio.WORK, work):
            locks.enter_context(runner.locked_session(folder, False))
        plan = runner.read_json(work / "plan.json")
        assert experiment.prepare() == plan
        assert all(runner.digest(root / path) == digest for path, digest in plan["provenance"].items())
        preparation = runner.read_json(work / "preparation-verification.json")
        assert preparation["protocol_sha256"] == runner.digest(work / "plan.json")
        run_id = experiment.full.pilot.identity(plan)
        summary = runner.read_json(work / "summary.json")
        assert summary["identity"] == run_id and summary["all_cases_complete"]
        assert summary["completed_cases"] == summary["expected_cases"] == 63
        assert summary["variants_adopted"] == [] and not summary["test_used"] and not summary["confirmation_panel_used"]
        assert runner.read_json(work / "session-status.json") == {"identity": run_id, "status": "complete"}
        names, variants = ["audio-only", *plan["sources"]], plan["budget"]["variants"]
        expected_keys = {f"{name}/{variant}" for name in names for variant in variants}
        assert set(summary["cases"]) == expected_keys
        assert {path.resolve() for path in (work / "cache").rglob("*") if path.is_file()} == {
            (work / "cache/cases" / name / f"{variant}.pt").resolve() for name in names for variant in variants}
        sound = runner.load_tensor(experiment.audio.WORK / "assessment-scores.pt")
        assert sound["scores"].shape == (33107, 1) and torch.isfinite(sound["scores"]).all()
        assert sound["usable"].shape == (33107,) and sound["usable"].dtype == torch.bool
        all_cases, hashes = {}, {}
        virtual_work = work / "__verification_without_case_cache__"
        assert not virtual_work.exists()
        for variant in ["control", *[v for v in variants if v != "control"]]:
            for name in names:
                key = f"{name}/{variant}"
                original_path = work / "cache/cases" / name / f"{variant}.pt"
                original = runner.load_tensor(original_path)
                reference = summary["cases"][key]
                assert reference == {"path": original_path.relative_to(root).as_posix(), "sha256": runner.digest(original_path), **original}
                assert original["identity"] == experiment.full.pilot.identity([run_id, name, variant])
                assert original["source"] == name and original["variant"] == variant
                assert original["baseline_verified"] == (variant == "control")
                assert math.isfinite(original["seconds"]) and original["seconds"] > 0
                # A nonexistent alternate cache root forces actual recomputation from raw scores.
                with patch.object(experiment, "WORK", virtual_work):
                    fresh = experiment.run_case(plan, name, variant, sound, MemoryGuard(), run_id)
                assert not virtual_work.exists()
                assert fresh["results"] == original["results"]
                for mode, value in original["results"].items():
                    for policy, counts in value["totals"].items():
                        assert counts["tp"] + counts["fn"] == 16
                        assert all(isinstance(n, int) and n >= 0 for n in counts.values())
                        assert all(counts[k] == sum(fold[policy][k] for fold in value["folds"].values()) for k in counts)
                        expected_f1 = 2 * counts["tp"] / (2 * counts["tp"] + counts["fp"] + counts["fn"])
                        assert value["summary"][policy]["f1"] == expected_f1
                    assert value["duplicate_fp"] + value["other_fp"] == value["totals"][experiment.PRIMARY]["fp"]
                    for match, fold in value["folds"].items():
                        selected = fold["diagnostics"]["selected"]
                        true = [row["matched_annotation"] for row in selected if row["matched_annotation"] is not None]
                        assert len(true) == len(set(tuple(k) for k in true)) == fold[experiment.PRIMARY]["tp"]
                        assert len(selected) - len(true) == fold[experiment.PRIMARY]["fp"]
                        for row in selected:
                            assert row["score"] >= fold[experiment.PRIMARY]["threshold"]
                            assert plan["grouped"][row["video"]][0]["match_id"] == match
                            annotation = row["matched_annotation"]
                            if annotation is not None:
                                assert annotation[0] == row["video"]
                                assert abs(row["timestamp_ms"] - plan["truth"][annotation[0]][annotation[1]]) <= 2500
                    if name != "audio-only":
                        assert plan["primary_audio_weights"][name] == {
                            match: fold["audio_weight"] for match, fold in plan["sources"][name]["reference"]["video_plus_audio"]["folds"].items()}
                all_cases[key] = original
                hashes[original_path.relative_to(root).as_posix()] = runner.digest(original_path)
        ledger = runner.read_json(work / "budget-ledger.json")
        assert ledger["budget_sha256"] == runner.digest(experiment.BUDGET)
        assert 0 < ledger["charged_seconds"] <= plan["budget"]["runtime_cap_seconds"]
        assert sum(case["seconds"] for case in all_cases.values()) <= ledger["charged_seconds"]
        cache_bytes = sum(path.stat().st_size for path in (work / "cache").rglob("*") if path.is_file())
        assert cache_bytes <= plan["budget"]["cache_cap_bytes"]
        comparisons = analyze(plan, all_cases)
        analysis = {"date": "2026-11-17", "identity": run_id, "primary": experiment.PRIMARY,
            "comparisons": comparisons, "charged_seconds": ledger["charged_seconds"], "cache_bytes": cache_bytes,
            "candidate_rules": "Mode-specific descriptive candidates only; repeated development, no automatic adoption",
            "shortlist": [
                {"source": "pooling-h04", "variant": "smooth5", "modes": ["video_only", "video_plus_audio"]},
                {"source": "pooling-adapt", "variant": "smooth5", "modes": ["video_only"]},
                {"source": "transformer-hard", "variant": "no_smoothing", "modes": ["video_plus_audio"]},
                {"source": "x3d-context", "variant": "smooth5", "modes": ["video_only"]},
                {"source": "slowfast-context", "variant": "smooth5", "modes": ["video_only"]},
                {"source": "slowfast-full-frame", "variant": "smooth5", "modes": ["video_only", "video_plus_audio"]},
                {"source": "slowfast-expanded", "variant": "hard6s", "modes": ["video_plus_audio"]}],
            "mixed_examples": ["audio-only/smooth5: F1 higher, AP lower", "slowfast-context/no_smoothing: video F1 higher, AP lower",
                "pooling-adapt/smooth5: video improves, fusion loses a Goal", "linear_soft4s: mostly AP-only gains; some extra duplicate FPs and x3d-hard AP loss"],
            "variants_adopted": [], "test_used": False, "confirmation_panel_used": False}
        for candidate in analysis["shortlist"]:
            for mode in candidate["modes"]:
                result = comparisons[candidate["source"]][candidate["variant"]][mode]
                assert result["delta"]["f1"] >= 0 and result["local_tight_ap_delta"] >= 0
        runner.atomic_json(work / "analysis.json", analysis)
        verification = {"date": "2026-11-17", "identity": run_id, "protocol_sha256": runner.digest(work / "plan.json"),
            "verifier_sha256": runner.digest(root / "scripts/verify_sai_goal_postprocessing.py"),
            "summary_sha256": runner.digest(work / "summary.json"), "analysis_sha256": runner.digest(work / "analysis.json"),
            "all_63_cases_recomputed_exactly_from_source_scores": True, "all_nine_control_reports_verified": True,
            "source_and_code_hashes_verified": True, "fixed_audio_weights_verified": True,
            "diagnostics_counts_and_annotation_matches_verified": True, "case_sha256": hashes,
            "charged_seconds_original_run": ledger["charged_seconds"], "cache_bytes": cache_bytes,
            "verification_wrote_case_cache": False, "new_training": False, "new_model_inference": False, "gpu_used": False,
            "test_used": False, "confirmation_panel_used": False}
        runner.atomic_json(work / "verification.json", verification)
        registry_path = root / "experiments/quality-cycle/registry.json"
        registry = runner.read_json(registry_path)
        entry = next(item for item in registry["hypotheses"] if item["code"] == "H09")
        entry.update(status="complete", phase="postprocessing_ablation_verified", actual_results_available=True, full_sweep_started=True,
            verification="runs/sai-goal-postprocessing/verification.json", verification_sha256=runner.digest(work / "verification.json"),
            analysis="runs/sai-goal-postprocessing/analysis.json", analysis_sha256=runner.digest(work / "analysis.json"),
            completed_cases=63, charged_seconds=ledger["charged_seconds"], cache_bytes=cache_bytes,
            candidate_variants=analysis["shortlist"], variants_adopted=[],
            conclusion="No universal winner. Smooth5 helps several video modes and H04 pooling/SFfull fusion; Transformer fusion prefers no smoothing by AP. Soft-NMS mostly AP-only and mixed; hard2s increases duplicate FPs. Candidates require later confirmation.")
        registry.update(next_action="H10/SAI-50 external T-DEED reference audit; later combinations/seeds and independent validation for H09 candidates", next_manual_command=None)
        runner.atomic_json(registry_path, registry)
        print({"verified_cases": 63, "charged_seconds": ledger["charged_seconds"], "cache_mib": cache_bytes / 2**20,
            "shortlist": analysis["shortlist"]})


if __name__ == "__main__":
    main()
