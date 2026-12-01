"""Validate saved H08 full-window resource reports without CUDA execution."""
import math
import run_sai_window_probe as probe


def main():
    r, w = probe.runner, probe.WORK
    with r.locked_session(w, False):
        plan = r.read_json(w / "plan.json")
        identity = probe.isolated.previous.audio.baseline.extractors.identity(plan)
        assert all(r.digest(probe.ROOT / p) == sha for p, sha in plan["provenance"].items())
        assert len({record["source_index"] for record in plan["rows"]}) == 16
        assert sum(record["target"] for record in plan["rows"]) == 8
        for head in plan["heads"].values():
            assert r.digest(probe.ROOT / head["path"]) == head["sha256"]
        cases = {}
        for family in probe.isolated.FAMILIES:
            for adapt in (False, True):
                for batch in plan["budget"]["accumulation_steps"]:
                    name = f"{family}-{'adapt' if adapt else 'frozen'}-batch{batch}"
                    path = w / f"{name}.json"
                    case = r.read_json(path)
                    assert case["identity"] == identity and case["outcome"] == "complete"
                    assert case["family"] == family and case["adapt_suffix"] == adapt and case["effective_batch"] == batch
                    assert case["bn_buffers_unchanged"] and case["sampled_suffix_parameter_updated"] == adapt
                    assert case["production_weights_saved"] is False and case["quality_metrics_available"] is False
                    assert case["trainable_backbone_parameters"] == ((8393728 if family == "resnet18" else 21443328) if adapt else 0)
                    assert len(case["steps"]) == plan["budget"]["measured_steps"]
                    for step in case["steps"]:
                        assert all(math.isfinite(v) for v in step.values())
                        assert all(step[k] > 0 for k in ("compute_seconds", "decode_seconds", "wall_seconds_including_decode"))
                        assert step["compute_seconds"] + step["decode_seconds"] <= step["wall_seconds_including_decode"] + 1e-5
                    assert 0 < case["peak_cuda_allocated_bytes"] <= case["peak_cuda_reserved_bytes"]
                    if family == "slowfast_r50" and adapt:
                        assert case["backward_warnings"] and all("avg_pool3d_backward_cuda" in x for x in case["backward_warnings"])
                    else:
                        assert not case["backward_warnings"]
                    means = {key: sum(step[key] for step in case["steps"]) / len(case["steps"])
                             for key in ("compute_seconds", "decode_seconds", "wall_seconds_including_decode")}
                    cases[name] = {"report_sha256": r.digest(path), "report": case, "means": means,
                        "wall_seconds_per_window": means["wall_seconds_including_decode"] / batch,
                        "peak_allocated_mib": case["peak_cuda_allocated_bytes"] / 2**20,
                        "peak_reserved_mib": case["peak_cuda_reserved_bytes"] / 2**20}
        ledger = r.read_json(w / "budget-ledger.json")
        assert ledger["budget_sha256"] == r.digest(probe.BUDGET)
        assert 0 < ledger["charged_seconds"] < plan["budget"]["runtime_cap_seconds"]
        projection = {family: {"train4096_epoch_seconds_linear_projection": cases[f"{family}-adapt-batch16"]["wall_seconds_per_window"] * 4096,
            "scope": "Rough training-only projection from two short warm-cache steps; excludes validation, metrics, renewed feature extraction"}
            for family in probe.isolated.FAMILIES}
        result = {"date": "2026-11-17", "identity": identity, "all_eight_cases_verified": True,
            "protocol_sha256": r.digest(w / "plan.json"), "source_hashes_verified": True,
            "cases": cases, "charged_seconds": ledger["charged_seconds"], "training_only_projections": projection,
            "full_window_resource_probe_complete": True, "quality_training_complete": False,
            "test_used": False, "confirmation_panel_used": False, "gpu_rerun_by_verifier": False,
            "verifier_sha256": r.digest(probe.ROOT / "scripts/verify_sai_window_probe.py")}
        r.atomic_json(w / "verification.json", result)
        path = probe.ROOT / "experiments/quality-cycle/registry.json"
        registry = r.read_json(path)
        entry = next(x for x in registry["hypotheses"] if x["code"] == "H08")
        entry.update(status="full_window_resource_probe_verified", phase="quality_pilot_to_prepare", full_window_capacity_verified=True)
        entry["full_window_resource_probe"].update(verification="runs/sai-window-probe/verification.json",
            verification_sha256=r.digest(w / "verification.json"), actual_results_available=True,
            charged_seconds=ledger["charged_seconds"], cases_verified=8, quality_metrics_available=False)
        registry["next_action"] = "Prepare a bounded matched frozen/adapt quality pilot; full4096 fine-tuning costs much more than cached-head training"
        registry["next_manual_command"] = None
        r.atomic_json(path, registry)
        print({name: {"wall_per_optimizer_step": x["means"]["wall_seconds_including_decode"],
                     "compute": x["means"]["compute_seconds"], "allocated_mib": x["peak_allocated_mib"],
                     "reserved_mib": x["peak_reserved_mib"]} for name, x in cases.items() if "adapt" in name})
        print({"charged_seconds": ledger["charged_seconds"], "training_only_projections": projection})


if __name__ == "__main__":
    main()
