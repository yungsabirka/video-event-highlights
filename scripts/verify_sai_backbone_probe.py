"""Verify saved H08 resource cases without executing CUDA or training."""
import math
import torch
import run_sai_backbone_probe as probe


def main():
    r, w = probe.runner, probe.WORK
    with r.locked_session(w, False):
        plan = r.read_json(w / "plan.json")
        identity = probe.execution_identity(plan)
        assert all(r.digest(probe.ROOT / path) == sha for path, sha in plan["provenance"].items())
        cases = {}
        for family in probe.FAMILIES:
            for adapt in (False, True):
                name = f"{family}-{'adapt' if adapt else 'frozen'}"
                path = w / f"{name}.json"
                case = r.read_json(path)
                assert case["identity"] == identity and case["outcome"] == "complete"
                assert case["family"] == family and case["adapt_suffix"] == adapt
                assert case["suffix_updated"] == adapt and case["bn_buffers_unchanged"]
                assert case["production_weights_saved"] is False
                expected = (8393728 if family == "resnet18" else 21443328) if adapt else 0
                assert case["trainable_backbone_parameters"] == expected
                assert len(case["step_seconds"]) == len(case["losses_mechanical_only"]) == plan["budget"]["measured_steps"]
                assert all(math.isfinite(x) and x > 0 for x in case["step_seconds"])
                assert all(math.isfinite(x) for x in case["losses_mechanical_only"])
                assert math.isclose(case["mean_step_seconds"], sum(case["step_seconds"]) / len(case["step_seconds"]), rel_tol=1e-12)
                assert 0 < case["peak_cuda_allocated_bytes"] <= case["peak_cuda_reserved_bytes"]
                if family == "slowfast_r50" and adapt:
                    assert case["backward_determinism_policy"] == probe.BACKWARD_POLICY
                    assert case["backward_warnings"] and all("avg_pool3d_backward_cuda" in x for x in case["backward_warnings"])
                cases[name] = {"report_sha256": r.digest(path), "report": case,
                    "peak_allocated_mib": case["peak_cuda_allocated_bytes"] / 2**20,
                    "peak_reserved_mib": case["peak_cuda_reserved_bytes"] / 2**20}
        ledger = r.read_json(w / "budget-ledger.json")
        assert ledger["budget_sha256"] == r.digest(probe.BUDGET)
        assert 0 < ledger["charged_seconds"] < plan["budget"]["runtime_cap_seconds"]
        ratios = {family: cases[f"{family}-adapt"]["report"]["mean_step_seconds"] /
                  cases[f"{family}-frozen"]["report"]["mean_step_seconds"] for family in probe.FAMILIES}
        result = {"date": "2026-11-17", "identity": identity, "all_four_resource_cases_verified": True,
            "protocol_sha256": r.digest(w / "plan.json"), "source_hashes_verified": True,
            "cases": cases, "adapt_to_frozen_step_ratio": ratios, "charged_seconds": ledger["charged_seconds"],
            "full_window_capacity_verified": False, "quality_training_complete": False,
            "test_used": False, "confirmation_panel_used": False, "gpu_rerun_by_verifier": False,
            "verifier_sha256": r.digest(probe.ROOT / "scripts/verify_sai_backbone_probe.py")}
        r.atomic_json(w / "verification.json", result)
        registry_path = probe.ROOT / "experiments/quality-cycle/registry.json"
        registry = r.read_json(registry_path)
        entry = next(x for x in registry["hypotheses"] if x["code"] == "H08")
        entry.update(status="isolated_resource_probe_verified", completed_resource_cases=4,
            resource_verification="runs/sai-backbone-probe/verification.json", resource_verification_sha256=r.digest(w / "verification.json"),
            resource_metrics={key: {"mean_step_seconds": value["report"]["mean_step_seconds"], "peak_allocated_mib": value["peak_allocated_mib"]}
                              for key, value in cases.items()}, actual_quality_results_available=False,
            full_window_capacity_verified=False, conclusion="Both isolated suffix probes fit; next matched full-window capacity test before quality training")
        registry["next_action"] = "Prepare H08 full 32s-window capacity probe with matched production head and explicit determinism policy"
        registry["next_manual_command"] = None
        r.atomic_json(registry_path, registry)
        print({key: {"seconds": value["report"]["mean_step_seconds"], "allocated_mib": value["peak_allocated_mib"],
                     "reserved_mib": value["peak_reserved_mib"]} for key, value in cases.items()})
        print({"ratios": ratios, "charged_seconds": ledger["charged_seconds"], "full_window_capacity_verified": False})


if __name__ == "__main__":
    main()
