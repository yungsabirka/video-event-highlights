"""Reproduce H08 selected-window metrics and audit saved checkpoints on CPU only."""
import hashlib
import math

import torch
from torch.nn import functional as F
from sklearn.metrics import average_precision_score

import run_sai_backbone_quality_pilot as pilot


def state_digest(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(f"{name}:{value.dtype}:{tuple(value.shape)}".encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def equal_tree(a, b):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            equal_tree(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal_tree(x, y)
    else:
        assert a == b


def independent_metrics(labels, probability, report):
    positive = labels.flatten().bool()
    values = probability.flatten()
    prediction = values >= report["threshold"]
    tp, fp, fn = int((prediction & positive).sum()), int((prediction & ~positive).sum()), int((~prediction & positive).sum())
    row = report["per_class"]["Goal"]
    assert (row["tp"], row["fp"], row["fn"], row["support"]) == (tp, fp, fn, int(positive.sum()))
    assert row["f1"] == (2 * tp / (2 * tp + fp + fn) if tp else 0.)
    assert row["ap"] == float(average_precision_score(positive.numpy(), values.numpy()))


def main():
    torch.set_num_threads(1)
    r, w = pilot.runner, pilot.WORK
    r.torch = torch
    with r.locked_session(w, False), r.locked_session(pilot.ROOT / "runs/sai-goal-test", False):
        _, current = pilot.prepare()
        plan = r.read_json(w / "plan.json")
        assert current == plan
        assert all(r.digest(pilot.ROOT / path) == digest for path, digest in plan["provenance"].items())
        preparation = r.read_json(w / "preparation-verification.json")
        assert preparation["protocol_sha256"] == r.digest(w / "plan.json")
        run_id = pilot.identity(plan)
        status = r.read_json(w / "session-status.json")
        assert status == {"identity": run_id, "status": "complete"}
        pilot.validate_samples(plan["samples"])
        assert not plan["test_used"] and not plan["confirmation_panel_used"]
        cases = {}
        expected_steps = plan["budget"]["max_epochs"] * math.ceil(len(plan["samples"]["train"]) / plan["budget"]["accumulation_steps"])
        for family in pilot.FAMILIES:
            source = plan["heads"][family]
            assert r.digest(pilot.ROOT / source["path"]) == source["sha256"]
            source_checkpoint = r.load_tensor(pilot.ROOT / source["path"])
            assert source_checkpoint["identity"] == source["identity"]
            source_head = state_digest(source_checkpoint["model"])
            for arm in pilot.ARMS:
                folder = w / family / arm
                report = r.read_json(folder / "comparison.json")
                state = r.load_tensor(folder / "last.pt")
                best_path = folder / state["best_path"]
                best = r.load_tensor(best_path)
                initial = r.load_tensor(folder / "best-epoch-0.pt")
                stage_id = pilot.identity([run_id, family, arm])
                assert report["identity"] == state["identity"] == best["identity"] == initial["identity"] == stage_id
                assert report["outcome"] == state["phase"] == "complete"
                assert report["family"] == family and report["adapt_suffix"] == (arm == "adapt")
                assert state["epoch"] == plan["budget"]["max_epochs"] and len(state["history"]) == 3
                assert state["cursor"] == 0 and state["eval_logits"] == []
                assert report["checkpoint_sha256"] == r.digest(folder / "last.pt")
                assert state["best_sha256"] == report["weights_sha256"] == r.digest(best_path)
                assert report["weights_path"] == best_path.relative_to(pilot.ROOT).as_posix()
                equal_tree(state["weights"], best["weights"])
                assert state_digest(initial["weights"]["head"]) == source_head == report["initial_head_sha256"] == state["initial_head_sha256"]
                assert source_head == preparation["heads"][family]["state_sha256"]
                assert initial["epoch"] == 0 and initial["calibration_bce"] == state["initial_calibration_bce"] == report["initial_calibration_bce"]
                assert all(torch.isfinite(value).all() for group in state["weights"].values() for value in group.values())
                head = pilot.metrics.base.make_head(source["name"])
                head.load_state_dict(best["weights"]["head"], strict=True)
                history = [{"epoch": 0, "calibration_bce": state["initial_calibration_bce"]}, *state["history"]]
                assert [item["epoch"] for item in history] == [0, 1, 2, 3]
                assert all(math.isfinite(item["calibration_bce"]) and item["calibration_bce"] >= 0 for item in history)
                assert all(math.isfinite(item["train_bce"]) and item["train_bce"] >= 0 for item in state["history"])
                selected = min(history, key=lambda item: item["calibration_bce"])
                assert selected["epoch"] == state["best_epoch"] == report["best_epoch"] == best["epoch"]
                assert selected["calibration_bce"] == state["best_loss"] == report["best_calibration_bce"] == best["calibration_bce"]
                assert report["history"] == state["history"]
                improved = [0]
                loss = history[0]["calibration_bce"]
                for item in history[1:]:
                    if item["calibration_bce"] < loss:
                        improved.append(item["epoch"])
                        loss = item["calibration_bce"]
                assert {p.name for p in folder.glob("best-epoch-*.pt")} == {f"best-epoch-{epoch}.pt" for epoch in improved}
                for epoch in improved:
                    snapshot = r.load_tensor(folder / f"best-epoch-{epoch}.pt")
                    assert snapshot["identity"] == stage_id and snapshot["epoch"] == epoch
                    assert snapshot["calibration_bce"] == history[epoch]["calibration_bce"]
                optimizer = state["optimizer"]
                assert [group["lr"] for group in optimizer["param_groups"]] == [plan["budget"]["head_lr"], plan["budget"]["suffix_lr"]]
                assert optimizer["state"] and all(int(value["step"]) == expected_steps for value in optimizer["state"].values())
                assert all(torch.isfinite(tensor).all() for value in optimizer["state"].values() for tensor in value.values() if isinstance(tensor, torch.Tensor))
                assert report["bn_buffers_unchanged"]
                assert report["backward_warnings"] == state["backward_warnings"] and report["decode_warnings"] == state["decode_warnings"]
                if arm == "adapt":
                    suffix = best["weights"]["suffix"]
                    assert suffix and state_digest(initial["weights"]["suffix"]) == state["initial_suffix_sha256"] == report["initial_suffix_sha256"]
                    assert report["selected_suffix_changed"] == (state_digest(suffix) != state["initial_suffix_sha256"])
                    for name, value in suffix.items():
                        if name.endswith(("running_mean", "running_var", "num_batches_tracked")):
                            assert torch.equal(value, initial["weights"]["suffix"][name])
                else:
                    assert not best["weights"]["suffix"] and not initial["weights"]["suffix"]
                    assert not report["selected_suffix_changed"] and not optimizer["param_groups"][1]["params"]
                if family == "slowfast_r50" and arm == "adapt":
                    assert state["backward_warnings"] and all("avg_pool3d_backward_cuda" in message for message in state["backward_warnings"])
                else:
                    assert not state["backward_warnings"]
                labels, scores, logits = {}, {}, {}
                for split in ("calibration", "assessment"):
                    values = state[f"{split}_logits"]
                    assert len(values) == len(plan["samples"][split]) and all(math.isfinite(x) for x in values)
                    logits[split] = torch.tensor(values)[:, None]
                    scores[split] = logits[split].sigmoid()
                    labels[split] = torch.tensor([[float(row["target"])] for row in plan["samples"][split]])
                assert math.isclose(float(F.binary_cross_entropy_with_logits(logits["calibration"], labels["calibration"])), state["best_loss"], rel_tol=1e-5, abs_tol=1e-7)
                reproduced = pilot.metrics.evaluate(labels["calibration"], scores["calibration"], labels["assessment"], scores["assessment"], plan["samples"]["assessment"])
                assert reproduced == report["results"]
                independent_metrics(labels["assessment"], scores["assessment"], reproduced["assessment"])
                independent_metrics(labels["assessment"], scores["assessment"], reproduced["assessment_fixed_0_5"])
                assert reproduced["selected_window_metrics_only"] and not report["test_used"] and not report["confirmation_panel_used"]
                runtime = r.read_json(folder / "runtime.json")
                assert runtime == report["runtime"] and runtime["identity"] == stage_id
                assert math.isfinite(runtime["active_seconds"]) and runtime["active_seconds"] > 0 and runtime["attempts"] >= 1
                assert 0 < runtime["peak_cuda_allocated_bytes"] <= runtime["peak_cuda_reserved_bytes"]
                cases[f"{family}-{arm}"] = {"report_sha256": r.digest(folder / "comparison.json"), "report": report,
                    "optimizer_steps": expected_steps, "selected_head_strict_cpu_load": True,
                    "initial_buffers_sha256": state["initial_buffers_sha256"],
                    "assessment_logits_sha256": pilot.identity(state["assessment_logits"])}
                del state, best, initial, optimizer, head
        comparisons = {}
        for family in pilot.FAMILIES:
            frozen, adapt = (cases[f"{family}-{arm}"]["report"] for arm in pilot.ARMS)
            assert frozen["initial_head_sha256"] == adapt["initial_head_sha256"]
            assert frozen["initial_suffix_sha256"] == adapt["initial_suffix_sha256"]
            assert cases[f"{family}-frozen"]["initial_buffers_sha256"] == cases[f"{family}-adapt"]["initial_buffers_sha256"]
            assert frozen["initial_calibration_bce"] == adapt["initial_calibration_bce"]
            a, b = frozen["results"], adapt["results"]
            comparisons[family] = {"assessment_ap_delta": b["assessment"]["window_map"] - a["assessment"]["window_map"],
                "assessment_f1_delta": b["assessment"]["macro_f1"] - a["assessment"]["macro_f1"],
                "assessment_bce_delta": b["assessment_bce"] - a["assessment_bce"],
                "fixed_0_5_f1_delta": b["assessment_fixed_0_5"]["macro_f1"] - a["assessment_fixed_0_5"]["macro_f1"],
                "per_match": {match: {"ap_delta": b["per_match"][match]["window_map"] - a["per_match"][match]["window_map"],
                                     "f1_delta": b["per_match"][match]["macro_f1"] - a["per_match"][match]["macro_f1"]} for match in a["per_match"]}}
        ledger = r.read_json(w / "budget-ledger.json")
        assert ledger["budget_sha256"] == r.digest(pilot.BUDGET)
        assert 0 < ledger["charged_seconds"] < plan["budget"]["runtime_cap_seconds"]
        assert sum(x["report"]["runtime"]["active_seconds"] for x in cases.values()) <= ledger["charged_seconds"]
        used = sum(path.stat().st_size for path in w.rglob("*") if path.is_file())
        assert used < plan["budget"]["artifact_cap_bytes"]
        verification = {"date": "2026-11-17", "identity": run_id, "protocol_sha256": r.digest(w / "plan.json"),
            "verifier_sha256": r.digest(pilot.ROOT / "scripts/verify_sai_backbone_quality_pilot.py"),
            "source_hashes_verified": True, "all_four_window_reports_reproduced_exactly": True,
            "paired_initialization_verified": True, "best_epoch_selection_verified": True,
            "optimizer_steps_per_case": expected_steps, "cases": cases, "paired_comparisons": comparisons,
            "charged_seconds": ledger["charged_seconds"], "artifact_bytes_before_verification": used,
            "bn_verification_scope": "Saved suffix BN buffers equal epoch0; whole-backbone invariance asserted by training at every checkpoint; prefix buffers not re-extracted",
            "logits_reproduced_into_metrics": True, "video_forward_rerun": False, "gpu_work_started_by_verifier": False,
            "test_used": False, "confirmation_panel_used": False, "full_match_quality_evaluated": False}
        r.atomic_json(w / "verification.json", verification)
        registry_path = pilot.ROOT / "experiments/quality-cycle/registry.json"
        registry = r.read_json(registry_path)
        entry = next(x for x in registry["hypotheses"] if x["code"] == "H08")
        entry.update(status="paired_quality_pilot_verified", phase="full_development_budget_to_prepare", actual_quality_results_available=True,
            conclusion="ResNet selected-window AP/calibrated F1/BCE improve, fixed0.5 F1 worse; SlowFast AP/BCE improve but F1 falls. Full-match evidence required; no automatic adoption.",
            next_phase="Prepare a budgeted full-match paired evaluation of the saved candidates; prioritize ResNet; retain frozen controls and closed test")
        entry["quality_pilot"].update(gpu_training_started=True, actual_results_available=True,
            verification="runs/sai-backbone-quality-pilot/verification.json", verification_sha256=r.digest(w / "verification.json"),
            charged_seconds=ledger["charged_seconds"], paired_comparisons=comparisons)
        registry.update(next_action="Budget full-development paired evaluation of saved H08 pilot weights; no automatic large retraining or test", next_manual_command=None)
        r.atomic_json(registry_path, registry)
        for name, item in cases.items():
            report = item["report"]
            print(name, {"epoch": report["best_epoch"], "assessment": report["results"]["assessment"]["per_class"]["Goal"],
                "bce": report["results"]["assessment_bce"], "seconds": report["runtime"]["active_seconds"],
                "allocated_mib": report["runtime"]["peak_cuda_allocated_bytes"] / 2**20})
        print({"charged_seconds": ledger["charged_seconds"], "artifact_gib": used / 2**30, "deltas": comparisons})


if __name__ == "__main__":
    main()
