"""H08A: standalone audio audit and event-level complementarity from fixed scores."""
from contextlib import ExitStack
import time

import numpy as np
import torch

import run_sai_backbone_full as full
from verify_sai_backbone_full import metric
from video_event_highlights.evaluation.spotting import match_ranked

ROOT, runner, audio = full.ROOT, full.runner, full.audio
WORK = ROOT / "runs/sai-audio-only-audit"
PRIMARY = "max_1_fp_per_match"


def details(predictions, truth, threshold):
    selected = [row for row in predictions if row["score"] >= threshold]
    ranked, matches = match_ranked(selected, truth, 2500)
    hits = {match for match in matches if match is not None}
    false = [row for row, match in zip(ranked, matches) if match is None]
    return hits, false


def records(keys, truth):
    return [{"video": video, "annotation_index": index, "timestamp_ms": truth[video][index]} for video, index in sorted(keys)]


def main():
    runner.torch = torch
    torch.set_num_threads(1)
    WORK.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for work in (ROOT / "runs/sai-goal-test", audio.WORK, full.WORK, WORK):
            locks.enter_context(runner.locked_session(work, False))
        prepared, current = full.prepare()
        parent = runner.read_json(full.WORK / "plan.json")
        assert current == parent
        verification = runner.read_json(full.WORK / "verification.json")
        reference = runner.read_json(full.WORK / "comparison.json")
        assert verification["all_event_reports_reproduced_exactly"]
        assert verification["identity"] == full.pilot.identity(parent)
        assert verification["protocol_sha256"] == runner.digest(full.WORK / "plan.json")
        assert verification["comparison_sha256"] == runner.digest(full.WORK / "comparison.json")
        assert verification["verifier_sha256"] == runner.digest(ROOT / "scripts/verify_sai_backbone_full.py")
        assert all(runner.digest(ROOT / path) == digest for path, digest in parent["provenance"].items())
        assert all(runner.digest(ROOT / path) == digest for path, digest in verification["file_sha256"].items())
        audio_plan = runner.read_json(audio.WORK / "plan.json")
        audio_report = runner.read_json(audio.WORK / "comparison.json")
        sound = runner.load_tensor(audio.WORK / "assessment-scores.pt")
        assert audio.baseline.extractors.identity(audio_plan) == sound["identity"] == audio_report["identity"]
        assert runner.digest(audio.WORK / "assessment-scores.pt") == audio_report["scores_sha256"]
        assert runner.digest(audio.WORK / "best.pt") == audio_report["weights_sha256"]
        order = parent["half_order"]["assessment"]
        grouped = {video: parent["validation_rows"]["assessment"][video] for video in order}
        truth = parent["truth"]["assessment"]
        inputs = {"extra_grouped": grouped, "extra_truth": {"Goal": truth}, "deltas": parent["deltas"]}
        assert sound["scores"].shape == (33107, 1) and torch.isfinite(sound["scores"]).all()
        assert ((sound["scores"] >= 0) & (sound["scores"] <= 1)).all()
        assert sound["usable"].dtype == torch.bool and sound["usable"].shape == (33107,)
        checkpoint = runner.load_tensor(audio.WORK / "best.pt")
        assert checkpoint["identity"] == sound["identity"] and checkpoint["epoch"] == audio_report["best_epoch"]
        model = audio.GoalAudio().cpu().eval().requires_grad_(False)
        model.load_state_dict(checkpoint["model"], strict=True)
        paths = [WORK.parent / "sai-backbone-full/plan.json", full.WORK / "verification.json", full.WORK / "comparison.json",
            audio.WORK / "plan.json", audio.WORK / "best.pt", audio.WORK / "assessment-scores.pt", audio.WORK / "comparison.json",
            ROOT / "scripts/evaluate_sai_audio_only.py", ROOT / "scripts/run_sai_goal_audio.py", ROOT / "scripts/verify_sai_backbone_full.py",
            ROOT / "scripts/evaluate_e2e_spot_validation.py", ROOT / "scripts/evaluate_quality_threshold_transfer.py",
            ROOT / "scripts/evaluate_sai19_validation_postprocessing.py", ROOT / "scripts/evaluate_sai19_spotting.py",
            ROOT / "src/video_event_highlights/evaluation/spotting.py", ROOT / "src/video_event_highlights/inference/events.py"]
        for i in range(1, len(order) + 1):
            paths.append(audio.WORK / "cache/assessment" / f"{i:04d}.pt")
        plan = {"hypothesis": "H08A", "linear_issue": "SAI-51", "phase": "standalone_audio_audit",
            "parent_identity": verification["identity"], "audio_identity": sound["identity"],
            "primary": PRIMARY, "half_order": order, "matches": 6, "windows": 33107, "goal_annotations": 16,
            "audio_model": "Independent CNN from 8s, 40x200 uint8 log-mel spectrogram; no visual features",
            "new_training": False, "new_feature_extraction": False, "audio_inference_check": "CPU sampled cached spectrograms: first/middle/last plus nearest window to each annotated Goal per half",
            "evaluation": "Unchanged smoothing3/NMS4s/radius2.5s; LOMO thresholds fit on other five matches, same policies as H08",
            "event_overlap": "Ground-truth annotation IDs matched at the primary LOMO threshold; not sums of window positives",
            "limitations": "Modality independence, not independent held-out data; previously reused development and single seed; deltas are paired descriptive differences, not causal attribution",
            "test_used": False, "confirmation_panel_used": False,
            "source_sha256": {path.relative_to(ROOT).as_posix(): runner.digest(path) for path in paths}}
        runner.frozen_json(WORK / "plan.json", plan)
        started = time.monotonic()
        # Standalone path has no video-score argument or dependency on the fusion rule.
        candidates = audio.candidates(grouped, sound["scores"].numpy(), sound["usable"].numpy()[:, None])
        standalone = audio.baseline.comparison(inputs, {"audio_only": candidates})["audio_only"]
        assert standalone == audio_report["results"]["audio_only"]
        assert all(standalone == reference["results"][arm]["lomo"]["audio_only"] for arm in full.ARMS)
        smoke, offset = [], 0
        for i, (video, rows) in enumerate(grouped.items(), 1):
            path = audio.WORK / "cache/assessment" / f"{i:04d}.pt"
            cached = runner.load_tensor(path)
            assert cached["identity"] == sound["identity"] and cached["video"] == video
            assert cached["spectra"].shape == (len(rows), 40, 200) and cached["spectra"].dtype == torch.uint8
            assert torch.equal(cached["usable"], sound["usable"][offset:offset + len(rows)])
            chosen = {0, len(rows) // 2, len(rows) - 1}
            for point in truth.get(video, []):
                chosen.add(min(range(len(rows)), key=lambda j: abs((rows[j]["start_ms"] + rows[j]["end_ms"]) / 2 - point)))
            chosen = sorted(index for index in chosen if cached["usable"][index])
            with torch.inference_mode():
                probabilities = model(cached["spectra"][chosen], None).sigmoid().cpu()
            expected = sound["scores"][offset + torch.tensor(chosen)]
            torch.testing.assert_close(probabilities, expected, rtol=1e-5, atol=1e-6)
            smoke.append({"video": video, "windows": chosen, "max_abs_probability_error": float((probabilities - expected).abs().max())})
            offset += len(rows)
        summary = {policy: metric(counts, standalone["local_tight_ap"]) for policy, counts in standalone["totals"].items()}
        by_video = {video: rows[0]["match_id"] for video, rows in grouped.items()}
        matches = sorted(set(by_video.values()))
        arms = {}
        for arm in full.ARMS:
            chunks = []
            for i, video in enumerate(order):
                saved = runner.load_tensor(full.WORK / "cache/scores/assessment" / f"half-{i:02d}.pt")
                full.validate_scores(saved, verification["identity"], "assessment", i, grouped[video])
                chunks.append(saved["logits"][arm])
            video_scores = torch.cat(chunks).sigmoid().double().numpy()
            video_candidates = audio.candidates(grouped, video_scores)
            mixed, folds = {}, {}
            totals = {"audio_only": set(), "video_only": set(), "video_plus_audio": set()}
            false_totals = {name: 0 for name in totals}
            for match in matches:
                local_truth = {video: points for video, points in truth.items() if by_video[video] == match}
                report = reference["results"][arm]["lomo"]
                weight = report["video_plus_audio"]["folds"][match]["audio_weight"]
                if weight not in mixed:
                    values = np.where(sound["usable"].numpy()[:, None],
                        (1 - weight) * video_scores + weight * sound["scores"].numpy(), video_scores)
                    mixed[weight] = audio.candidates(grouped, values)
                chosen = {"audio_only": candidates, "video_only": video_candidates, "video_plus_audio": mixed[weight]}
                event_sets, errors = {}, {}
                for name, predictions in chosen.items():
                    threshold = report[name]["folds"][match][PRIMARY]["threshold"]
                    held = [row for row in predictions if by_video[row["video"]] == match]
                    hits, false = details(held, local_truth, threshold)
                    counts = {"tp": len(hits), "fp": len(false), "fn": sum(map(len, local_truth.values())) - len(hits)}
                    assert counts == {key: report[name]["folds"][match][PRIMARY][key] for key in counts}
                    event_sets[name] = hits
                    errors[name] = false
                    totals[name].update(hits)
                    false_totals[name] += len(false)
                folds[match] = {"counts": {name: {"tp": len(event_sets[name]), "fp": len(errors[name]), "fn": sum(map(len, local_truth.values())) - len(event_sets[name])} for name in totals},
                    "audio_only_unique_goals": records(event_sets["audio_only"] - event_sets["video_only"], truth),
                    "video_only_unique_goals": records(event_sets["video_only"] - event_sets["audio_only"], truth),
                    "fusion_gained_vs_video": records(event_sets["video_plus_audio"] - event_sets["video_only"], truth),
                    "fusion_lost_vs_video": records(event_sets["video_only"] - event_sets["video_plus_audio"], truth),
                    "false_positives": errors}
            a, v, f = (totals[name] for name in ("audio_only", "video_only", "video_plus_audio"))
            metrics = {name: metric(report["totals"][PRIMARY], report["local_tight_ap"]) for name, report in reference["results"][arm]["lomo"].items()}
            arms[arm] = {"metrics": metrics,
                "audio_unique_vs_video": records(a - v, truth), "video_unique_vs_audio": records(v - a, truth),
                "audio_video_common": records(a & v, truth), "union_individual_detectors": records(a | v, truth),
                "fusion_gained_vs_video": records(f - v, truth), "fusion_lost_vs_video": records(v - f, truth),
                "fusion_goals_not_selected_by_either_alone": records(f - (a | v), truth),
                "fusion_minus_video": {"tp": len(f) - len(v), "fp": false_totals["video_plus_audio"] - false_totals["video_only"],
                    "f1": metrics["video_plus_audio"]["f1"] - metrics["video_only"]["f1"],
                    "local_tight_ap": metrics["video_plus_audio"]["local_tight_ap"] - metrics["video_only"]["local_tight_ap"]},
                "folds": folds}
        result = {"date": "2026-11-17", "identity": full.pilot.identity(plan), "protocol_sha256": runner.digest(WORK / "plan.json"),
            "standalone_audio_reproduced_exactly_without_video_scores": True,
            "audio_only_event_report": standalone, "audio_only_metrics": summary,
            "cpu_audio_smoke": smoke, "sampled_audio_windows_reproduced": sum(len(item["windows"]) for item in smoke),
            "all_audio_windows_reinferred": False, "assessment_audio_usable": int(sound["usable"].sum()),
            "comparisons": arms, "analysis_seconds_excluding_imports_and_metadata": time.monotonic() - started,
            "gpu_work_started": False, "new_training": False, "test_used": False, "confirmation_panel_used": False}
        runner.atomic_json(WORK / "analysis.json", result)
        print({"audio": summary[PRIMARY], "cpu_smoke_windows": result["sampled_audio_windows_reproduced"],
            "seconds": result["analysis_seconds_excluding_imports_and_metadata"]})
        for arm, values in arms.items():
            print(arm, {"audio_unique": len(values["audio_unique_vs_video"]), "video_unique": len(values["video_unique_vs_audio"]),
                "common": len(values["audio_video_common"]), "fusion_gains": len(values["fusion_gained_vs_video"]),
                "fusion_losses": len(values["fusion_lost_vs_video"]), "delta": values["fusion_minus_video"]})


if __name__ == "__main__":
    main()
