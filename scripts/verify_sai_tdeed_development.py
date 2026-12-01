"""CPU audit of every H10 clip, independent overlap reconstruction and metrics."""
import math
from pathlib import Path
import time

import numpy as np
import torch

import run_sai_tdeed_development as experiment
from video_event_highlights.evaluation.spotting import match_ranked


def rates(counts):
    tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
    return {**counts, "precision": tp/(tp+fp) if tp+fp else 0.,
            "recall": tp/(tp+fn) if tp+fn else 0.,
            "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.}


def main():
    torch.set_num_threads(1)
    if torch.cuda.is_initialized(): raise ValueError("CPU verifier must not initialize CUDA")
    started=time.monotonic()
    verified, rebuilt=experiment.prepare()
    work=experiment.WORK;runner=experiment.runner;runner.torch=torch
    plan=runner.read_json(work/"plan.json");report=runner.read_json(work/"comparison.json")
    if rebuilt!=plan: raise ValueError("Frozen H10 protocol changed")
    run_id=experiment.probe.identity(plan)
    if report["identity"]!=run_id or report["checkpoint_sha256"]!=verified[-1]["checkpoint_sha256"]:
        raise ValueError("Comparison identity or checkpoint changed")
    if any(report[k] for k in ("new_training","audio_used","test_used","confirmation_panel_used")):
        raise ValueError("H10 external video-only scope changed")
    parity=runner.read_json(work/"parity.json")
    if parity["identity"]!=run_id or not parity["passed"] or parity["max_abs_probability"]>1e-6 or parity["max_abs_displacement"]>1e-4:
        raise ValueError("GPU input/output parity gate did not succeed")
    if parity["input_sha256"]!=runner.read_json(experiment.probe.WORK/"input.json")["input_sha256"]:
        raise ValueError("GPU parity gate refers to different pixels")
    ledger=runner.read_json(work/"budget-ledger.json")
    if ledger["budget_sha256"]!=runner.digest(experiment.BUDGET) or not 0<ledger["charged_seconds"]<=plan["budget"]["runtime_cap_seconds"]:
        raise ValueError("Invalid total resource accounting")
    if not 0<report["charged_seconds_at_report"]<=ledger["charged_seconds"]:
        raise ValueError("Report runtime exceeds the closed budget")
    source_seconds=sum(r["duration_ms"]/1000 for rows in plan["rows"].values() for r in rows)
    if report["source_seconds"]!=source_seconds or report["source_seconds_per_charged_second"]!=source_seconds/report["charged_seconds_at_report"]:
        raise ValueError("Incorrect source duration/throughput calculation")
    manifests=[];halves=[];snapshots=[];observed_files=set();score_files=[]
    decode_seconds=inference_seconds=0.
    for split in ("calibration","assessment"):
        rows=plan["rows"][split]
        for half_index,row in enumerate(rows):
            count=row["samples"];total=np.zeros((count,18),dtype=np.float64)
            support=np.zeros(count,dtype=np.int64);pts=np.full(count,np.nan)
            folder=work/"cache"/split/f"{half_index:02}"
            starts=experiment.clip_starts(count)
            if len(list(folder.glob("clip-*.pt")))!=len(starts):raise ValueError("Wrong clip-cache count")
            for number,start in enumerate(starts):
                path=folder/f"clip-{number:05}.pt";record=runner.load_tensor(path)
                experiment.validate_record(record,run_id,row,number)
                probabilities=record["probabilities"].double().numpy()
                displacement=record["displacement"].double().numpy()
                if probabilities.shape!=(100,18) or displacement.shape!=(100,) or not np.isfinite(probabilities).all() or not np.isfinite(displacement).all():
                    raise ValueError("Malformed raw prediction arrays")
                if np.any(probabilities<0) or np.any(probabilities>1) or not np.allclose(probabilities.sum(1),1,atol=1e-6,rtol=0):
                    raise ValueError("Invalid raw class probabilities")
                left,right=max(0,start),min(count,start+100)
                indices=record["indices"].numpy();times=record["actual_ms"].numpy()
                if not np.array_equal(indices,np.arange(left,right)) or times.shape!=indices.shape or not np.isfinite(times).all():
                    raise ValueError("Invalid real-frame clip indices/PTS")
                if np.max(np.abs(times-indices*480))>40+1e-6:
                    raise ValueError("Source PTS error exceeded the fixed tolerance")
                known=support[indices]>0
                if not np.array_equal(pts[indices][known],times[known]):raise ValueError("Overlap PTS changed")
                pts[indices]=times
                # Independent scalar implementation: do not call production
                # shifted_probabilities or OverlapScores during reconstruction.
                shifted=np.zeros((100,18),dtype=np.float64)
                for local in range(100):
                    if not 0<=start+local<count:continue
                    destination=max(0,min(99,local-int(np.rint(displacement[local]))))
                    if 0<=start+destination<count:
                        shifted[destination]=np.maximum(shifted[destination],probabilities[local])
                total[left:right]+=shifted[left-start:right-start]
                support[left:right]+=1
                for key in ("decode_seconds","inference_seconds"):
                    if not math.isfinite(record[key]) or record[key]<=0:raise ValueError("Invalid clip timing")
                decode_seconds+=record["decode_seconds"];inference_seconds+=record["inference_seconds"]
                if record.get("gpu_snapshot"):snapshots.append(record["gpu_snapshot"])
                relative=path.relative_to(experiment.ROOT).as_posix();observed_files.add(path.resolve())
                manifests.append({"path":relative,"bytes":path.stat().st_size,"sha256":runner.digest(path)})
            path=folder/"scores.pt";saved=runner.load_tensor(path)
            if saved["identity"]!=run_id or saved["video"]!=row["video_path"] or saved["clips"]!=len(starts):
                raise ValueError("Invalid completed-half metadata")
            if np.any(support<=0) or np.any(np.diff(pts)<=0):raise ValueError("Incomplete/nonmonotonic real-frame coverage")
            if not np.array_equal(support,saved["support"].numpy()) or not np.array_equal(pts,saved["actual_ms"].numpy()) or not np.array_equal(total/support[:,None],saved["scores"].numpy()):
                raise ValueError("Raw clips do not reproduce the completed-half scores exactly")
            item={"path":path.relative_to(experiment.ROOT).as_posix(),"sha256":runner.digest(path)}
            score_files.append(item);observed_files.add(path.resolve())
            manifests.append({**item,"bytes":path.stat().st_size})
            halves.append({"split":split,"video":row["video_path"],"clips":len(starts),"samples":count,
                           "support_min":int(support.min()),"support_max":int(support.max()),
                           "first_actual_ms":float(pts[0]),"last_actual_ms":float(pts[-1]),
                           "max_timestamp_error_ms":float(np.max(np.abs(pts-np.arange(count)*480)))})
            print(f"H10 CPU audit: {split} half {half_index+1}/{len(rows)} verified",flush=True)
    if report["score_files"]!=score_files:raise ValueError("Comparison score-file manifest changed")
    if {p.resolve() for p in (work/"cache").rglob("*") if p.is_file()}!=observed_files:
        raise ValueError("Unexpected or partial file in completed inference cache")
    cache_bytes=sum(x["bytes"] for x in manifests)
    if cache_bytes>plan["budget"]["cache_cap_bytes"]:raise ValueError("Cache budget exceeded")
    recomputed=experiment.compare(plan)
    if recomputed!=report["results"]:raise ValueError("Event reports do not reproduce exactly")
    primary="max_1_fp_per_match";candidates=experiment.candidates(plan,"assessment")
    by_video={r["video_path"]:r["match_id"] for r in plan["rows"]["assessment"]}
    selected=[p for p in candidates if p["score"]>=recomputed["video_only"]["folds"][by_video[p["video"]]][primary]["threshold"]]
    ranked,matches=match_ranked(selected,plan["truth"]["assessment"],2500)
    used={m for m in matches if m is not None};events=[];errors=[]
    for prediction,match in zip(ranked,matches):
        event={**prediction,"matched_annotation":list(match) if match is not None else None}
        if match is not None:
            target=plan["truth"]["assessment"][match[0]][match[1]]
            event["error_ms"]=abs(prediction["timestamp_ms"]-target);errors.append(event["error_ms"])
        events.append(event)
    missed=[{"video":video,"annotation_index":i,"timestamp_ms":point} for video,points in plan["truth"]["assessment"].items() for i,point in enumerate(points) if (video,i) not in used]
    temps=[s["temperature_c"] for s in snapshots if "temperature_c" in s]
    analysis={"phase":"H10_development_verified","identity":run_id,
        "primary_lomo":rates(recomputed["video_only"]["totals"][primary]),
        "calibration_transfer":{k:{"threshold":v["threshold"],**rates(v["counts"])} for k,v in recomputed["calibration_transfer"].items()},
        "local_tight_ap":recomputed["video_only"]["local_tight_ap"],
        "primary_events":events,"missed_goals":missed,"primary_tp_mean_error_ms":float(np.mean(errors)),"primary_tp_median_error_ms":float(np.median(errors)),
        "per_match":{match:rates(fold[primary]) for match,fold in recomputed["video_only"]["folds"].items()},
        "halves":halves,"clip_count":sum(h["clips"] for h in halves),"cache_bytes":cache_bytes,
        "charged_seconds":ledger["charged_seconds"],"source_seconds":source_seconds,"active_source_speedup":source_seconds/ledger["charged_seconds"],
        "sum_clip_decode_seconds":decode_seconds,"sum_clip_inference_seconds":inference_seconds,
        "current_session_peak_allocated_gib":report["current_session_peak_cuda_allocated_bytes"]/2**30,
        "current_session_peak_reserved_gib":report["current_session_peak_cuda_reserved_bytes"]/2**30,
        "gpu_snapshots":len(snapshots),"gpu_observed_temperature_min_c":min(temps) if temps else None,"gpu_observed_temperature_max_c":max(temps) if temps else None,
        "thermal_scope":"Boundary GPU samples only; CPU temperature not measured",
        "limitations":plan["limitations"],"new_training":False,"test_used":False,"confirmation_panel_used":False,
        "decision":"Keep T-DEED as separate specialized external reference; core models unchanged. H10 complete. Next: SAI-39 combinations and seed43/44 for core configurations."}
    runtime=experiment.runtime
    runtime.preparation.atomic_json(work/"cache-manifest.json",manifests)
    runtime.preparation.atomic_json(work/"analysis.json",analysis)
    if torch.cuda.is_initialized():raise ValueError("Verifier unexpectedly initialized CUDA")
    runtime.preparation.atomic_json(work/"verification.json",{
        "identity":run_id,"all_source_and_checkpoint_hashes_verified":True,"all_clip_caches_verified":True,
        "all_16_half_scores_reconstructed_exactly":True,"all_event_reports_reproduced_exactly":True,
        "no_real_sample_without_support":True,"parity_gate_verified":True,"cuda_initialized":False,"gpu_inference_repeated":False,
        "seconds":time.monotonic()-started,"clip_count":analysis["clip_count"],"cache_bytes":cache_bytes,
        "verifier_sha256":runner.digest(Path(__file__)),
        "artifact_sha256":{name:runner.digest(work/name) for name in ("plan.json","comparison.json","parity.json","budget-ledger.json","cache-manifest.json","analysis.json")}})
    print(f"H10 development verified: {work/'analysis.json'}",flush=True)


if __name__=="__main__":main()
