"""Manual H10 full calibration/development inference, FP32, resumable per clip."""
import argparse
import gc
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

import run_sai_tdeed_probe as probe
import tdeed_reference_runtime as runtime
from evaluate_quality_threshold_transfer import evaluate, fit
from evaluate_sai19_validation_postprocessing import summarize
from video_event_highlights.inference.temporal_suppression import suppress
from video_event_highlights.inference.tdeed import ClipStream, OverlapScores, clip_starts, sample_count

ROOT, runner = runtime.ROOT, probe.runner
WORK = ROOT / "runs/sai-tdeed-development"
BUDGET = ROOT / "configs/tdeed-development-budget.json"


def prepare():
    verified, resource_plan = probe.prepare()
    resource_verification = runtime.read_json(probe.WORK / "verification.json")
    for name, sha in resource_verification["artifact_sha256"].items():
        if runner.digest(probe.WORK / name) != sha:
            raise ValueError("Verified H10 resource artifact changed")
    if resource_verification["identity"] != probe.identity(resource_plan):
        raise ValueError("Resource probe protocol changed")
    resource = runtime.read_json(probe.WORK / "summary.json")
    if resource["cases"]["fp32"]["outcome"] != "complete":
        raise ValueError("The FP32 full-size resource control must succeed first")
    parent_path = ROOT / "runs/sai-backbone-full/plan.json"
    parent = runtime.read_json(parent_path)
    excluded = set(runtime.read_json(ROOT / "experiments/manifests/quality-cycle/confirmation-valid.json")["matches"])
    rows = {}
    for split in ("calibration", "assessment"):
        rows[split] = []
        for video in parent["half_order"][split]:
            source = parent["validation_rows"][split][video][0]
            row = {k: source[k] for k in ("video_path", "duration_ms", "bytes", "source_mtime_ns", "match_id", "split")}
            if row["split"] != "valid" or row["match_id"] in excluded:
                raise ValueError("Only the existing calibration/development panel is allowed")
            path = ROOT / resource_plan["dataset_root"] / video
            if path.stat().st_size != row["bytes"] or path.stat().st_mtime_ns != row["source_mtime_ns"]:
                raise ValueError("Development source changed")
            row.update(samples=sample_count(row["duration_ms"]))
            row["clips"] = len(clip_starts(row["samples"]))
            rows[split].append(row)
    if [len(rows[s]) for s in ("calibration", "assessment")] != [4, 12]:
        raise ValueError("Expected two calibration and six development matches")
    budget = runtime.read_json(BUDGET)
    if (budget["precision"], budget["clip_frames"], budget["hop_frames"], budget["pad_frames"], budget["sample_step_ms"], budget["size_wh"], budget["smooth_radius"]) != ("fp32",100,50,5,480,[398,224],0):
        raise ValueError("Unsupported frozen T-DEED input/evaluation contract")
    paths = [Path(__file__), BUDGET, ROOT / "src/video_event_highlights/inference/tdeed.py",
             ROOT / "tests/test_tdeed_stream.py", ROOT / "scripts/tdeed_reference_runtime.py",
             ROOT / "scripts/run_sai19.py", ROOT / "scripts/run_sai_tdeed_probe.py",
             ROOT / "scripts/evaluate_quality_threshold_transfer.py",
             ROOT / "scripts/evaluate_sai19_validation_postprocessing.py",
             ROOT / "scripts/evaluate_sai19_spotting.py",
             ROOT / "src/video_event_highlights/evaluation/spotting.py",
             ROOT / "src/video_event_highlights/inference/temporal_suppression.py",
             parent_path, probe.WORK / "plan.json", probe.WORK / "verification.json",
             probe.WORK / "fp32.json", probe.WORK / "input.json"]
    plan = {"hypothesis": "H10", "phase": "external_FP32_full_development", "budget": budget,
            "preparation": verified[-1], "rows": rows, "truth": parent["truth"], "deltas": parent["deltas"],
            "dataset_root": resource_plan["dataset_root"], "environment": resource_plan["environment"],
            "torch": resource_plan["torch"], "expected_gpu": resource_plan["expected_gpu"],
            "primary": "Video-only Goal, native 480ms actual-PTS grid, no smoothing, hard NMS4s; same LOMO max_1_fp_per_match on six development matches",
            "additional": "Thresholds fitted on two calibration matches and transferred unchanged; fixed0.5; local tight AP, other existing FP policies",
            "boundaries": "5 raw black frames at start, black tail only; exclude padded source predictions and non-real destinations before overlap average. Interior displacement matches official t-round(d), local clamp and classwise max",
            "support": "Number of clips covering each real destination, even when no source votes for it; all real samples must have support",
            "parity_gate": "Adapter input SHA equals completed resource probe at sample125; FP32 probability <=1e-6 and displacement <=1e-4 abs difference before full-video inference",
            "limitations": "External football model differs in training budget; these matches belong to author-validation used for checkpoint selection. No claim of independent author generalization. Native grid/no smoothing differs from our cached 1s/smooth3 controls",
            "new_training": False, "audio_used": False, "test_used": False, "confirmation_panel_used": False,
            "provenance": {path.relative_to(ROOT).as_posix(): runner.digest(path) for path in paths}}
    return verified, plan


def tensor_record(clip):
    return {"start": clip["start"], "indices": torch.from_numpy(clip["indices"].copy()),
            "actual_ms": torch.from_numpy(clip["actual_ms"].copy())}


@torch.inference_mode()
def predict(model, pixels):
    x = torch.from_numpy(pixels).permute(0,3,1,2).contiguous()[None].to(device="cuda",dtype=torch.float32)
    output, _ = model(x, inference=True, augment_inference=False)
    logits, displacement = output["im_feat"].float().cpu(), output["displ_feat"].float().cpu()
    if logits.shape != (1,100,18) or displacement.shape != (1,100) or not torch.isfinite(logits).all() or not torch.isfinite(displacement).all():
        raise ValueError("Invalid full-clip model output")
    return logits.softmax(-1)[0], displacement[0]


def parity_gate(model, plan, guard, run_id):
    path = WORK / "parity.json"
    if path.exists():
        if runtime.read_json(path)["identity"] != run_id or not runtime.read_json(path)["passed"]:
            raise ValueError("Invalid saved parity gate")
        return
    guard.check(boundary=True)
    row = plan["rows"]["calibration"][0]
    with ClipStream(ROOT / plan["dataset_root"] / row["video_path"], row["duration_ms"], starts=[125]) as stream:
        _, clip = next(iter(stream))
    tensor = torch.from_numpy(clip["pixels"]).permute(0,3,1,2).contiguous()[None]
    import hashlib
    pixel_sha = hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
    reference_input = runtime.read_json(probe.WORK / "input.json")
    if pixel_sha != reference_input["input_sha256"] or not np.allclose(clip["actual_ms"], reference_input["actual_ms"], atol=1e-7, rtol=0):
        raise ValueError("New adapter does not reproduce resource-probe pixels and PTS")
    probabilities, displacement = predict(model, clip["pixels"])
    reference = runtime.read_json(probe.WORK / "fp32.json")["outputs"]
    p_error = float(np.max(np.abs(probabilities.numpy() - np.asarray(reference["class_probabilities"]))))
    d_error = float(np.max(np.abs(displacement.numpy() - np.asarray(reference["displacement_frames"]))))
    if p_error > 1e-6 or d_error > 1e-4:
        raise ValueError(f"GPU adapter parity failed: probability={p_error}, displacement={d_error}")
    runner.atomic_json(path, {"identity": run_id, "passed": True, "input_sha256": pixel_sha,
                            "max_abs_probability": p_error, "max_abs_displacement": d_error})
    print("H10 full-video adapter parity passed", flush=True)


def validate_record(record, run_id, row, number):
    if record["identity"] != run_id or record["video"] != row["video_path"] or record["number"] != number or record["start"] != clip_starts(row["samples"])[number]:
        raise ValueError("Clip checkpoint identity/order changed")


def half(model, plan, split, half_index, guard, run_id):
    row = plan["rows"][split][half_index]
    folder = WORK / "cache" / split / f"{half_index:02}"
    final = folder / "scores.pt"
    if final.exists():
        saved = runner.load_tensor(final)
        if saved["identity"] != run_id or saved["video"] != row["video_path"] or saved["scores"].shape != (row["samples"],18) or not (saved["support"] > 0).all():
            raise ValueError("Invalid completed-half checkpoint")
        return final
    aggregate = OverlapScores(row["samples"])
    first = 0
    while (folder / f"clip-{first:05}.pt").exists():
        guard.check()
        record = runner.load_tensor(folder / f"clip-{first:05}.pt")
        validate_record(record,run_id,row,first); aggregate.add(record); first += 1
    if list(folder.glob("clip-*.pt")) and len(list(folder.glob("clip-*.pt"))) != first:
        raise ValueError("Clip cache contains a gap or an unexpected file")
    if first < row["clips"]:
        with ClipStream(ROOT / plan["dataset_root"] / row["video_path"], row["duration_ms"], first_clip=first) as stream:
            iterator = iter(stream)
            for expected in range(first,row["clips"]):
                guard.check(boundary=True)
                started = time.monotonic(); number, clip = next(iterator); decode_seconds = time.monotonic()-started
                if number != expected: raise ValueError("Unexpected clip sequence")
                torch.cuda.synchronize(); started = time.monotonic()
                probabilities, displacement = predict(model,clip["pixels"])
                torch.cuda.synchronize(); inference_seconds = time.monotonic()-started
                record = {"identity":run_id,"video":row["video_path"],"number":number,**tensor_record(clip),
                          "probabilities":probabilities,"displacement":displacement,
                          "decode_seconds":decode_seconds,"inference_seconds":inference_seconds,
                          "gpu_snapshot":probe.gpu_snapshot() if number % 16 == 0 else None}
                guard.cache_write(folder / f"clip-{number:05}.pt",record)
                aggregate.add(record)
                print(f"H10 {split} half {half_index+1}/{len(plan['rows'][split])}: clip {number+1}/{row['clips']}",flush=True)
    scores = aggregate.finish()
    guard.cache_write(final,{"identity":run_id,"video":row["video_path"],"scores":torch.from_numpy(scores),
                             "actual_ms":torch.from_numpy(aggregate.timestamps),"support":torch.from_numpy(aggregate.support),
                             "clips":aggregate.clips})
    return final


def candidates(plan, split):
    predictions=[]
    for index,row in enumerate(plan["rows"][split]):
        path=WORK/"cache"/split/f"{index:02}"/"scores.pt";saved=runner.load_tensor(path)
        times=saved["actual_ms"].numpy();scores=saved["scores"][:,3].numpy()
        for point,score in suppress(times,scores,plan["budget"]["nms_ms"]):
            predictions.append({"class":"Goal","video":row["video_path"],"timestamp_ms":float(times[point]),"score":score})
    return predictions


def compare(plan):
    calibration,development=(candidates(plan,s) for s in ("calibration","assessment"))
    truth=plan["truth"]["assessment"]
    by_video={r["video_path"]:r["match_id"] for r in plan["rows"]["assessment"]}
    folds={}
    for match in sorted(set(by_video.values())):
        fit_truth={v:t for v,t in truth.items() if by_video[v]!=match}
        hold_truth={v:t for v,t in truth.items() if by_video[v]==match}
        thresholds=fit([p for p in development if by_video[p["video"]]!=match],fit_truth,5)
        held=[p for p in development if by_video[p["video"]]==match]
        folds[match]={key:{"threshold":value,**evaluate(held,hold_truth,value)} for key,value in thresholds.items()}
    totals={policy:{key:sum(f[policy][key] for f in folds.values()) for key in ("tp","fp","fn")} for policy in next(iter(folds.values()))}
    ap=summarize({"Goal":development},{"Goal":truth},{"Goal":2.},plan["deltas"],by_video)["local_tight_average_map"]
    thresholds={**fit(calibration,plan["truth"]["calibration"],2),"fixed_0_5":.5}
    transfer={key:{"threshold":value,"counts":evaluate(development,truth,value),
                   "summary":summarize({"Goal":development},{"Goal":truth},{"Goal":value},plan["deltas"],by_video)} for key,value in thresholds.items()}
    return {"video_only":{"totals":totals,"folds":folds,"local_tight_ap":ap},"calibration_transfer":transfer}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group();action.add_argument("--prepare",action="store_true");action.add_argument("--resume",action="store_true")
    parser.add_argument("--session-minutes",type=float);args=parser.parse_args()
    if not args.prepare and (args.session_minutes is None or not math.isfinite(args.session_minutes) or args.session_minutes<=0):
        parser.error("Specify positive --session-minutes")
    runner.torch=torch;torch.set_num_threads(1);verified,plan=prepare();WORK.mkdir(parents=True,exist_ok=True)
    with runner.locked_session(WORK,args.resume),runtime.preparation.session_lock():
        runner.frozen_json(WORK/"plan.json",plan);run_id=probe.identity(plan)
        if args.prepare:
            print(f"H10 full-development prepared without CUDA: {WORK/'plan.json'}");return
        report=WORK/"comparison.json"
        if report.exists():
            if runtime.read_json(report)["identity"]!=run_id:raise ValueError("Wrong completed comparison identity")
            print(f"Already complete: {report}");return
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8";torch.manual_seed(42);torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
        if not torch.cuda.is_available() or torch.cuda.get_device_name()!=plan["expected_gpu"]:raise ValueError("Approved GPU unavailable")
        guard=runner.Budget(plan["budget"],args.session_minutes,work=WORK,budget_file=BUDGET);model=None
        try:
            guard.check(boundary=True);model=runtime.build_cpu_model(verified).cuda().eval()
            parity_gate(model,plan,guard,run_id)
            files=[]
            for split in ("calibration","assessment"):
                for index in range(len(plan["rows"][split])):
                    guard.check(boundary=True);path=half(model,plan,split,index,guard,run_id)
                    files.append({"path":path.relative_to(ROOT).as_posix(),"sha256":runner.digest(path)})
            guard.check(boundary=True)
            result=compare(plan)
            charged=guard.prior+time.monotonic()-guard.started
            source_seconds=sum(row["duration_ms"]/1000 for rows in plan["rows"].values() for row in rows)
            runner.atomic_json(report,{"identity":run_id,"results":result,"score_files":files,
                "checkpoint_sha256":verified[-1]["checkpoint_sha256"],"new_training":False,"audio_used":False,
                "test_used":False,"confirmation_panel_used":False,"charged_seconds_at_report":charged,
                "source_seconds":source_seconds,"source_seconds_per_charged_second":source_seconds/charged,
                "timing_scope":"Cumulative active budget includes parity, inference, cached I/O, aggregation, evaluation; excludes preflight/imports and pauses",
                "current_session_peak_cuda_allocated_bytes":torch.cuda.max_memory_allocated(),
                "current_session_peak_cuda_reserved_bytes":torch.cuda.max_memory_reserved()})
            print(f"H10 development complete: {report}",flush=True)
        except runner.StopRun as error:print(str(error),flush=True)
        finally:
            if model is not None:model.cpu()
            gc.collect();torch.cuda.empty_cache();guard.close()


if __name__=="__main__":main()
