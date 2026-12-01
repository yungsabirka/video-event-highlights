"""Small GPU acceptance and content-addressed native-video feature caches."""

import json
import time
import tomllib
from pathlib import Path

import av
import torch
import torchvision

from .cache import fingerprint
from .video_models import FrozenVideoExtractor, prepare_video_input, subclip_bounds
from ..data.protocol import sha256, write_json
from ..training.config import local_path
from ..training.state import seed_everything
from ..training.tracking import LocalRun
from ..video.decoder import decode_clip


def read_video_shard(path, entry, identity):
    if sha256(path)!=entry["sha256"]:
        raise ValueError("Video cache checksum mismatch")
    value=torch.load(path,map_location="cpu",weights_only=True)
    if value["key"]!=fingerprint(identity) or value["window"]!=entry["window"]:
        raise ValueError("Video cache identity/window mismatch")
    if tuple(value["features"].shape)!=(identity["subclips"],identity["feature_dim"]) or not torch.isfinite(value["features"]).all():
        raise ValueError("Invalid cached video features")
    if value["target"]!=entry["window"]["target"]:
        raise ValueError("Video cache target mismatch")
    if len(value["subclips"])!=identity["subclips"]:
        raise ValueError("Missing subclip coordinates")
    for sub in value["subclips"]:
        requested=torch.tensor(sub["requested_ms"],dtype=torch.float64)
        actual=torch.tensor(sub["actual_ms"],dtype=torch.float64)
        if requested.numel()!=identity["recipe"][identity["family"]]["frames"] or actual.shape!=requested.shape:
            raise ValueError("Video cache timestamp shape mismatch")
        if not torch.isfinite(actual).all() or (actual.diff()<0).any() or (actual-requested).abs().max()>120:
            raise ValueError("Invalid video cache timestamps")
    return value


def check_video_extractors(root: Path, output: Path):
    seed_everything(42); torch.set_num_threads(2)
    if not torch.cuda.is_available(): raise ValueError("GPU acceptance requires CUDA")
    config_path=root/"configs/video-extractors.toml"
    config=tomllib.loads(config_path.read_text())
    if config["dtype"]!="float32" or config["batch_size"]!=1 or config["device"]!="cuda":
        raise ValueError("Only FP32 batch-one GPU acceptance is implemented")
    if not 1<=config["windows_per_split"]<=4:
        raise ValueError("Acceptance selection must be 1..4 windows per split")
    weights=json.loads((root/"configs/video-weights.json").read_text())
    manifest=root/"experiments/manifests/soccernet-v1"
    videos={r["video_path"]:r for r in json.loads((manifest/"videos.json").read_text())}
    checks=json.loads((manifest/"checks.json").read_text())
    for name in ("configs/task.toml","configs/protocol.toml"):
        if sha256(root/name)!=checks["input_sha256"][name]: raise ValueError("Task/protocol changed")
    for name,digest in checks["output_sha256"].items():
        if sha256(manifest/name)!=digest: raise ValueError("Pilot manifest changed")
    selected=[]
    for split in ("train","valid"):
        selected.extend(json.loads((manifest/f"pilot.{split}.json").read_text())[:config["windows_per_split"]])
    report={"ok":True,"scope":"small_gpu_acceptance_not_full_resource_pilot","models":{},"test_used":False}
    for family in ("x3d_s","slowfast_r50"):
        recipe=config[family]
        identity={"schema_version":1,"family":family,"recipe":config,"weights_sha256":weights[family]["sha256"],
                  "manifest_sha256":sha256(manifest/"checks.json"),"config_sha256":sha256(config_path),
                  "selected":selected,"subclips":config["subclips"],"feature_dim":recipe["feature_dim"],
                  "code_sha256":{name:sha256(root/"src/video_event_highlights"/name)
                                 for name in ("features/video_models.py","features/video_cache.py","video/decoder.py")},
                  "versions":{"torch":str(torch.__version__),"torchvision":str(torchvision.__version__),"av":av.__version__,
                              "pytorchvideo_commit":"2ac6ed361309cb25144636ad82dd8bd6a4970e0c"}}
        key=fingerprint(identity); folder=root/".cache/features"/family/key; folder.mkdir(parents=True,exist_ok=True)
        model=FrozenVideoExtractor(family,local_path(root,weights[family]["path"]),weights[family]["sha256"]).cuda()
        model.train()
        before={name:value.clone() for name,value in model.named_buffers()}
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); started=time.perf_counter()
        entries=[]; reused=(folder/"index.json").exists()
        if reused:
            cached_index=json.loads((folder/"index.json").read_text())
            if cached_index["identity"]!=identity: raise ValueError("Incompatible video cache")
            entries=cached_index["entries"]
        else:
            for i,window in enumerate(selected):
                features=[]; coordinates=[]
                duration=videos[window["video_path"]]["duration_ms"]
                for a,b in subclip_bounds(window["start_ms"],window["end_ms"],recipe,config["subclips"]):
                    clip=decode_clip(root/"SoccerNet/videos-224p"/window["video_path"],a,b,duration,recipe["frames"])
                    inputs=prepare_video_input(clip.frames,config,family)
                    embedding=model(inputs)
                    if embedding.requires_grad: raise ValueError("Extractor retained a gradient graph")
                    features.append(embedding[0])
                    coordinates.append({"start_ms":a,"end_ms":b,"requested_ms":clip.requested_ms,"actual_ms":clip.actual_ms})
                shard={"key":key,"features":torch.stack(features),"target":window["target"],"window":window,"subclips":coordinates}
                path=folder/f"{window['split']}-{i:03d}.pt"; temporary=path.with_suffix('.tmp')
                torch.save(shard,temporary); temporary.replace(path)
                entries.append({"file":path.name,"window":window,"sha256":sha256(path)})
                print(f"{family}: cached {i+1}/{len(selected)} windows",flush=True)
            write_json(folder/"index.json",{"identity":identity,"entries":entries})
        for entry in entries: read_video_shard(folder/entry["file"],entry,identity)
        # Independently recompute the first native subclip with real pretrained weights.
        item=read_video_shard(folder/entries[0]["file"],entries[0],identity)
        window=entries[0]["window"]; sub=item["subclips"][0]
        decoded=decode_clip(root/"SoccerNet/videos-224p"/window["video_path"],sub["start_ms"],sub["end_ms"],videos[window["video_path"]]["duration_ms"],recipe["frames"])
        native=prepare_video_input(decoded.frames,config,family)
        repeated=model(native)[0]
        if not torch.equal(repeated,item["features"][0]): raise ValueError("Repeated video features differ")
        if any(m.training for m in model.modules()) or any(p.requires_grad for p in model.parameters()): raise ValueError("Model not frozen/eval")
        if not all(torch.equal(value,before[name]) for name,value in model.named_buffers()): raise ValueError("BatchNorm state changed")
        torch.cuda.synchronize()
        report["models"][family]={"windows":len(entries),"shape":[config["subclips"],recipe["feature_dim"]],
                                  "input_shapes":[list(x.shape) for x in native] if isinstance(native,list) else list(native.shape),
                                  "cache_key":key,"cache_path":folder.relative_to(root).as_posix(),"reused":reused,
                                  "recomputed_identical":True,"frozen_eval_bn_unchanged":True,
                                  "cuda_peak_allocated_bytes":torch.cuda.max_memory_allocated(),"seconds":time.perf_counter()-started}
        del model,before,native; torch.cuda.empty_cache()
    output.parent.mkdir(parents=True,exist_ok=True); write_json(output,report)
    with LocalRun(root/"runs/mlflow","video-extractors","x3d-slowfast-acceptance") as run:
        run.client.set_tag(run.run_id,"scope",report["scope"])
        run.client.log_artifact(run.run_id,str(output))
    return report
