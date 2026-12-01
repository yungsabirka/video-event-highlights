"""Offline environment smoke checks; never downloads weights or reads datasets."""

import gc
import importlib.metadata
import json
import platform
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def check_environment(root: Path, models: bool = False) -> dict:
    """Return machine-readable checks, keeping failures visible per component."""
    result = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "checks": {},
        "packages": {},
        "purpose": "Environment smoke test, not an experiment or resource benchmark",
    }

    def run_check(name, callback):
        try:
            result["checks"][name] = {"ok": True, "details": callback()}
        except Exception as error:
            result["checks"][name] = {
                "ok": False, "error": f"{type(error).__name__}: {error}"
            }

    for package in ("torch", "torchvision", "pytorchvideo", "numpy", "opencv-python-headless", "av"):
        try:
            result["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result["packages"][package] = None

    def cuda_check():
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; GPU smoke test cannot pass")
        x = torch.ones((32, 32), device="cuda", requires_grad=True)
        y = (x @ x).sum()
        y.backward()
        torch.cuda.synchronize()
        if y.item() != 32768 or not torch.isfinite(x.grad).all().item():
            raise RuntimeError("Unexpected GPU arithmetic/gradient result")
        return {
            "gpu": torch.cuda.get_device_name(0),
            "cuda_runtime": torch.version.cuda,
            "capability": list(torch.cuda.get_device_capability(0)),
            "compiled_architectures": torch.cuda.get_arch_list(),
            "total_vram_bytes": torch.cuda.get_device_properties(0).total_memory,
            "forward_backward": "passed",
        }

    run_check("cuda", cuda_check)

    def transforms_check():
        import torch
        from pytorchvideo.transforms import Normalize, UniformTemporalSubsample

        clip = torch.zeros(3, 8, 16, 16)
        sampled = UniformTemporalSubsample(4)(clip)
        transformed = Normalize((0.45,) * 3, (0.225,) * 3)(sampled)
        if tuple(transformed.shape) != (3, 4, 16, 16):
            raise RuntimeError("Unexpected transformed clip shape")
        return {"shape": list(transformed.shape)}

    run_check("pytorchvideo_transforms", transforms_check)

    def video_check():
        import av
        import cv2

        tools = {}
        for name in ("ffmpeg", "ffprobe"):
            local = root / f".tools/ffmpeg/bin/{name}.exe"
            executable = str(local) if local.is_file() else shutil.which(name)
            if not executable:
                raise RuntimeError(f"{name} not found in project tools or PATH")
            tools[name] = executable
        version = subprocess.check_output(
            [tools["ffmpeg"], "-version"], text=True, timeout=30
        ).splitlines()[0]
        cache = root / ".cache/diagnostics"
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache, prefix="video-") as folder:
            video = Path(folder) / "synthetic.mp4"
            subprocess.run(
                [tools["ffmpeg"], "-hide_banner", "-loglevel", "error", "-y",
                 "-f", "lavfi", "-i", "testsrc=size=64x64:rate=8", "-t", "1",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video)],
                check=True, capture_output=True, timeout=60,
            )
            metadata = json.loads(subprocess.check_output(
                [tools["ffprobe"], "-v", "error", "-show_streams", "-show_format",
                 "-of", "json", str(video)], text=True, timeout=30,
            ))
            with av.open(str(video)) as container:
                frames = list(container.decode(video=0))
                timestamps = [float(frame.time) for frame in frames]
            capture = cv2.VideoCapture(str(video))
            try:
                ok, frame = capture.read()
            finally:
                capture.release()
            if len(frames) != 8 or not ok or frame.shape[:2] != (64, 64):
                raise RuntimeError("Synthetic video failed decoding/shape check")
            if timestamps != sorted(timestamps) or timestamps[0] != 0:
                raise RuntimeError("Unexpected decoded timestamps")
            return {
                "ffmpeg": version, "executables": tools,
                "codec": metadata["streams"][0]["codec_name"],
                "frames_pyav": len(frames), "opencv_first_frame": list(frame.shape),
                "timestamps_s": timestamps, "synthetic_only": True,
            }

    run_check("video", video_check)

    if models:
        def model_check(name):
            import torch
            from pytorchvideo.models.hub import slowfast_r50, x3d_s
            from torchvision.models import resnet18

            builders = {
                "resnet18": lambda: resnet18(weights=None),
                "x3d_s": lambda: x3d_s(pretrained=False),
                "slowfast_r50": lambda: slowfast_r50(pretrained=False),
            }
            model = builders[name]().eval().cuda()
            try:
                if name == "resnet18":
                    inputs = torch.zeros(1, 3, 224, 224, device="cuda")
                elif name == "x3d_s":
                    inputs = torch.zeros(1, 3, 13, 160, 160, device="cuda")
                else:
                    inputs = [torch.zeros(1, 3, t, 224, 224, device="cuda") for t in (8, 32)]
                with torch.inference_mode():
                    output = model(inputs)
                torch.cuda.synchronize()
                expected = (1, 1000 if name == "resnet18" else 400)
                if tuple(output.shape) != expected or not torch.isfinite(output).all().item():
                    raise RuntimeError(f"Invalid output shape/values: {output.shape}")
                return {"output_shape": list(output.shape), "weights": "random; no download"}
            finally:
                del model
                gc.collect()
                torch.cuda.empty_cache()

        for name in ("resnet18", "x3d_s", "slowfast_r50"):
            run_check(name, lambda name=name: model_check(name))

    result["ok"] = all(check["ok"] for check in result["checks"].values())
    return result
