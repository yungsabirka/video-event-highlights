"""`veh` command line: diagnostics, data preparation, pilots, video analysis and the demo server.

Each sub-command imports its heavy dependencies (torch, PyAV, MLflow, FastAPI)
only when it runs, so ``veh --help`` works in a bare environment.
Relative ``--config``/``--output``/video paths are resolved against ``--project-root``
unless noted otherwise.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

from . import __version__


def _under(root: Path, path: Path | None) -> Path | None:
    """Resolve ``path`` against the project root unless it is absolute."""
    if path is None or path.is_absolute():
        return path
    return root / path


def _print(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


# --- command handlers: each takes parsed args and returns a process exit code ---

def _doctor(args) -> int:
    from .diagnostics import check_environment

    report = check_environment(args.project_root.resolve(), args.models)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["ok"] else 1


def _inspect_data(args) -> int:
    from .data.audit import audit_datasets

    # --output is relative to the current directory here, as in the original command.
    audit_datasets(args.project_root.resolve(), args.output.resolve(), args.probe_workers, args.hash_samples)
    return 0


def _prepare_protocol(args) -> int:
    from .data.protocol import build_protocol

    root = args.project_root.resolve()
    report = build_protocol(root, _under(root, args.output))
    _print({"splits": report["splits"], "pilot": report["pilot"], "status": report["status"]})
    return 0


def _check_clips(args) -> int:
    from .data.validation import validate_decoding

    root = args.project_root.resolve()
    report = validate_decoding(root, _under(root, args.output))
    splits = {split: {name: value for name, value in summary.items() if name != "samples"}
              for split, summary in report["splits"].items()}
    _print({"ok": report["ok"], "errors": report["errors"], "splits": splits})
    return 0 if report["ok"] else 1


def _check_run(args) -> int:
    from .training.config import load_run_config

    root = args.project_root.resolve()
    _, resolved = load_run_config(root, _under(root, args.config).resolve())
    _print({"ok": True, "execution_sha256": resolved["execution_sha256"],
            "input_files": len(resolved["input_sha256"]), "purpose": resolved["run"]["purpose"]})
    return 0


def _run_smoke(args) -> int:
    from .training.smoke import run_smoke

    root = args.project_root.resolve()
    _print(run_smoke(root, _under(root, args.config).resolve(), _under(root, args.output)))
    return 0


def _resource_pilot(args) -> int:
    from .features.resources import resource_pilot

    root = args.project_root.resolve()
    report = resource_pilot(root, _under(root, args.output))
    _print({"ok": report["ok"], "extractors": list(report["extractors"]),
            "heads": list(report["heads"]), "oom": report["oom"]})
    return 0 if report["ok"] else 1


def _check_video_extractors(args) -> int:
    from .features.video_cache import check_video_extractors

    root = args.project_root.resolve()
    _print(check_video_extractors(root, _under(root, args.output)))
    return 0


def _analyse_video(args) -> int:
    from .inference.pipeline import analyse_video

    root = args.project_root.resolve()
    output = _under(root, args.output)
    report = analyse_video(root, _under(root, args.video), output, _under(root, args.config),
                           args.start_seconds, args.duration_seconds)
    _print({"ok": report["ok"], "windows": report["windows"], "events": len(report["events"]),
            "clips": len(report["clips"]), "output": str(output)})
    return 0


def _analyse_goal(args) -> int:
    from .inference.goal import analyse_goal

    root = args.project_root.resolve()
    output = _under(root, args.output)
    report = analyse_goal(root, _under(root, args.video), output, args.system, args.start_seconds,
                          args.duration_seconds, args.device)
    _print({"ok": report["ok"], "system": args.system, "windows": report["windows"],
            "events": len(report["events"]), "clips": len(report["clips"]),
            "threshold": report["thresholds"][0], "seconds": round(report["elapsed_seconds"], 1),
            "output": str(output)})
    return 0


def _train_head(args) -> int:
    from .training.pooling import train_pilot

    root = args.project_root.resolve()
    _print(train_pilot(root, _under(root, args.config), _under(root, args.output)))
    return 0


def _cache_features(args) -> int:
    from .features.cache import build_features

    root = args.project_root.resolve()
    _print(build_features(root, _under(root, args.config), _under(root, args.output)))
    return 0


def _mlflow_ui(args) -> int:
    import os
    import subprocess

    from .training.tracking import ui_command

    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    directory = args.project_root.resolve() / "runs/mlflow"
    directory.mkdir(parents=True, exist_ok=True)
    return subprocess.call(ui_command(directory, args.port))


def _serve(args) -> int:
    import uvicorn

    from .api.app import create_app

    uvicorn.run(create_app(args.project_root.resolve()), host=args.host, port=args.port)
    return 0


# --- parser ---

def _port(value: str) -> int:
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return port


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="veh", description="Local video event detection and highlight extraction.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    def command(name: str, handler: Callable, help: str, config: str | None = None,
                output: str | None = None) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help, description=help)
        sub.add_argument("--project-root", type=Path, default=Path.cwd(),
                         help="Project root with configs/, runs/ and .tools/ (default: current directory)")
        if config:
            sub.add_argument("--config", type=Path, default=Path(config))
        if output:
            sub.add_argument("--output", type=Path, default=Path(output))
        sub.set_defaults(handler=handler)
        return sub

    # Environment and data
    doctor = command("doctor", _doctor, "Check GPU, video tools and library compatibility offline")
    doctor.add_argument("--models", action="store_true", help="Also run GPU forwards with random model weights")
    doctor.add_argument("--output", type=Path, help="Save the diagnostic JSON report (relative to current directory)")
    inspect = command("inspect-data", _inspect_data, "Audit the local SoccerNet and MultiSports candidates",
                      output=".cache/dataset-audit")
    inspect.add_argument("--probe-workers", type=int, choices=range(1, 9), default=4)
    inspect.add_argument("--hash-samples", action="store_true",
                         help="Hash six sampled SoccerNet videos against cached LFS hashes")
    command("prepare-protocol", _prepare_protocol, "Build and validate split and smoke-pilot manifests without decoding",
            output="experiments/manifests/soccernet-v1")
    command("check-clips", _check_clips, "Decode and validate all 96 pilot windows without training",
            output="docs/checks/clips.windows.json")

    # Runs, features and pilots
    command("check-run", _check_run, "Validate run configuration and fingerprint inputs without creating a run",
            config="configs/runs/tracking-smoke.toml")
    smoke = command("run-smoke", _run_smoke, "Verify local MLflow and checkpoint resume with a diagnostic head",
                    config="configs/runs/tracking-smoke.toml")
    smoke.add_argument("--output", type=Path, help="Save a small acceptance report outside run artifacts")
    command("cache-features", _cache_features, "Extract frozen ResNet-18 frame features on the 96-window pilot",
            config="configs/resnet18-cache.toml", output="docs/checks/features.windows.json")
    command("train-pooling", _train_head, "Train the temporal-mean head on the agreed 64/32 pilot",
            config="configs/runs/pooling-pilot.toml", output="docs/checks/pooling-pilot.windows.json")
    command("train-transformer", _train_head, "Train the small temporal head on the shared ResNet pilot cache",
            config="configs/runs/transformer-pilot.toml", output="docs/checks/transformer-pilot.windows.json")
    command("check-video-extractors", _check_video_extractors,
            "Check pretrained X3D-S and SlowFast GPU features on a small pilot",
            output="docs/checks/video-extractors.windows.json")
    command("resource-pilot", _resource_pilot, "Bounded synchronized CUDA resource measurements; no full runs",
            output="docs/checks/resources.windows.json")
    ui = command("mlflow-ui", _mlflow_ui, "Start local MLflow UI in the foreground on 127.0.0.1")
    ui.add_argument("--port", type=_port, default=5000)

    # Video analysis and demo
    analyse = command("analyse-video", _analyse_video, "Detect events in one video and export context clips",
                      config="configs/inference.toml")
    analyse.add_argument("video", type=Path)
    analyse.add_argument("--output", type=Path, required=True, help="New output directory")
    analyse.add_argument("--start-seconds", type=float, default=0.)
    analyse.add_argument("--duration-seconds", type=float)
    goal = command("analyse-goal", _analyse_goal,
                   "Detect goals in one video with a frozen Goal system (video + audio) and export clips")
    goal.add_argument("video", type=Path)
    goal.add_argument("--output", type=Path, required=True, help="New output directory")
    goal.add_argument("--system", choices=("x3d-audio", "fusion"), default="x3d-audio",
                      help="x3d-audio: X3D-S + audio (default); fusion: 4 retrained modules + learned fusion (slower)")
    goal.add_argument("--start-seconds", type=float, default=0.)
    goal.add_argument("--duration-seconds", type=float)
    goal.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    serve = command("serve", _serve, "Start the local demo API and UI")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=_port, default=8000)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return
    raise SystemExit(args.handler(args))
