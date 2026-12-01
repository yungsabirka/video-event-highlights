"""Command line entry point for diagnostics and later video workflows."""

import argparse
import json
from pathlib import Path

from . import __version__


def main() -> None:
    """Show available commands without importing optional ML dependencies."""
    parser = argparse.ArgumentParser(
        prog="veh",
        description="Local video event detection and highlight extraction.",
        epilog="Training, inference and API commands will be added in later tasks.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command")
    doctor = commands.add_parser("doctor", help="Check GPU, video tools and library compatibility offline")
    doctor.add_argument("--models", action="store_true", help="Also run GPU forwards with random model weights")
    doctor.add_argument("--output", type=Path, help="Save the diagnostic JSON report")
    doctor.add_argument("--project-root", type=Path, default=Path.cwd(), help="Project root containing .tools and .cache")
    inspect = commands.add_parser("inspect-data", help="Audit the local SoccerNet and MultiSports candidates")
    inspect.add_argument("--project-root", type=Path, default=Path.cwd())
    inspect.add_argument("--output", type=Path, default=Path(".cache/dataset-audit"))
    inspect.add_argument("--probe-workers", type=int, choices=range(1, 9), default=4)
    inspect.add_argument("--hash-samples", action="store_true", help="Hash six sampled SoccerNet videos against cached LFS hashes")
    protocol = commands.add_parser("prepare-protocol", help="Build and validate split and smoke-pilot manifests without decoding")
    protocol.add_argument("--project-root", type=Path, default=Path.cwd())
    protocol.add_argument("--output", type=Path, default=Path("experiments/manifests/soccernet-v1"))
    decoding = commands.add_parser("check-clips", help="Decode and validate all 96 pilot windows without training")
    decoding.add_argument("--project-root", type=Path, default=Path.cwd())
    decoding.add_argument("--output", type=Path, default=Path("docs/checks/clips.windows.json"))
    run = commands.add_parser("run-smoke", help="Verify local MLflow and checkpoint resume with a diagnostic head")
    run.add_argument("--project-root", type=Path, default=Path.cwd())
    run.add_argument("--config", type=Path, default=Path("configs/runs/tracking-smoke.toml"))
    run.add_argument("--output", type=Path, help="Save a small acceptance report outside run artifacts")
    config_check = commands.add_parser("check-run", help="Validate run configuration and fingerprint inputs without creating a run")
    config_check.add_argument("--project-root", type=Path, default=Path.cwd())
    config_check.add_argument("--config", type=Path, default=Path("configs/runs/tracking-smoke.toml"))
    ui = commands.add_parser("mlflow-ui", help="Start local MLflow UI in the foreground on 127.0.0.1")
    ui.add_argument("--project-root", type=Path, default=Path.cwd())
    ui.add_argument("--port", type=int, default=5000)
    cache = commands.add_parser("cache-features", help="Extract frozen ResNet-18 frame features on the 96-window pilot")
    cache.add_argument("--project-root", type=Path, default=Path.cwd())
    cache.add_argument("--config", type=Path, default=Path("configs/resnet18-cache.toml"))
    cache.add_argument("--output", type=Path, default=Path("docs/checks/features.windows.json"))
    pilot = commands.add_parser("train-pooling", help="Train the temporal-mean head on the agreed 64/32 pilot")
    pilot.add_argument("--project-root", type=Path, default=Path.cwd())
    pilot.add_argument("--config", type=Path, default=Path("configs/runs/pooling-pilot.toml"))
    pilot.add_argument("--output", type=Path, default=Path("docs/checks/pooling-pilot.windows.json"))
    transformer = commands.add_parser("train-transformer", help="Train the small temporal head on the shared ResNet pilot cache")
    transformer.add_argument("--project-root", type=Path, default=Path.cwd())
    transformer.add_argument("--config", type=Path, default=Path("configs/runs/transformer-pilot.toml"))
    transformer.add_argument("--output", type=Path, default=Path("docs/checks/transformer-pilot.windows.json"))
    analyse = commands.add_parser("analyse-video", help="Pilot prototype: detect events and export context clips for one video")
    analyse.add_argument("video", type=Path)
    analyse.add_argument("--project-root", type=Path, default=Path.cwd())
    analyse.add_argument("--config", type=Path, default=Path("configs/inference.toml"))
    analyse.add_argument("--output", type=Path, required=True, help="New output directory")
    analyse.add_argument("--start-seconds", type=float, default=0.)
    analyse.add_argument("--duration-seconds", type=float)
    video_models = commands.add_parser("check-video-extractors", help="Check pretrained X3D-S and SlowFast GPU features on a small pilot")
    video_models.add_argument("--project-root", type=Path, default=Path.cwd())
    video_models.add_argument("--output", type=Path, default=Path("docs/checks/video-extractors.windows.json"))
    resources = commands.add_parser("resource-pilot", help="Bounded synchronized CUDA resource measurements; no full runs")
    resources.add_argument("--project-root", type=Path, default=Path.cwd())
    resources.add_argument("--output", type=Path, default=Path("docs/checks/resources.windows.json"))
    args = parser.parse_args()
    if args.command == "doctor":
        from .diagnostics import check_environment

        report = check_environment(args.project_root.resolve(), args.models)
        text = json.dumps(report, indent=2, ensure_ascii=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text)
        raise SystemExit(0 if report["ok"] else 1)
    elif args.command == "inspect-data":
        from .data.audit import audit_datasets

        audit_datasets(args.project_root.resolve(), args.output.resolve(), args.probe_workers, args.hash_samples)
    elif args.command == "prepare-protocol":
        from .data.protocol import build_protocol

        root = args.project_root.resolve()
        output = args.output if args.output.is_absolute() else root / args.output
        report = build_protocol(root, output)
        print(json.dumps({"splits": report["splits"], "pilot": report["pilot"],
                          "status": report["status"]}, ensure_ascii=False, indent=2))
    elif args.command == "check-clips":
        from .data.validation import validate_decoding

        root = args.project_root.resolve()
        output = args.output if args.output.is_absolute() else root / args.output
        report = validate_decoding(root, output)
        print(json.dumps({"ok": report["ok"], "errors": report["errors"],
                          "splits": {k: {name: value for name, value in v.items() if name != "samples"}
                                     for k, v in report["splits"].items()}}, indent=2))
        raise SystemExit(0 if report["ok"] else 1)
    elif args.command == "check-run":
        from .training.config import load_run_config

        root = args.project_root.resolve()
        filename = args.config if args.config.is_absolute() else root / args.config
        _, resolved = load_run_config(root, filename.resolve())
        print(json.dumps({"ok": True, "execution_sha256": resolved["execution_sha256"],
                          "input_files": len(resolved["input_sha256"]),
                          "purpose": resolved["run"]["purpose"]}, indent=2))
    elif args.command == "run-smoke":
        from .training.smoke import run_smoke

        root = args.project_root.resolve()
        config = args.config if args.config.is_absolute() else root / args.config
        output = args.output if args.output is None or args.output.is_absolute() else root / args.output
        print(json.dumps(run_smoke(root, config.resolve(), output), indent=2))
    elif args.command == "resource-pilot":
        from .features.resources import resource_pilot

        root = args.project_root.resolve()
        output = args.output if args.output.is_absolute() else root / args.output
        report = resource_pilot(root, output)
        print(json.dumps({"ok": report["ok"], "extractors": list(report["extractors"]), "heads": list(report["heads"]), "oom": report["oom"]}, indent=2))
        raise SystemExit(0 if report["ok"] else 1)
    elif args.command == "check-video-extractors":
        from .features.video_cache import check_video_extractors

        root = args.project_root.resolve()
        output = args.output if args.output.is_absolute() else root / args.output
        print(json.dumps(check_video_extractors(root, output), indent=2))
    elif args.command == "analyse-video":
        from .inference.pipeline import analyse_video

        root = args.project_root.resolve()
        config = args.config if args.config.is_absolute() else root / args.config
        output = args.output if args.output.is_absolute() else root / args.output
        video = args.video if args.video.is_absolute() else root / args.video
        report = analyse_video(root, video, output, config, args.start_seconds, args.duration_seconds)
        print(json.dumps({"ok": report["ok"], "windows": report["windows"], "events": len(report["events"]),
                          "clips": len(report["clips"]), "output": str(output)}, indent=2))
    elif args.command in ("train-pooling", "train-transformer"):
        from .training.pooling import train_pilot

        root = args.project_root.resolve()
        config = args.config if args.config.is_absolute() else root / args.config
        output = args.output if args.output.is_absolute() else root / args.output
        print(json.dumps(train_pilot(root, config, output), indent=2))
    elif args.command == "cache-features":
        from .features.cache import build_features

        root = args.project_root.resolve()
        config = args.config if args.config.is_absolute() else root / args.config
        output = args.output if args.output.is_absolute() else root / args.output
        print(json.dumps(build_features(root, config, output), indent=2))
    elif args.command == "mlflow-ui":
        import os
        import subprocess
        from .training.tracking import ui_command

        if not 1 <= args.port <= 65535:
            parser.error("--port must be between 1 and 65535")
        os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
        directory = args.project_root.resolve() / "runs/mlflow"
        directory.mkdir(parents=True, exist_ok=True)
        raise SystemExit(subprocess.call(ui_command(directory, args.port)))
    else:
        parser.print_help()
