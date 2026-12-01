"""Score frozen SAI-19 validation candidates with the pinned SoccerNet SDK."""

import argparse
from hashlib import sha256
import importlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import tomllib
from zipfile import ZipFile

import numpy as np

from video_event_highlights.data.protocol import write_json


ROOT = Path(__file__).resolve().parents[1]
SDK_COMMIT = "dbf27e0633a11ea10cec048cbe0ebb8bdf80827b"
SDK_ARCHIVE = ROOT / ".cache/soccernet-sdk-dbf27e0.zip"
SDK_FILES = {
    "__init__.py": "db47db6ae74ac3c85a951b787ee6411f202dc2a39f1c8b4784d54b0f7193fcb8",
    "utils.py": "66110d30b162d8fa48647cb2ea3686d5bb1713c5421a0feda6ac7fb1a462e3ed",
    "Evaluation/utils.py": "ed49ba5755cd34ae4d0b8994e99eddc128ab74cb84e4a46d680654907f4d6382",
    "Evaluation/ActionSpotting.py": "f8cb0025b28d2ed736189fe4670b3a8d4291f4f23a4c0946dfa5db4d2ffa4850",
}


def load_sdk(archive):
    archive = archive.resolve(strict=True)
    package_root = f"SoccerNet-{SDK_COMMIT}"
    with ZipFile(archive) as source:
        for name, expected in SDK_FILES.items():
            data = source.read(f"{package_root}/SoccerNet/{name}")
            if sha256(data).hexdigest() != expected:
                raise ValueError(f"Unexpected SoccerNet SDK source: {name}")

    sys.path.insert(0, str(archive / package_root))
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            module = importlib.import_module("SoccerNet.Evaluation.ActionSpotting")
    finally:
        sys.path.pop(0)
    if not Path(module.__file__).is_relative_to(archive):
        raise ValueError("SoccerNet SDK was imported from outside the pinned archive")
    return module.evaluate


def write_sdk_inputs(directory, videos, truth, predictions):
    """Map each video to its match half and export SDK JSON with half-relative milliseconds."""
    groups = {}
    for video in videos.values():
        groups.setdefault(video["match_id"], []).append(video["half"])
    if any(sorted(halves) != [1, 2] for halves in groups.values()):
        raise ValueError("SDK input requires both halves of every match")
    match_keys = {match: f"game-{i:03d}" for i, match in enumerate(sorted(groups))}
    labels = {match: [] for match in groups}
    scores = {match: [] for match in groups}
    bins = {"annotation": set(), "prediction": set()}
    collisions = {key: 0 for key in bins}

    def location(kind, video_path, label, position):
        video = videos[video_path]
        if not 0 <= position < min(video["duration_ms"], 120 * 60 * 1000):
            raise ValueError(f"SDK position outside video half: {video_path} at {position} ms")
        key = (video_path, label, int(2 * (position / 1000)))
        collisions[kind] += key in bins[kind]
        bins[kind].add(key)
        return video["match_id"], video["half"]

    for label, targets in truth.items():
        for video_path, positions in targets.items():
            for position in positions:
                match, half = location("annotation", video_path, label, position)
                minutes, seconds = divmod(position // 1000, 60)
                labels[match].append({"gameTime": f"{half} - {minutes:02}:{seconds:02}",
                                      "label": label, "position": str(position)})
    for label, rows in predictions.items():
        # The SDK keeps the last prediction in a half/class/time bin.
        for row in sorted(rows, key=lambda candidate: candidate["score"]):
            position = row["timestamp_ms"]
            match, half = location("prediction", row["video"], label, position)
            scores[match].append({"half": str(half), "label": label, "position": str(int(position)),
                                  "confidence": str(row["score"])})

    for match, key in match_keys.items():
        label_dir = directory / "labels" / key
        score_dir = directory / "predictions" / key
        label_dir.mkdir(parents=True)
        score_dir.mkdir(parents=True)
        write_json(label_dir / "Labels-v2.json", {"annotations": labels[match]})
        write_json(score_dir / "results_spotting.json", {"predictions": scores[match]})
    return collisions


def score_sdk(evaluate, directory, classes, metric):
    with np.errstate(divide="ignore", invalid="ignore"):
        result = evaluate(str(directory / "labels"), str(directory / "predictions"),
                          dataset=None, version=2, framerate=2, metric=metric,
                          EVENT_DICTIONARY={name: i for i, name in enumerate(classes)})
    return {"average_map": float(result["a_mAP"]), "per_class": dict(zip(
        classes, map(float, result["a_mAP_per_class"]), strict=True))}


def main():
    import torch

    from evaluate_sai19_spotting import RUN, candidates, digest, load_split, read

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-archive", type=Path, default=SDK_ARCHIVE)
    parser.add_argument("--output", type=Path, default=RUN / "spotting-sdk-validation.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    torch.set_num_threads(2)
    evaluate = load_sdk(args.sdk_archive)
    task = tomllib.loads((ROOT / "configs/task.toml").read_text(encoding="utf-8"))
    plan = read(RUN / "train-valid-plan.json")
    recipe = read(RUN / "spotting-v1/frozen-recipe.json")
    classes = plan["classes"]
    plan_hash = digest(RUN / "train-valid-plan.json")
    if classes != recipe["classes"] or classes != task["task"]["classes"]:
        raise ValueError("Class order differs from frozen SAI-19 recipe")
    if plan_hash != recipe["validation_plan_sha256"]:
        raise ValueError("Validation plan differs from frozen SAI-19 recipe")
    grouped, truth, identity = load_split("valid", plan, task)
    videos = {path: rows[0] for path, rows in grouped.items()}
    scratch_parent = ROOT / ".cache"
    scratch_parent.mkdir(exist_ok=True)
    report = {
        "scope": "four classes, converted annotations, two SAI-19 validation matches",
        "sdk_commit": SDK_COMMIT, "sdk_archive_sha256": digest(args.sdk_archive),
        "validation_plan_sha256": plan_hash, "nms_ms": recipe["nms_ms"],
        "classes": classes, "numpy_version": np.__version__, "models": {},
    }
    for head, settings in recipe["heads"].items():
        predictions, scores_hash = candidates(head, "valid", grouped, classes, identity, recipe["nms_ms"])
        if scores_hash != settings["validation_scores_sha256"]:
            raise ValueError(f"Validation scores differ from frozen SAI-19 recipe: {head}")
        with TemporaryDirectory(dir=scratch_parent) as scratch:
            directory = Path(scratch)
            collisions = write_sdk_inputs(directory, videos, truth, predictions)
            report["models"][head] = {
                "validation_scores_sha256": scores_hash, "collisions_at_2hz": collisions,
                **{metric: score_sdk(evaluate, directory, classes, metric) for metric in ("tight", "loose")},
            }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, sort_keys=True, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
