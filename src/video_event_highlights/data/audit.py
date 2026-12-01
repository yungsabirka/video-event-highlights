"""Read-only inventory and bounded media checks for the two local candidate datasets."""

import hashlib
import json
import pickle
import re
import shutil
import subprocess
import tarfile
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path, PurePosixPath

import av
import numpy as np


class AnnotationUnpickler(pickle.Unpickler):
    """Read the known annotation schema without importing arbitrary pickle globals."""

    def find_class(self, module, name):
        allowed = {
            ("numpy", "dtype"): np.dtype,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
            ("numpy._core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Unexpected annotation global: {module}.{name}")
        return allowed[module, name]


def load_annotations(path):
    with path.open("rb") as stream:
        return AnnotationUnpickler(stream).load()


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_group(video_id):
    """Infer an upstream source identifier from the documented-looking clip name."""
    return re.sub(r"_c\d+$", "", video_id)


def intersections(groups):
    names = list(groups)
    return {
        f"{left}/{right}": sorted(groups[left] & groups[right])
        for i, left in enumerate(names) for right in names[i + 1:]
    }


def compare_soccer_splits(base, reference):
    if not (reference / "provenance.json").exists():
        return {"status": "reference not fetched"}
    result = {"status": "compared", "provenance": json.loads((reference / "provenance.json").read_text()), "splits": {}}
    for split, title in (("train", "Train"), ("valid", "Valid"), ("test", "Test")):
        path = reference / f"SoccerNetGames{title}.json"
        official = json.loads(path.read_text(encoding="utf-8"))
        expected = {f"{league}/{season}/{match}" for league, seasons in official.items() for season, matches in seasons.items() for match in matches}
        local = json.loads((base / f"{split}.json").read_text(encoding="utf-8"))
        actual = {str(PurePosixPath(row["inputs"][0]["path"]).parent) for row in local["data"]}
        result["splits"][split] = {"official_matches": len(expected), "missing": sorted(expected - actual), "extra": sorted(actual - expected), "reference_sha256": sha256(path)}
    return result


def probe(path, executable):
    try:
        completed = subprocess.run(
            [str(executable), "-v", "error", "-select_streams", "v:0",
             "-show_entries", "format=duration,start_time:stream=codec_name,width,height,avg_frame_rate,r_frame_rate,nb_frames,time_base,start_time",
             "-of", "json", str(path)],
            capture_output=True, text=True, check=True, timeout=30,
        )
        obj = json.loads(completed.stdout)
        stream = obj["streams"][0]
        rate = stream.get("avg_frame_rate", "0/0")
        if rate in ("0/0", "0"):
            rate = stream["r_frame_rate"]
        return {
            "ok": True, "duration_s": float(obj["format"]["duration"]),
            "fps": float(Fraction(rate)), "width": stream["width"],
            "height": stream["height"], "codec": stream["codec_name"],
            "nb_frames": int(stream["nb_frames"]) if stream.get("nb_frames", "N/A") != "N/A" else None,
            "time_base": stream.get("time_base"),
        }
    except Exception as error:
        return {"ok": False, "error": f"{type(error).__name__}: {error}"}


def sample_decode(path, duration):
    """Decode frames near the beginning, middle and end; not a full-file integrity scan."""
    points = [0, duration / 2, max(0, duration - 1)]
    decoded = []
    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            origin = (stream.start_time or 0) * float(stream.time_base)
            for target in points:
                container.seek(int((target + origin) / float(stream.time_base)), stream=stream)
                found = []
                for frame in container.decode(stream):
                    timestamp = float(frame.time) - origin
                    if timestamp + 0.000001 >= target:
                        found.append(timestamp)
                        if len(found) == 3:
                            break
                if not found:
                    raise ValueError(f"No frame at requested time {target}")
                decoded.append({"requested_s": target, "decoded_s": found})
        return {"ok": True, "windows": decoded}
    except Exception as error:
        return {"ok": False, "error": f"{type(error).__name__}: {error}", "windows": decoded}


def stats(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {}
    return {"min": float(values.min()), "median": float(np.median(values)), "max": float(values.max())}


def audit_soccer(root, output, ffprobe, workers, hash_samples):
    base = root / "SoccerNet/videos-224p"
    rows, splits, labels, hashes = {}, {}, None, {}
    for split in ("train", "valid", "test"):
        path = base / f"{split}.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        hashes[split] = sha256(path)
        current_labels = manifest["labels"]["action"]["labels"]
        if labels is not None and labels != current_labels:
            raise ValueError("SoccerNet manifests disagree about classes")
        labels = current_labels
        duplicates, invalid = [], []
        paths, matches, counts = set(), set(), Counter()
        for row in manifest["data"]:
            rel = row["inputs"][0]["path"]
            if rel in rows:
                duplicates.append(rel)
            paths.add(rel)
            matches.add(str(PurePosixPath(rel).parent))
            rows[rel] = {"split": split, "events": row["events"]}
            for event in row["events"]:
                counts[event["label"]] += 1
                if event["label"] not in labels or event.get("head") != "action" or event["position_ms"] < 0:
                    invalid.append({"path": rel, "event": event})
        splits[split] = {
            "videos": len(paths), "matches": len(matches), "events": sum(counts.values()),
            "class_counts": dict(counts), "duplicate_paths": duplicates,
            "invalid_events": invalid, "groups": matches, "paths": paths,
            "manifest_hf_commit": manifest.get("hf_commit"),
        }
    files = {p.relative_to(base).as_posix(): p for p in base.rglob("*.mkv")}
    missing, extra = sorted(set(rows) - files.keys()), sorted(files.keys() - set(rows))
    print(f"SoccerNet: probing headers of {len(files)} videos", flush=True)
    ordered = sorted(files)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        probes = dict(zip(ordered, pool.map(lambda rel: probe(files[rel], ffprobe), ordered)))
    out_of_bounds = []
    for rel, row in rows.items():
        if probes.get(rel, {}).get("ok"):
            for event in row["events"]:
                if event["position_ms"] / 1000 > probes[rel]["duration_s"]:
                    out_of_bounds.append({"path": rel, "position_ms": event["position_ms"]})
    samples = []
    for split, info in splits.items():
        candidates = sorted(info["paths"] & files.keys())
        chosen = [candidates[0], candidates[len(candidates) // 2 + 1]]
        for rel in dict.fromkeys(chosen):
            p = probes[rel]
            row = {"path": rel, "split": split, "probe": p}
            if p["ok"]:
                row["decode"] = sample_decode(files[rel], p["duration_s"])
            cache = base / ".cache/huggingface/download" / (rel + ".metadata")
            if hash_samples:
                row["sha256"] = sha256(files[rel])
                if cache.exists():
                    lines = cache.read_text().splitlines()
                    row["download_revision"] = lines[0]
                    row["cached_etag"] = lines[1]
                    row["matches_cached_lfs_sha256"] = row["sha256"] == lines[1] if len(lines[1]) == 64 else None
            samples.append(row)
    successful = [p for p in probes.values() if p["ok"]]
    report = {
        "files": len(files), "bytes": sum(p.stat().st_size for p in files.values()),
        "labels": labels, "manifest_sha256": hashes, "splits": {},
        "missing_files": missing, "unreferenced_files": extra,
        "match_overlap": intersections({k: v["groups"] for k, v in splits.items()}),
        "file_overlap": intersections({k: v["paths"] for k, v in splits.items()}),
        "probe_failures": {k: v for k, v in probes.items() if not v["ok"]},
        "durations_s": stats([p["duration_s"] for p in successful]),
        "total_hours_from_headers": sum(p["duration_s"] for p in successful) / 3600,
        "fps_counts": dict(Counter(str(p["fps"]) for p in successful)),
        "resolution_counts": dict(Counter(f'{p["width"]}x{p["height"]}' for p in successful)),
        "events_after_duration": out_of_bounds, "samples": samples,
        "official_split_comparison": compare_soccer_splits(base, output / "reference"),
        "matches_without_two_halves": {
            match: sorted(PurePosixPath(p).name for p in files if str(PurePosixPath(p).parent) == match)
            for match in set().union(*(v["groups"] for v in splits.values()))
            if {PurePosixPath(p).name for p in files if str(PurePosixPath(p).parent) == match} != {"1_224p.mkv", "2_224p.mkv"}
        },
    }
    for split, info in splits.items():
        report["splits"][split] = {k: v for k, v in info.items() if k not in ("groups", "paths")}
        report["splits"][split]["hours_from_headers"] = sum(probes[p]["duration_s"] for p in info["paths"] if probes.get(p, {}).get("ok")) / 3600
    (output / "soccer_headers.json").write_text(json.dumps(probes, indent=2), encoding="utf-8")
    return report


def audit_multisports(root, output, ffprobe):
    base = root / "data/SportsAction/data"
    gt = load_annotations(base / "trainval/multisports_GT.pkl")
    test = load_annotations(base / "test/multisports_test.pkl")
    half = load_annotations(base / "test/multisports_half_test.pkl")
    splits = {"train": set(gt["train_videos"][0]), "valid": set(gt["test_videos"][0]), "test": set(test["test_videos"][0])}
    report = {
        "labels": gt["labels"], "annotation_sha256": {p.name: sha256(p) for p in base.rglob("*.pkl")},
        "test_annotation_keys": list(test), "half_test_videos": len(half["test_videos"][0]),
        "half_test_not_in_test": sorted(set(half["test_videos"][0]) - splits["test"]),
        "split_overlap": intersections(splits),
        "inferred_source_overlap": intersections({k: {source_group(v) for v in values} for k, values in splits.items()}),
        "splits": {}, "archives": [], "tube_problems": [], "samples": [],
    }
    report["annotation_download_cache"] = {}
    for path in base.rglob("*.pkl"):
        cached = root / "data/SportsAction/.cache/huggingface/download" / (path.relative_to(root / "data/SportsAction").as_posix() + ".metadata")
        if cached.exists():
            lines = cached.read_text().splitlines()
            report["annotation_download_cache"][path.name] = {"revision": lines[0], "etag": lines[1], "matches_cached_lfs_sha256": report["annotation_sha256"][path.name] == lines[1]}
    for split, videos in splits.items():
        counts, tube_lengths, row_count = Counter(), [], 0
        overlapping, max_classes, max_tubes = 0, 0, 0
        for vid in videos:
            events = []
            for cls, tubes in gt.get("gttubes", {}).get(vid, {}).items():
                if not 0 <= int(cls) < len(gt["labels"]):
                    report["tube_problems"].append({"video": vid, "class": int(cls), "problem": "unknown class"})
                    continue
                for tube in tubes:
                    counts[int(cls)] += 1
                    a = np.asarray(tube)
                    row_count += len(a)
                    if a.ndim != 2 or a.shape[1] != 5 or not len(a) or not np.isfinite(a).all():
                        report["tube_problems"].append({"video": vid, "class": int(cls), "problem": "shape/finite"})
                        continue
                    frames = a[:, 0]
                    h, w = gt["resolution"][vid]
                    if frames.min() < 1 or frames.max() > gt["nframes"][vid] or np.any(frames != np.floor(frames)) or np.any(np.diff(frames) != 1):
                        report["tube_problems"].append({"video": vid, "class": int(cls), "problem": "frame range/continuity"})
                    if np.any(a[:, 1] > a[:, 3]) or np.any(a[:, 2] > a[:, 4]) or np.any(a[:, 1:] < 0) or np.any(a[:, (1, 3)] > w) or np.any(a[:, (2, 4)] > h):
                        report["tube_problems"].append({"video": vid, "class": int(cls), "problem": "box bounds/order"})
                    tube_lengths.append(int(frames[-1] - frames[0] + 1))
                    events.extend([(int(frames[0]), 1, int(cls)), (int(frames[-1]) + 1, -1, int(cls))])
            active, video_max, active_tubes = Counter(), 0, 0
            for _, change, cls in sorted(events):
                active[cls] += change
                active_tubes += change
                video_max = max(video_max, sum(v > 0 for v in active.values()))
                max_tubes = max(max_tubes, active_tubes)
            overlapping += video_max > 1
            max_classes = max(max_classes, video_max)
        meta = test if split == "test" else gt
        report["splits"][split] = {
            "annotations_available": split != "test",
            "videos": len(videos), "sources_inferred": len({source_group(v) for v in videos}),
            "sports": dict(Counter(v.split('/')[0] for v in videos)),
            "tubes": sum(counts.values()), "tube_rows": row_count,
            "class_tube_counts": {gt["labels"][i]: counts[i] for i in range(len(gt["labels"]))},
            "tube_length_frames": stats(tube_lengths), "videos_with_overlapping_classes": overlapping,
            "max_concurrent_classes": max_classes, "max_concurrent_tubes": max_tubes,
            "metadata_frame_count": sum(meta["nframes"][v] for v in videos),
            "metadata_nframes": stats([meta["nframes"][v] for v in videos]),
            "resolution_counts_from_annotations": dict(Counter(f'{meta["resolution"][v][1]}x{meta["resolution"][v][0]}' for v in videos)),
        }
        if split == "test":
            for field in ("tubes", "tube_rows", "class_tube_counts", "tube_length_frames", "videos_with_overlapping_classes", "max_concurrent_classes", "max_concurrent_tubes"):
                report["splits"][split][field] = None
    ids = {"trainval": set(), "test": set()}
    for path in sorted(base.rglob("*.tar")):
        print(f"MultiSports: indexing {path.relative_to(base)}", flush=True)
        partition = path.parent.name
        entry = {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size}
        try:
            with tarfile.open(path, "r:") as archive:
                members = archive.getmembers()
                media = [m for m in members if m.isfile() and PurePosixPath(m.name).suffix.lower() == ".mp4"]
                entry.update({
                    "headers_ok": True, "members": len(members), "videos": len(media),
                    "payload_bytes": sum(m.size for m in media),
                    "unsafe_paths": [m.name for m in members if PurePosixPath(m.name).is_absolute() or '..' in PurePosixPath(m.name).parts],
                    "duplicate_names": [k for k, n in Counter(m.name for m in media).items() if n > 1],
                    "members_beyond_file": [m.name for m in media if m.offset_data + m.size > path.stat().st_size],
                })
                member_ids = {m.name: str(PurePosixPath(m.name).with_suffix('')) for m in media}
                ids[partition].update(member_ids.values())
                selected = []
                for split in (("train", "valid") if partition == "trainval" else ("test",)):
                    candidates = sorted((m for m in media if member_ids[m.name] in splits[split]), key=lambda m: m.name)
                    if candidates:
                        selected.append((split, candidates[0]))
                temp_root = root / ".cache/dataset-audit/samples"
                temp_root.mkdir(parents=True, exist_ok=True)
                for split, member in selected:
                    if member.size > 256 * 1024 * 1024:
                        raise ValueError("Selected sample exceeds 256 MiB extraction bound")
                    with tempfile.TemporaryDirectory(dir=temp_root) as folder:
                        dest = Path(folder) / "sample.mp4"
                        with archive.extractfile(member) as source, dest.open("wb") as target:
                            shutil.copyfileobj(source, target)
                        p = probe(dest, ffprobe)
                        vid = member_ids[member.name]
                        expected = (test if split == "test" else gt)["nframes"][vid]
                        sample = {"archive": entry["path"], "video": vid, "split": split, "bytes": member.size, "probe": p, "annotation_nframes": expected}
                        if p["ok"]:
                            sample["decode"] = sample_decode(dest, p["duration_s"])
                            sample["header_frame_count_matches_annotation"] = p["nb_frames"] == expected
                            sample["annotation_resolution_matches"] = [p["height"], p["width"]] == list((test if split == "test" else gt)["resolution"][vid])
                        report["samples"].append(sample)
        except Exception as error:
            entry["error"] = f"{type(error).__name__}: {error}"
        with path.open("rb") as stream:
            stream.seek(-1024, 2)
            entry["zero_tar_footer"] = stream.read() == bytes(1024)
        report["archives"].append(entry)
    report["missing_media"] = {"trainval": sorted((splits['train'] | splits['valid']) - ids['trainval']), "test": sorted(splits['test'] - ids['test'])}
    report["unreferenced_media"] = {"trainval": sorted(ids['trainval'] - splits['train'] - splits['valid']), "test": sorted(ids['test'] - splits['test'])}
    report["archives_bytes"] = sum(e["bytes"] for e in report["archives"])
    report["payload_bytes"] = sum(e.get("payload_bytes", 0) for e in report["archives"])
    return report


def audit_datasets(root: Path, output: Path, workers=4, hash_samples=False):
    output.mkdir(parents=True, exist_ok=True)
    ffprobe = root / ".tools/ffmpeg/bin/ffprobe.exe"
    if not ffprobe.is_file():
        raise FileNotFoundError(ffprobe)
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Local metadata, TAR headers, bounded media samples; not full payload integrity validation",
        "free_disk_bytes_before": shutil.disk_usage(root).free,
        "soccer": audit_soccer(root, output, ffprobe, workers, hash_samples),
        "multisports": audit_multisports(root, output, ffprobe),
    }
    path = output / "report.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved dataset audit: {path}", flush=True)
    return report
