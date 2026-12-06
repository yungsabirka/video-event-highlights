"""Read analyse-video results and SoccerNet metadata for the demo UI.

Everything here only reads existing files, except the clip poster frames,
which are cached under ``outputs/demo/posters/`` and never inside a result folder.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
from pathlib import Path

from ..evaluation.spotting import match_ranked

SOCCERNET = Path("SoccerNet/videos-224p")
SPLITS = ("train", "valid", "test")
# Annotations of these splits may be shown next to the detections. The test split
# stays closed by the experiment protocol, so its labels are never read here.
OPEN_SPLITS = ("train", "valid")
LEAGUES = {"england_epl": "Premier League", "europe_uefa-champions-league": "Champions League",
           "france_ligue-1": "Ligue 1", "germany_bundesliga": "Bundesliga", "italy_serie-a": "Serie A",
           "spain_laliga": "La Liga"}
MATCH = re.compile(r"^(?P<date>\d{4}-\d{2}-\d{2}) - (?P<time>\d{2}-\d{2}) (?P<home>.+?) (?P<hs>\d+) - (?P<as>\d+) (?P<away>.+)$")


def _match_title(folder: str) -> dict:
    found = MATCH.match(folder)
    if not found:
        return {"title": folder, "date": None, "score": None}
    return {"title": f"{found['home']} – {found['away']}", "date": found["date"],
            "score": f"{found['hs']}–{found['as']}"}


class Library:
    """SoccerNet halves listed in the official manifests, with their split and labels."""

    def __init__(self, root: Path):
        self.root = root
        self._videos: list[dict] | None = None
        self._labels: dict[str, list[dict]] = {}
        self._split: dict[str, str] = {}
        self._lock = threading.Lock()

    def _build(self) -> None:
        videos = []
        base = self.root / SOCCERNET
        for split in SPLITS:
            manifest = base / f"{split}.json"
            if not manifest.is_file():
                continue
            data = json.loads(manifest.read_text(encoding="utf-8"))
            for item in data.get("data", []):
                relative = item["inputs"][0]["path"]
                path = base / relative
                if not path.is_file():
                    continue
                key = (SOCCERNET / relative).as_posix()
                self._split[key] = split
                if split in OPEN_SPLITS:
                    self._labels[key] = [{"class": event["label"], "timestamp_ms": event["position_ms"]}
                                         for event in item.get("events", [])]
                parts = Path(relative).parts
                half = parts[-1].split("_")[0]
                videos.append({"video": key, "league": LEAGUES.get(parts[0], parts[0].replace("_", " ")),"season": parts[1],
                               **_match_title(parts[2]), "half": int(half) if half.isdigit() else None,
                               "split": split})
        videos.sort(key=lambda v: (v["league"], v["season"], v["date"] or "", v["title"], v["half"] or 0))
        self._videos = videos

    def videos(self) -> list[dict]:
        with self._lock:
            if self._videos is None:
                self._build()
            return self._videos

    def describe(self, video: str) -> dict | None:
        key = Path(video).as_posix()
        return next((item for item in self.videos() if item["video"] == key), None)

    def annotations(self, video: str, classes: list[str], start_ms: int, end_ms: int) -> dict | None:
        """Annotated events of the task classes inside the analysed interval, if the split is open."""
        self.videos()
        key = Path(video).as_posix()
        split = self._split.get(key)
        if split is None:
            return None
        if split not in OPEN_SPLITS:
            return {"split": split, "available": False, "events": [],
                    "reason": "Test-split labels stay closed by the experiment protocol."}
        events = [event for event in self._labels.get(key, [])
                  if event["class"] in classes and start_ms <= event["timestamp_ms"] <= end_ms]
        return {"split": split, "available": True, "events": events}


def half_counts(events: list[dict], annotations: list[dict], name: str, tolerance_ms: float) -> dict:
    """TP/FP/FN of one class in one video with the matching of the evaluation protocol: detections in score
    order take the nearest free annotation within the tolerance."""
    truth = sorted(a["timestamp_ms"] for a in annotations if a["class"] == name)
    detected = [{"video": "", "timestamp_ms": e["timestamp_ms"], "score": e["score"]} for e in events if e["class"] == name]
    tp = sum(match is not None for match in match_ranked(detected, {"": truth}, tolerance_ms)[1])
    return {"tp": tp, "fp": len(detected) - tp, "fn": len(truth) - tp}


def load_result(folder: Path) -> dict:
    """Compact view of one analyse-video output folder for the browser."""
    report = json.loads((folder / "events.json").read_text(encoding="utf-8"))
    rows = json.loads((folder / "window_scores.json").read_text(encoding="utf-8"))
    classes = report["classes"]
    clip_of = {}
    for clip in report["clips"]:
        for index in clip["event_indices"]:
            clip_of[index] = clip["file"]
    events = [{**event, "index": i, "clip": clip_of.get(i)} for i, event in enumerate(report["events"])]
    clips = []
    for clip in report["clips"]:
        inside = [events[i] for i in clip["event_indices"]]
        best = max(inside, key=lambda e: e["score"]) if inside else None
        clips.append({"file": clip["file"], "start_ms": clip["start_ms"], "end_ms": clip["end_ms"],
                      "duration_ms": clip.get("actual_duration_ms", clip["end_ms"] - clip["start_ms"]),
                      "event_indices": clip["event_indices"], "classes": sorted({e["class"] for e in inside}),
                      "top_class": best["class"] if best else None, "top_score": best["score"] if best else None,
                      "available": (folder / clip["file"]).is_file()})
    curve = {"t_ms": [(row["start_ms"] + row["end_ms"]) / 2 for row in rows],
             "scores": {name: [round(row["scores"][k], 4) for row in rows] for k, name in enumerate(classes)}}
    timings = report.get("timing_seconds", {})
    summary = {name: report.get(name) for name in (
        "prototype", "head_architecture", "video_duration_ms", "analysis_start_ms", "analysis_end_ms",
        "video_width", "video_height", "windows", "thresholds", "elapsed_seconds", "end_to_end_seconds",
        "real_time_factor", "peak_cuda_allocated_bytes", "peak_process_working_set_bytes",
        "checkpoint_sha256", "decoded_frames", "extracted_frames", "reused_frames", "device")}
    summary["timing_seconds"] = timings
    summary["model"] = report.get("model")   # set for the Goal systems and for imported, evaluated results (SAI-41B)
    return {"classes": classes, "summary": summary, "events": events, "clips": clips, "curve": curve,
            "video": report.get("video")}


def poster(ffmpeg: Path, clip: Path, destination: Path, at_seconds: float) -> Path:
    """Grab one frame of a clip as a small JPEG, once."""
    if destination.is_file():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.stem + ".part.jpg")
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    subprocess.run([str(ffmpeg), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                    "-ss", f"{max(0., at_seconds):.3f}", "-i", str(clip), "-frames:v", "1",
                    "-vf", "scale=480:-2", "-q:v", "4", str(temporary)],
                   check=True, capture_output=True, timeout=60, creationflags=flags)
    temporary.replace(destination)
    return destination
