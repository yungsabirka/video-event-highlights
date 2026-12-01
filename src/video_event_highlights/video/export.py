"""Precise re-encoded local clips with optional source audio and verified duration."""

import json
import subprocess
from pathlib import Path


def probe(path: Path, ffprobe: Path):
    result = subprocess.run([str(ffprobe), "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
                            check=True, capture_output=True, text=True, encoding="utf-8", timeout=30)
    info = json.loads(result.stdout)
    video = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    if video is None:
        raise ValueError("Input has no video stream")
    return {"duration_ms": int(float(info["format"]["duration"])*1000),
            "audio": any(s["codec_type"] == "audio" for s in info["streams"]),
            "width": video["width"], "height": video["height"]}


def export_clip(source, destination, start_ms, end_ms, ffmpeg, ffprobe, preset="fast", crf=20):
    if destination.exists():
        raise ValueError("Export path already exists")
    if start_ms < 0 or end_ms <= start_ms:
        raise ValueError("Invalid export bounds")
    command = [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
               "-ss", str(start_ms/1000), "-i", str(source), "-t", str((end_ms-start_ms)/1000),
               "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "libx264", "-preset", preset,
               "-crf", str(crf), "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
               "-c:a", "aac", "-movflags", "+faststart", str(destination)]
    subprocess.run(command, check=True, capture_output=True, timeout=300)
    info = probe(destination, ffprobe)
    if abs(info["duration_ms"]-(end_ms-start_ms)) > 150:
        raise ValueError("Exported clip duration differs from requested interval")
    # Decode the exported payload to verify it is playable, not just a valid container header.
    subprocess.run([str(ffmpeg), "-v", "error", "-xerror", "-nostdin", "-i", str(destination),
                    "-f", "null", "-"], check=True, capture_output=True, timeout=300)
    return info
