"""Bounded PyAV decoding using presentation timestamps relative to video start."""

import math
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np


class DecodeError(RuntimeError):
    """A clip cannot be decoded with the required temporal accuracy."""


@dataclass
class DecodedClip:
    frames: np.ndarray  # uint8 RGB, T,H,W,C
    requested_ms: list[float]
    actual_ms: list[float]
    padded: list[bool]
    decoded_frames: int


def frame_centres(start_ms: int, end_ms: int, count: int) -> list[float]:
    if start_ms < 0 or end_ms <= start_ms or count <= 0:
        raise ValueError("Invalid clip interval or frame count")
    return [start_ms + (k + 0.5) * (end_ms - start_ms) / count for k in range(count)]


def decode_clip(path: Path, start_ms: int, end_ms: int, duration_ms: int,
                count: int = 16, max_error_ms: float = 120, threads: int = 1) -> DecodedClip:
    """Seek backwards, decode sequentially, retain only selected frames plus neighbours.

    Short clips may extend beyond known duration; only this tail is padded. Missing
    frames or a prematurely truncated stream raise instead of silently filling gaps.
    """
    requested = frame_centres(start_ms, end_ms, count)
    if duration_ms <= 0 or start_ms >= duration_ms or max_error_ms <= 0 or threads <= 0:
        raise ValueError("Invalid duration, start or decoder settings")
    targets = [min(t, duration_ms - 0.001) for t in requested]
    padded = [t >= duration_ms for t in requested]
    images, actual = [], []
    decoded = 0
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise DecodeError("No video stream")
            stream = container.streams.video[0]
            stream.thread_count = threads
            origin = stream.start_time or 0
            offset = origin + math.floor(targets[0] / 1000 / float(stream.time_base))
            container.seek(offset, stream=stream, backward=True, any_frame=False)
            previous = None
            previous_ms = None
            next_index = 0

            def retain(frame, timestamp, target):
                if abs(timestamp - target) > max_error_ms + 1e-6:
                    raise DecodeError(f"Frame timestamp differs by {abs(timestamp-target):.3f} ms")
                if frame.is_corrupt:
                    raise DecodeError("Corrupt selected video frame")
                images.append(frame.to_ndarray(format="rgb24"))
                actual.append(timestamp)

            for frame in container.decode(stream):
                decoded += 1
                if frame.pts is None or frame.is_corrupt:
                    raise DecodeError("Missing PTS or corrupt decoded frame")
                timestamp = float((frame.pts - origin) * stream.time_base) * 1000
                if previous_ms is not None and timestamp < previous_ms:
                    raise DecodeError("Non-monotonic video presentation timestamps")
                while next_index < count and timestamp >= targets[next_index]:
                    target = targets[next_index]
                    if previous is not None and target - previous_ms <= timestamp - target:
                        retain(previous, previous_ms, target)
                    else:
                        retain(frame, timestamp, target)
                    next_index += 1
                previous, previous_ms = frame, timestamp
                if next_index == count:
                    break
            # The last PTS precedes the container duration by roughly one frame.
            while next_index < count and previous is not None:
                retain(previous, previous_ms, targets[next_index])
                next_index += 1
            if len(images) != count:
                raise DecodeError("No decodable frames in clip")
        return DecodedClip(np.stack(images), requested, actual, padded, decoded)
    except DecodeError:
        raise
    except (av.FFmpegError, OSError, ValueError) as error:
        raise DecodeError(f"{type(error).__name__}: {error}") from error
