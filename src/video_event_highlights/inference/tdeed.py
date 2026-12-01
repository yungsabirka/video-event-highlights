"""Bounded PTS sampling, padded clips and overlap aggregation for T-DEED."""
from contextlib import AbstractContextManager
import math

import av
import cv2
import numpy as np

from ..video.decoder import DecodeError


def sample_count(duration_ms, step_ms=480):
    if not math.isfinite(duration_ms) or duration_ms <= 0 or step_ms <= 0:
        raise ValueError("Invalid video duration or sample step")
    return math.ceil(duration_ms / step_ms)


def clip_starts(count, length=100, hop=50, pad=5):
    if count <= 0 or not 0 < hop <= length or not 0 <= pad < length:
        raise ValueError("Invalid clip schedule")
    starts = [-pad]
    while starts[-1] + length < count:
        starts.append(starts[-1] + hop)
    return starts


def sampled_rgb(path, count, *, first=0, step_ms=480, size=(398, 224), max_error_ms=40, stats=None):
    """Nearest PTS to the global grid, one seek and one decode pass per session.

    A resumed reader uses the same global grid, never a seek-relative stride.
    Missing/corrupt frames or timeline gaps are errors, not implicit padding.
    """
    if not 0 <= first < count:
        raise ValueError("Invalid first sample")
    stats = stats if stats is not None else {}
    stats.update(decoded_frames=0, selected_frames=0, max_timestamp_error_ms=0.)
    cv2.setNumThreads(1)
    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            if stream.average_rate != 25:
                raise DecodeError("T-DEED reference adapter requires the audited 25 fps source")
            stream.thread_count = 1
            origin = stream.start_time or 0
            target0 = first * step_ms
            container.seek(origin + math.floor(target0 / 1000 / float(stream.time_base)), stream=stream, backward=True, any_frame=False)
            frames = iter(container.decode(stream))
            previous = current = None
            previous_ms = current_ms = None
            exhausted = False
            for index in range(first, count):
                target = index * step_ms
                while not exhausted and (current_ms is None or current_ms < target):
                    previous, previous_ms = current, current_ms
                    frame = next(frames, None)
                    if frame is None:
                        exhausted = True
                        break
                    stats["decoded_frames"] += 1
                    if frame.pts is None or frame.is_corrupt:
                        raise DecodeError("Missing PTS or corrupt video frame")
                    timestamp = float((frame.pts-origin) * stream.time_base) * 1000
                    if current_ms is not None and timestamp <= current_ms:
                        raise DecodeError("Non-increasing presentation timestamps")
                    current, current_ms = frame, timestamp
                selected, timestamp = current, current_ms
                if previous is not None and previous_ms <= target <= current_ms and target-previous_ms <= current_ms-target:
                    selected, timestamp = previous, previous_ms
                if selected is None or abs(timestamp-target) > max_error_ms + 1e-6:
                    raise DecodeError("No frame within T-DEED requested timestamp tolerance")
                stats["max_timestamp_error_ms"] = max(stats["max_timestamp_error_ms"], abs(timestamp-target))
                stats["selected_frames"] += 1
                rgb = selected.to_ndarray(format="rgb24")
                if rgb.shape[:2] != (size[1], size[0]):
                    rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_LINEAR)
                yield index, float(timestamp), rgb
    except (av.FFmpegError, OSError, IndexError) as error:
        raise DecodeError(str(error)) from error


class ClipStream(AbstractContextManager):
    """Retain <=100 resized RGB frames; only boundary padding is black."""
    def __init__(self, path, duration_ms, *, first_clip=0, starts=None):
        self.count = sample_count(duration_ms)
        self.starts = clip_starts(self.count) if starts is None else list(starts)
        if not self.starts or not 0 <= first_clip < len(self.starts):
            raise ValueError("Invalid clip-stream resume boundary")
        self.first_clip = first_clip
        self.stats = {"peak_retained_frames": 0}
        self.reader = sampled_rgb(path, self.count, first=max(0, self.starts[first_clip]), stats=self.stats)

    def __iter__(self):
        retained = {}
        next_index = max(0, self.starts[self.first_clip])
        for number in range(self.first_clip, len(self.starts)):
            start = self.starts[number]
            left, right = max(0, start), min(self.count, start+100)
            if left >= right:
                raise ValueError("A clip must contain at least one real frame")
            retained = {i: value for i, value in retained.items() if i >= left}
            while next_index < right:
                index, timestamp, frame = next(self.reader)
                if index != next_index:
                    raise DecodeError("Sample indices are not contiguous")
                retained[index] = (timestamp, frame)
                next_index += 1
            self.stats["peak_retained_frames"] = max(self.stats["peak_retained_frames"], len(retained))
            pixels = np.zeros((100, 224, 398, 3), dtype=np.uint8)
            timestamps = []
            for index in range(left, right):
                timestamp, frame = retained[index]
                pixels[index-start] = frame
                timestamps.append(timestamp)
            yield number, {"start": start, "indices": np.arange(left, right, dtype=np.int64),
                           "actual_ms": np.asarray(timestamps, dtype=np.float64), "pixels": pixels}

    def __exit__(self, *args):
        self.reader.close()


def shifted_probabilities(probabilities, displacement, start, count):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    displacement = np.asarray(displacement, dtype=np.float64)
    if probabilities.shape != (100, 18) or displacement.shape != (100,) or not np.isfinite(probabilities).all() or not np.isfinite(displacement).all():
        raise ValueError("Invalid T-DEED prediction tensors")
    if np.any(probabilities < 0) or np.any(probabilities > 1) or not np.allclose(probabilities.sum(1), 1, atol=1e-6, rtol=0):
        raise ValueError("Expected raw class probabilities before displacement")
    indices = np.arange(100)
    real_source = (start+indices >= 0) & (start+indices < count)
    target = np.clip(indices - np.rint(displacement).astype(np.int64), 0, 99)
    valid = real_source & (start+target >= 0) & (start+target < count)
    shifted = np.zeros((100, 18), dtype=np.float64)
    np.maximum.at(shifted, target[valid], probabilities[valid])
    return shifted


class OverlapScores:
    def __init__(self, count):
        self.count = count
        self.total = np.zeros((count, 18), dtype=np.float64)
        self.support = np.zeros(count, dtype=np.int64)
        self.timestamps = np.full(count, np.nan, dtype=np.float64)
        self.clips = 0

    def add(self, record):
        start = record["start"]
        left, right = max(0, start), min(self.count, start+100)
        indices = np.asarray(record["indices"], dtype=np.int64)
        times = np.asarray(record["actual_ms"], dtype=np.float64)
        if not np.array_equal(indices, np.arange(left, right)) or times.shape != indices.shape or not np.isfinite(times).all():
            raise ValueError("Invalid real-frame coverage")
        known = self.support[indices] > 0
        if not np.allclose(self.timestamps[indices][known], times[known], atol=1e-7, rtol=0):
            raise ValueError("Overlapping clips disagree about source PTS")
        self.timestamps[indices] = times
        shifted = shifted_probabilities(record["probabilities"], record["displacement"], start, self.count)
        self.total[left:right] += shifted[left-start:right-start]
        # Support counts covering clips, including zero scores after displacement.
        self.support[left:right] += 1
        self.clips += 1

    def finish(self):
        if np.any(self.support <= 0) or not np.isfinite(self.timestamps).all() or np.any(np.diff(self.timestamps) <= 0):
            raise ValueError("Incomplete or nonmonotonic full-video coverage")
        scores = self.total / self.support[:, None]
        if np.any(scores < 0) or np.any(scores > 1+1e-7):
            raise ValueError("Invalid overlap-averaged scores")
        return scores
