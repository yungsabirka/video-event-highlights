"""One decode pass for overlapping windows, preserving the clip sampling recipe."""

import math
from contextlib import AbstractContextManager

import av
import numpy as np

from .decoder import DecodedClip, DecodeError, frame_centres


class SequentialWindows(AbstractContextManager):
    """Retain only selected RGB frames for the current overlapping window.

    The union of requested timestamps also handles an off-grid final window.
    Only timestamps, not video frames, are planned for the whole recording.
    """

    def __init__(self, path, intervals, duration_ms, count=16, max_error_ms=120, threads=1):
        if duration_ms <= 0 or count <= 0 or max_error_ms <= 0 or threads <= 0:
            raise ValueError("Invalid sequential decoder settings")
        self.requests = [frame_centres(a, b, count) for a, b in intervals]
        if any(a < 0 or a >= duration_ms for a, _ in intervals):
            raise ValueError("Invalid window start")
        if any(a[0] > b[0] for a, b in zip(self.requests, self.requests[1:])):
            raise ValueError("Windows must be ordered")
        self.targets = [[min(t, duration_ms - .001) for t in row] for row in self.requests]
        self.duration_ms = duration_ms
        self.path, self.threads, self.max_error_ms = path, threads, max_error_ms
        self.decoded_frames = 0
        self.selected_frames = 0
        self.peak_retained_frames = 0
        self._reader = None

    def _selected(self):
        targets = sorted({t for row in self.targets for t in row})
        if not targets:
            return
        try:
            with av.open(str(self.path)) as container:
                if not container.streams.video:
                    raise DecodeError("No video stream")
                stream = container.streams.video[0]
                stream.thread_count = self.threads
                origin = stream.start_time or 0
                offset = origin + math.floor(targets[0] / 1000 / float(stream.time_base))
                container.seek(offset, stream=stream, backward=True, any_frame=False)
                frames = iter(container.decode(stream))
                previous = current = None
                previous_ms = current_ms = None
                exhausted = False
                for target in targets:
                    while not exhausted and (current_ms is None or current_ms < target):
                        previous, previous_ms = current, current_ms
                        frame = next(frames, None)
                        if frame is None:
                            exhausted = True
                            break
                        self.decoded_frames += 1
                        if frame.pts is None or frame.is_corrupt:
                            raise DecodeError("Missing PTS or corrupt decoded frame")
                        timestamp = float((frame.pts - origin) * stream.time_base) * 1000
                        if current_ms is not None and timestamp < current_ms:
                            raise DecodeError("Non-monotonic video presentation timestamps")
                        current, current_ms = frame, timestamp
                    selected, timestamp = current, current_ms
                    if previous is not None and previous_ms <= target <= current_ms and target-previous_ms <= current_ms-target:
                        selected, timestamp = previous, previous_ms
                    if selected is None or abs(timestamp-target) > self.max_error_ms + 1e-6:
                        raise DecodeError("No frame within requested timestamp tolerance")
                    self.selected_frames += 1
                    yield target, selected.to_ndarray(format="rgb24"), timestamp
        except (av.FFmpegError, OSError, ValueError) as error:
            raise DecodeError(f"{type(error).__name__}: {error}") from error

    def __iter__(self):
        if self._reader is not None:
            raise ValueError("Sequential decoder can only be consumed once")
        self._reader = self._selected()
        retained = {}
        for index, targets in enumerate(self.targets):
            before = self.decoded_frames
            while any(t not in retained for t in targets):
                target, frame, timestamp = next(self._reader)
                retained[target] = (frame, timestamp)
                self.peak_retained_frames = max(self.peak_retained_frames, len(retained))
            yield DecodedClip(np.stack([retained[t][0] for t in targets]),
                              self.requests[index], [retained[t][1] for t in targets],
                              [t >= self.duration_ms for t in self.requests[index]], self.decoded_frames-before)
            floor = self.targets[index+1][0] if index+1 < len(self.targets) else float('inf')
            retained = {t: value for t, value in retained.items() if t >= floor}

    def __exit__(self, *args):
        if self._reader is not None:
            self._reader.close()

