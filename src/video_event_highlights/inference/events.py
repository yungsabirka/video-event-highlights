"""Window scheduling, per-class temporal suppression and context interval merging."""

def windows(start: int, end: int, length: int, stride: int):
    if start < 0 or end <= start or length <= 0 or stride <= 0:
        raise ValueError("Invalid analysis bounds/window schedule")
    if end-start <= length:
        return [(start, end)]
    starts = list(range(start, end-length+1, stride))
    if starts[-1] != end-length:
        starts.append(end-length)
    return [(value, value+length) for value in starts]


def select_events(rows, classes, thresholds, distance_ms):
    events = []
    for k, name in enumerate(classes):
        candidates = [{"class": name, "timestamp_ms": (row["start_ms"]+row["end_ms"])/2,
                       "score": row["scores"][k]} for row in rows if row["scores"][k] >= thresholds[k]]
        selected = []
        for item in sorted(candidates, key=lambda e: (-e["score"], e["timestamp_ms"])):
            if all(abs(item["timestamp_ms"]-old["timestamp_ms"]) >= distance_ms for old in selected):
                selected.append(item)
        events.extend(selected)
    return sorted(events, key=lambda e: (e["timestamp_ms"], e["class"]))


def context_intervals(events, duration_ms, before_ms, after_ms):
    intervals = []
    for i, event in enumerate(events):
        start = max(0, event["timestamp_ms"]-before_ms)
        end = min(duration_ms, event["timestamp_ms"]+after_ms)
        if not 0 <= start < end <= duration_ms:
            raise ValueError("Event/context outside video")
        intervals.append({"start_ms": start, "end_ms": end, "event_indices": [i]})
    merged = []
    for item in sorted(intervals, key=lambda e: e["start_ms"]):
        if merged and item["start_ms"] <= merged[-1]["end_ms"]:
            merged[-1]["end_ms"] = max(merged[-1]["end_ms"], item["end_ms"])
            merged[-1]["event_indices"].extend(item["event_indices"])
        else:
            merged.append(dict(item))
    return merged
