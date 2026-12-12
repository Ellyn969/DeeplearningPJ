"""Full-video sampling from native presentation timestamps."""

import bisect
import statistics
from pathlib import Path


def scan_video(path: Path):
    import av

    pts, sizes = [], set()
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            if frame.pts is None or frame.time_base is None:
                raise ValueError(f"Missing real presentation timestamp: {path}")
            pts.append(float(frame.pts * frame.time_base))
            sizes.add((frame.width, frame.height))
    if len(pts) < 2:
        raise ValueError("At least two timestamped frames are required")
    if any(b <= a for a, b in zip(pts, pts[1:])):
        raise ValueError("Non-monotonic or duplicate presentation timestamps")
    origin = pts[0]
    times = [p - origin for p in pts]
    # Last-frame display duration is an estimate; frame positions themselves are real PTS.
    last_interval = statistics.median(b - a for a, b in zip(times, times[1:]))
    return {
        "pts_origin_s": origin,
        "frame_pts_s": times,
        "frame_count": len(times),
        "duration_s": times[-1] + last_interval,
        "duration_method": "last_pts_plus_median_frame_interval",
        "frame_sizes": sorted(sizes),
    }


def plan_windows(timeline, windows=4, frames_per_window=16, max_duration_s=8.0):
    times, duration = timeline["frame_pts_s"], timeline["duration_s"]
    if windows < 1 or frames_per_window < 2 or frames_per_window % 2:
        raise ValueError("Positive windows and even frames_per_window >= 2 required")
    if duration > max_duration_s:
        raise ValueError(
            f"Full duration {duration:.3f}s exceeds pilot gate {max_duration_s}s; no truncation allowed"
        )
    plans = []
    for window in range(windows):
        start, end = duration * window / windows, duration * (window + 1) / windows
        lo, hi = bisect.bisect_left(times, start), bisect.bisect_left(times, end)
        if hi <= lo:
            raise ValueError(
                "Empty temporal window; reduce window count globally in pilot"
            )
        available = times[lo:hi]
        targets = [
            start + (end - start) * (i + 0.5) / frames_per_window
            for i in range(frames_per_window)
        ]
        indices = []
        for t in targets:
            pos = bisect.bisect_left(available, t)
            candidates = {min(pos, len(available) - 1), max(0, pos - 1)}
            indices.append(
                lo + min(candidates, key=lambda k: (abs(available[k] - t), k))
            )
        seen, unique = set(), []
        for i in indices:
            unique.append(i not in seen)
            seen.add(i)
        sampled = [times[i] for i in indices]
        plans.append(
            {
                "window_id": window,
                "context_span_s": [start, end],
                "target_pts_s": targets,
                "frame_indices": indices,
                "sampled_pts_s": sampled,
                "frame_unique_mask": unique,
                "tubelet_spans_s": [
                    [sampled[i], sampled[i + 1]] for i in range(0, frames_per_window, 2)
                ],
                "tubelet_valid_mask": [
                    indices[i] != indices[i + 1] for i in range(0, frames_per_window, 2)
                ],
            }
        )
    return plans


def read_frames(path: Path, indices):
    """Decode selected original frames; no nominal-FPS lookup or temporal relabeling."""
    import av

    selected, wanted = {}, set(indices)
    if not wanted:
        return selected
    with av.open(str(path)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index in wanted:
                selected[index] = frame.to_image()
            if index >= max(wanted):
                break
    if set(selected) != wanted:
        raise ValueError("Decoder did not return all selected frames")
    return selected


def read_interval(path: Path, start_s: float, end_s: float):
    """Original-video evidence interface. Seconds are relative to first decoded PTS."""
    if start_s < 0 or end_s <= start_s:
        raise ValueError("Expected 0 <= start_s < end_s")
    timeline = scan_video(path)
    times = timeline["frame_pts_s"]
    indices = list(
        range(bisect.bisect_left(times, start_s), bisect.bisect_left(times, end_s))
    )
    return {
        "timeline": timeline,
        "frames": read_frames(path, indices),
        "frame_pts_s": {i: times[i] for i in indices},
    }
