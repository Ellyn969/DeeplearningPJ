import pytest
from videorule.video import plan_windows, read_interval, scan_video


def test_irregular_pts_mapping_does_not_assume_fixed_fps():
    timeline = {
        "frame_pts_s": [0.0, 0.01, 0.05, 0.39, 0.4, 0.73, 0.9],
        "duration_s": 1.0,
    }
    plans = plan_windows(timeline, windows=2, frames_per_window=4)
    for plan in plans:
        lo, hi = plan["context_span_s"]
        assert all(lo <= t < hi for t in plan["sampled_pts_s"])
        assert plan["sampled_pts_s"] == [
            timeline["frame_pts_s"][i] for i in plan["frame_indices"]
        ]
        for span in plan["tubelet_spans_s"]:
            assert lo <= span[0] <= span[1] < hi
    assert any(not valid for p in plans for valid in p["frame_unique_mask"])


def test_duplicate_frames_are_flagged_and_long_video_is_not_truncated():
    plan = plan_windows(
        {"frame_pts_s": [0.0, 0.5], "duration_s": 1.0}, windows=1, frames_per_window=16
    )[0]
    assert sum(plan["frame_unique_mask"]) == 2
    assert not any(plan["tubelet_valid_mask"])
    with pytest.raises(ValueError, match="no truncation"):
        plan_windows({"frame_pts_s": [0.0, 9.0], "duration_s": 10.0})


def test_encoded_nonzero_origin_and_local_reread(tmp_path):
    import av
    import numpy as np
    from fractions import Fraction

    path = tmp_path / "pts.mkv"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=10)
        stream.width, stream.height, stream.pix_fmt = 32, 32, "bgr0"
        for pts in (20, 21, 23, 26, 30):
            frame = av.VideoFrame.from_ndarray(
                np.full((32, 32, 3), pts, dtype=np.uint8), format="rgb24"
            )
            frame.pts, frame.time_base = pts, Fraction(1, 10)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    timeline = scan_video(path)
    assert timeline["pts_origin_s"] == pytest.approx(2.0)
    assert timeline["frame_pts_s"] == pytest.approx([0.0, 0.1, 0.3, 0.6, 1.0])
    result = read_interval(path, 0.2, 0.8)
    assert list(result["frames"]) == [2, 3]
    assert list(result["frame_pts_s"].values()) == pytest.approx([0.3, 0.6])
