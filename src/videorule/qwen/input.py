"""True-PTS sampling and native video tokenization (never image masquerading)."""

import hashlib, json, types
from pathlib import Path
import av
import numpy as np
import torch
from transformers import AutoProcessor
from transformers.video_utils import VideoMetadata


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def load_processor(weights):
    return AutoProcessor.from_pretrained(weights, local_files_only=True)


def decode_selected(path, max_frames=64):
    # Two decode passes avoid holding every full-resolution frame in memory.
    pts = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else None
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError("Missing native PTS; cannot synthesize timestamps")
            pts.append(float(frame.pts * frame.time_base))
    if not pts or np.any(np.diff(pts) <= 0):
        raise ValueError("Empty or non-increasing native PTS")
    targets = np.linspace(pts[0], pts[-1], min(max_frames, len(pts)))
    indices = sorted(set(int(np.abs(np.asarray(pts) - t).argmin()) for t in targets))
    chosen = set(indices)
    frames = []
    with av.open(str(path)) as container:
        for i, frame in enumerate(container.decode(video=0)):
            if i in chosen:
                frames.append(frame.to_ndarray(format="rgb24"))
    native_count = len(indices)
    valid = [True] * native_count
    if native_count % 2:
        indices.append(indices[-1])
        frames.append(frames[-1].copy())
        valid.append(False)
    times = [pts[i] for i in indices]
    video = np.stack(frames)
    identity = {
        "native_total_frames": len(pts),
        "source_average_fps": fps,
        "native_indices": indices,
        "pts_seconds": times,
        "valid_frame_mask": valid,
        "sampled_native_frames": native_count,
        "native_shape": list(video.shape),
        "sampled_rgb_sha256": hashlib.sha256(video.tobytes()).hexdigest(),
    }
    return video, identity


def prepare(processor, row, media_root, protocol, decoded=None):
    path = Path(media_root) / row["video_path"]
    if not path.resolve().is_relative_to(Path(media_root).resolve()):
        raise ValueError("Media outside approved root")
    if sha256(path) != row["video_sha256"]:
        raise ValueError("Media changed: " + row["video_id"])
    frames, record = (
        decode_selected(path, protocol["max_native_frames"])
        if decoded is None
        else decoded
    )
    record = dict(record)
    text = protocol["prompt"].format(original_rule_text=row["rule_text"])
    messages = [
        {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": text}]}
    ]
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    # Pinned Transformers 4.57.3 estimates time as index / nominal fps.
    # Replace only this calculation with the exact PTS map; keep native indices,
    # video grids, native template and native video encoder. One video per call.
    lookup = dict(zip(record["native_indices"], record["pts_seconds"]))
    rendered = []

    def exact_timestamps(self, indices, video_fps, merge_size=2):
        values = [lookup[int(i)] for i in indices]
        while len(values) % merge_size:
            values.append(values[-1])
        times = [
            (values[i] + values[i + merge_size - 1]) / 2
            for i in range(0, len(values), merge_size)
        ]
        rendered.extend(times)
        return times

    original = processor._calculate_timestamps
    processor._calculate_timestamps = types.MethodType(exact_timestamps, processor)
    metadata = VideoMetadata(
        total_num_frames=record["native_total_frames"],
        fps=record["source_average_fps"] or 1.0,
        frames_indices=record["native_indices"].copy(),
        duration=record["pts_seconds"][-1] - record["pts_seconds"][0],
    )
    try:
        inputs = processor(
            text=[prompt],
            videos=[frames],
            video_metadata=[metadata],
            do_sample_frames=False,
            size={
                "shortest_edge": len(frames) * protocol["min_frame_pixels"],
                "longest_edge": len(frames) * protocol["max_frame_pixels"],
            },
            return_tensors="pt",
            padding=False,
            truncation=False,
        )
    finally:
        processor._calculate_timestamps = original
    if not rendered:
        raise ValueError("Exact-PTS adapter not invoked")
    n = int(inputs["attention_mask"].sum())
    if n > protocol["max_tokens"]:
        raise ValueError(
            f"Input {row['sample_id']} has {n} tokens; no silent truncation"
        )
    grid = inputs["video_grid_thw"][0].tolist()
    if grid[0] * 2 != len(frames):
        raise ValueError("Processor silently changed frame count")
    record.update(
        {
            "sample_id": row["sample_id"],
            "video_id": row["video_id"],
            "video_sha256": row["video_sha256"],
            "protocol": protocol["version"],
            "token_count": n,
            "video_grid_thw": grid,
            "processed_hw": [grid[1] * 16, grid[2] * 16],
            "temporal_patch_pts": rendered,
            "rendered_timestamps": [f"<{t:.1f} seconds>" for t in rendered],
            "rule_sha256": hashlib.sha256(row["rule_text"].encode()).hexdigest(),
            "input_ids_sha256": hashlib.sha256(
                inputs["input_ids"].numpy().tobytes()
            ).hexdigest(),
            "pixels_sha256": hashlib.sha256(
                inputs["pixel_values_videos"].numpy().tobytes()
            ).hexdigest(),
        }
    )
    record["input_identity"] = hashlib.sha256(
        json.dumps(
            {"protocol": protocol, "observation": record}, sort_keys=True
        ).encode()
    ).hexdigest()
    return dict(inputs), record


def collate(items, pad_id, padding_side="right"):
    if padding_side not in ("left", "right"):
        raise ValueError(padding_side)
    width = max(x["input_ids"].shape[1] for x in items)
    ids = []
    masks = []
    for x in items:
        n = x["input_ids"].shape[1]
        pad = torch.full((1, width - n), pad_id, dtype=torch.long)
        zero = torch.zeros_like(pad)
        ids.append(
            torch.cat(
                (pad, x["input_ids"])
                if padding_side == "left"
                else (x["input_ids"], pad),
                dim=1,
            )
        )
        masks.append(
            torch.cat(
                (zero, x["attention_mask"])
                if padding_side == "left"
                else (x["attention_mask"], zero),
                dim=1,
            )
        )
    result = {"input_ids": torch.cat(ids), "attention_mask": torch.cat(masks)}
    for k in ("pixel_values_videos", "video_grid_thw"):
        result[k] = torch.cat([x[k] for x in items], dim=0)
    return result
