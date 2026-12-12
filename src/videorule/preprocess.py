"""Final letterbox, 4 x 16 PTS input and exact spatial pooling."""

import hashlib
import time
import torch
from .input_views import make_views
from .video import scan_video, plan_windows, read_frames


def prepare_video(path, cfg, processor):
    import torch

    started = time.perf_counter()
    timeline = scan_video(path)
    s = cfg["sampler"]
    plans = plan_windows(
        timeline, s["windows"], s["frames_per_window"], s["max_duration_s"]
    )
    frames = read_frames(path, [i for w in plans for i in w["frame_indices"]])
    decode_s = time.perf_counter() - started
    started = time.perf_counter()
    images = {}
    geometry = {}
    for i, f in frames.items():
        name, image, g = make_views(f, cfg["input_size"][0])[0]
        if name != "global":
            raise ValueError("Unexpected first view")
        images[i] = image
        geometry[str(i)] = g
    tensors = []
    digest = hashlib.sha256()
    for w in plans:
        pixels = processor(
            [images[i] for i in w["frame_indices"]],
            return_tensors="pt",
            do_resize=False,
            do_center_crop=False,
        )["pixel_values"]
        if (
            tuple(pixels.shape) != (1, 16, 3, 224, 224)
            or not torch.isfinite(pixels).all()
        ):
            raise ValueError("Invalid input tensor")
        if not any(w["tubelet_valid_mask"]):
            raise ValueError("Window has no valid temporal tokens")
        digest.update(pixels.numpy().tobytes())
        tensors.append(pixels[0])
    return torch.stack(tensors), {
        "timeline": timeline,
        "windows": plans,
        "view_id": "global",
        "view_geometry_by_native_frame": geometry,
        "pixel_values_float32_sha256": digest.hexdigest(),
        "decode_s": decode_s,
        "preprocess_s": time.perf_counter() - started,
        "context_semantics": "Each pooled tubelet can attend to the entire 16-frame window; time spans are not localization gold.",
    }


def pool_spatial_tokens(hidden):
    """Flatten window/tubelet axes after local unweighted 2x2 patch pooling."""
    if hidden.ndim != 3 or hidden.shape[1] != 8 * 196:
        raise ValueError("Expected [windows, 8*196, channels] VideoMAE tokens")
    width = hidden.shape[-1]
    grid = hidden.reshape(len(hidden), 8, 7, 2, 7, 2, width)
    return grid.mean(dim=(3, 5)).reshape(len(hidden) * 8, 49, width)


def patch_coverage(content_xywh):
    """Exact content-area fraction in each 16x16 patch of a 224px input."""
    x, y, width, height = map(float, content_xywh)
    if min(width, height) <= 0 or min(x, y) < 0 or x + width > 224 or y + height > 224:
        raise ValueError("Invalid letterbox content rectangle")
    starts = torch.arange(14, dtype=torch.float32) * 16
    overlap_x = (
        torch.minimum(starts + 16, torch.tensor(x + width))
        - torch.maximum(starts, torch.tensor(x))
    ).clamp(min=0)
    overlap_y = (
        torch.minimum(starts + 16, torch.tensor(y + height))
        - torch.maximum(starts, torch.tensor(y))
    ).clamp(min=0)
    return overlap_y[:, None] * overlap_x[None, :] / 256


def spatial_coverage(metadata):
    """Mean content coverage across each two-frame tubelet and local 2x2 group."""
    geometry = metadata["view_geometry_by_native_frame"]
    values = []
    for window in metadata["windows"]:
        indices = window["frame_indices"]
        if len(indices) != 16:
            raise ValueError("Expected sixteen frame positions per window")
        frames = torch.stack(
            [patch_coverage(geometry[str(i)]["content_xywh"]) for i in indices]
        )
        values.append(frames.reshape(8, 2, 7, 2, 7, 2).mean((1, 3, 5)).reshape(8, 49))
    result = torch.cat(values).contiguous()
    if result.shape != (32, 49) or not (result.sum(-1) > 0).all():
        raise ValueError("Invalid spatial coverage")
    return result
