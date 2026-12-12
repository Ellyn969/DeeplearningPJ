"""Aspect-preserving full-frame input used in the final experiments."""

import math
from PIL import Image

VERSION = "global_endpoint_tiles_v1"


def make_views(image, size=224):
    """Keep the final protocol's aspect ratio and letterbox color."""
    image = image.convert("RGB")
    w, h = image.size
    if min(w, h) < 1 or max(w, h) / min(w, h) > 2:
        raise ValueError("Final input policy requires aspect ratio <= 2")
    scale = size / max(w, h)
    gw, gh = max(1, round(w * scale)), max(1, round(h * scale))
    pad = ((size - gw) // 2, (size - gh) // 2)
    overview = Image.new("RGB", (size, size), (124, 116, 104))
    overview.paste(image.resize((gw, gh), Image.Resampling.BILINEAR), pad)
    result = [
        (
            "global",
            overview,
            {
                "source_box_xyxy_normalized": [0, 0, 1, 1],
                "content_xywh": [pad[0], pad[1], gw, gh],
                "scale": scale,
            },
        )
    ]
    return result
