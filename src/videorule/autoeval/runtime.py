"""Rule-only adapter around pinned upstream mPLUG-Owl; inputs never include labels."""

import hashlib, json, re, sys, time
from pathlib import Path
import numpy as np
import os
import torch
from decord import VideoReader
from PIL import Image
from ..common import ROOT
from ..data import media_path

sys.path.insert(
    0,
    os.environ.get("VIDEOPHY2_UPSTREAM", str(ROOT / "third_party/videophy2/VIDEOPHY2")),
)
from template import PROMPT_RULE
from mplug_owl_video.processing_mplug_owl import (
    _tokenize_prompt,
    get_index,
    MplugOwlImageProcessor,
)
from mplug_owl_video.modeling_mplug_owl import MplugOwlForConditionalGeneration
from mplug_owl_video.configuration_mplug_owl import MplugOwlConfig
from transformers import LlamaTokenizer
from peft import LoraConfig, get_peft_model

TARGETS = (
    r".*language_model.*\.(q_proj|v_proj|k_proj|o_proj|gate_proj|down_proj|up_proj)"
)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_output(text):
    # Strict parsing; invalid output remains missing and counts as a failed prediction.
    m = re.fullmatch(r"\s*([012])\s*", text)
    return int(m[1]) if m else None


def processors(weights):
    return (
        LlamaTokenizer.from_pretrained(weights, local_files_only=True),
        MplugOwlImageProcessor.from_pretrained(weights, local_files_only=True),
    )


def prompt_ids(tokenizer, rule):
    # Match official media placeholders (64 learned queries + one learned end token).
    ids = _tokenize_prompt(PROMPT_RULE.format(rule=rule), tokenizer, add_BOS=True)
    assert ids.count(-2) == 65 and -1 not in ids
    return ids


def decode_video(row, media_root, image_processor, frames=32):
    path = media_path(row, media_root)
    t = time.perf_counter()
    vr = VideoReader(str(path), height=224, width=224, num_threads=1)
    indices = get_index(len(vr), frames).tolist()
    images = [Image.fromarray(vr[i].asnumpy()).convert("RGB") for i in indices]
    timestamps = vr.get_frame_timestamp(indices).tolist()
    decoded = time.perf_counter() - t
    t = time.perf_counter()
    pixels = image_processor(images, return_tensors="pt")["pixel_values"].permute(
        1, 0, 2, 3
    )
    return pixels, {
        "frame_indices": indices,
        "pts_intervals": timestamps,
        "decode_seconds": decoded,
        "preprocess_seconds": time.perf_counter() - t,
        "source_sha256": row["video_sha256"],
        "pixel_shape": list(pixels.shape),
        "pixel_sha256": hashlib.sha256(pixels.numpy().tobytes()).hexdigest(),
    }


def tiny_model():
    # Same upstream class and token/mask interfaces, random small weights for engineering ONLY.
    from transformers import LlamaConfig

    cfg = MplugOwlConfig(
        vision_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "image_size": 224,
            "patch_size": 14,
        },
        visual_abstractor_config={
            "hidden_size": 64,
            "encoder_hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
        },
        text_config=LlamaConfig(
            vocab_size=32000,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            pad_token_id=2,
        ).to_dict(),
        num_query_tokens=64,
    )
    return MplugOwlForConditionalGeneration(cfg)


def load_base(weights, tiny=False):
    if tiny:
        return tiny_model(), {"random_tiny_engineering_only": True}
    receipt = json.loads((Path(weights) / "weights_receipt.json").read_text())
    assert (
        receipt["revision"] == "2b908dfc044350a1441efc785235c0dc110f14e1"
        and not receipt["metadata_only"]
    )
    assert (
        digest(Path(weights) / "pytorch_model.bin")
        == receipt["files"]["pytorch_model.bin"]["sha256"]
    )
    base, info = MplugOwlForConditionalGeneration.from_pretrained(
        weights,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
        output_loading_info=True,
    )
    assert not any(
        info.get(k)
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ), info
    return base, info


def attach_lora(base, tiny=False):
    base.language_model.config.use_cache = False
    config = LoraConfig(
        target_modules=TARGETS,
        r=4 if tiny else 32,
        lora_alpha=4 if tiny else 32,
        lora_dropout=0.05,
        inference_mode=False,
    )
    model = get_peft_model(base, config)
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert ".lora_" in name, name
            param.data = param.data.float()
    if not tiny:
        base.language_model.gradient_checkpointing_enable()
        base.language_model.enable_input_require_grads()
    return model


def forward(model, batch):
    # Upstream writes its loss mask into labels; keep caller's targets immutable.
    return model(**{**batch, "labels": batch["labels"].clone()})
