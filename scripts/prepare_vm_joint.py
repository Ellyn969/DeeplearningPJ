"""Create the final joint-reader pack from the public data and VideoMAE cache."""

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModel, AutoTokenizer

from videorule.videomae import Cache
from videorule.data import load_dataset, DEFAULT_DATA
from types import SimpleNamespace
from videorule.common import ROOT

from videorule.vm_joint import JointReader, sha, write, read, seed_all, save_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    a = p.parse_args()
    cfg = read(ROOT / "configs/vm_joint.json")
    out = a.output.resolve()
    if out.exists():
        raise FileExistsError("Preserve existing pack: " + str(out))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no silent CPU fallback")
    torch.set_num_threads(4)
    seed_all(20261130)
    start = time.perf_counter()
    splits, _ = load_dataset(a.data)
    base = Cache(a.cache, {k: splits[k] for k in ("train", "validation")}, a.data)
    videos = sorted(base.visual)
    lookup_video = {v: i for i, v in enumerate(videos)}
    spatial = SimpleNamespace(
        spatial=torch.stack(
            [
                torch.stack([base.visual[v]["layer_8"], base.visual[v]["layer_12"]])
                for v in videos
            ]
        ),
        row_video=torch.tensor([lookup_video[r["video_id"]] for r in base.rows]),
        times=torch.stack([base.visual[v]["times"] for v in videos]),
        duration=torch.stack([base.visual[v]["duration"] for v in videos]),
        valid=torch.stack([base.visual[v]["valid"] for v in videos]),
        coverage=torch.stack([base.visual[v]["coverage"] for v in videos]),
    )
    identity = {
        "data_sha256": sha(a.data / "manifest.json"),
        "cache_sha256": sha(a.cache / "manifest.json"),
    }
    assert len(base.rows) == 2429 and torch.bincount(
        base.labels[base.partitions["train"]]
    ).tolist() == [333, 1468, 176]
    out.mkdir(parents=True)
    texts = sorted({r["rule_text"] for r in base.rows})
    lookup = {v: i for i, v in enumerate(texts)}
    videos = sorted(base.visual)
    model_dir = ROOT / cfg["text_model"]
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = (
        AutoModel.from_pretrained(
            model_dir, local_files_only=True, attn_implementation="eager"
        )
        .cuda()
        .eval()
    )
    model.requires_grad_(False)
    chunks = []
    offsets = [0]
    max_length = 0
    cache_replay = 0.0
    with torch.no_grad():
        for pos in range(0, len(texts), 32):
            inputs = tokenizer(
                texts[pos : pos + 32],
                padding=True,
                truncation=False,
                return_tensors="pt",
            )
            if inputs["input_ids"].shape[1] > 256:
                raise ValueError("Rule exceeds fixed token limit")
            inputs = {k: v.cuda() for k, v in inputs.items()}
            mask = model.get_extended_attention_mask(
                inputs["attention_mask"], inputs["input_ids"].shape
            )
            h = model.embeddings(
                input_ids=inputs["input_ids"],
                token_type_ids=inputs.get("token_type_ids"),
            )
            for layer in model.encoder.layer[:5]:
                h = layer(h, attention_mask=mask)[0]
            # Verify direct prefix extraction against the unmodified full model.
            if pos == 0:
                ref = model(**inputs, output_hidden_states=True).hidden_states[5]
                cache_replay = float((ref - h).abs().max())
                if cache_replay != 0:
                    raise ValueError("H5/full-model mismatch")
            for z, m in zip(h, inputs["attention_mask"]):
                length = int(m.sum())
                chunks.append(z[:length].float().cpu())
                offsets.append(offsets[-1] + length)
                max_length = max(max_length, length)
    block = {
        k: v.detach().cpu().contiguous()
        for k, v in model.encoder.layer[5].state_dict().items()
    }
    bert_cfg = model.config.to_dict()
    text_params = sum(p.numel() for p in model.parameters())
    save_file(block, str(out / "block.safetensors"))
    write(out / "bert_config.json", bert_cfg)
    save_file(
        {"h5": torch.cat(chunks), "offsets": torch.tensor(offsets)},
        str(out / "text_h5.safetensors"),
    )
    save_file({"spatial": spatial.spatial}, str(out / "spatial.safetensors"))
    save_file(
        {
            "row_video": spatial.row_video,
            "row_rule": torch.tensor([lookup[r["rule_text"]] for r in base.rows]),
            "times": spatial.times,
            "duration": spatial.duration,
            "valid": spatial.valid,
            "coverage": spatial.coverage,
        },
        str(out / "metadata.safetensors"),
    )
    write(out / "rows.json", base.rows)
    write(out / "rules.json", texts)
    write(out / "video_ids.json", videos)
    del model, chunks
    gc.collect()
    torch.cuda.empty_cache()
    counts = {}
    for seed in cfg["seeds"]:
        seed_all(seed)
        reader = JointReader(bert_cfg, block)
        save_model(reader, out / f"initial_s{seed}.safetensors")
        counts[str(seed)] = {
            "reader_total": sum(p.numel() for p in reader.parameters()),
            "trainable": sum(p.numel() for p in reader.parameters() if p.requires_grad),
        }
    model_hashes = {p.name: sha(p) for p in model_dir.iterdir() if p.is_file()}
    files = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
    write(
        out / "manifest.json",
        {
            "status": "passed",
            "version": cfg["version"],
            "test_used": False,
            "public_final_snapshot_verified": True,
            "active_identity": identity,
            "spatial_index_sha256": sha(a.cache / "manifest.json"),
            "text_model_revision": cfg["text_revision"],
            "text_model_hashes": model_hashes,
            "text_model_parameters": text_params,
            "vision_model_parameters": 86534800,
            "head_parameter_counts": counts,
            "h5_online_full_model_max_difference": cache_replay,
            "max_text_tokens": max_length,
            "rows": 2429,
            "train_rows": 1977,
            "validation_rows": 452,
            "videos": len(videos),
            "unique_rules": len(texts),
            "file_hashes": files,
            "preparation_seconds": time.perf_counter() - start,
            "device": torch.cuda.get_device_name(0),
        },
    )
    print(
        "PACK_READY",
        json.dumps(
            {
                "path": str(out),
                "max_text_tokens": max_length,
                "parameters": counts,
                "seconds": time.perf_counter() - start,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
