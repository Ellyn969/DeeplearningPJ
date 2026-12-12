"""Portable, frozen-feature VideoMAE/MiniLM single-block reader (v1)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from transformers import BertConfig
from transformers.models.bert.modeling_bert import BertLayer


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def seed_all(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def model_hash(model, frozen_only=False):
    h = hashlib.sha256()
    names = {n for n, p in model.named_parameters() if not p.requires_grad}
    for name, value in sorted(model.state_dict().items()):
        if frozen_only and name not in names:
            continue
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def save_model(model, path):
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
        str(path),
    )


class LoRALinear(nn.Module):
    def __init__(self, base, rank=4, alpha=8):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale


class JointReader(nn.Module):
    def __init__(self, bert_config, block_state, variant="full"):
        super().__init__()
        if variant not in ("full", "null", "queryoff"):
            raise ValueError("Unknown variant")
        self.variant = variant
        config = BertConfig.from_dict(bert_config)
        config._attn_implementation = "eager"
        self.block = BertLayer(config)
        self.block.load_state_dict(block_state, strict=True)
        self.block.requires_grad_(False)
        self.block.attention.self.query = LoRALinear(self.block.attention.self.query)
        self.block.attention.self.value = LoRALinear(self.block.attention.self.value)
        self.rule = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 64), nn.GELU())
        self.keys = nn.ModuleList([nn.Linear(768, 64) for _ in range(2)])
        self.queries = nn.Parameter(torch.randn(2, 2, 64) * 0.02)
        self.project = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 384))
        self.layer_embed = nn.Parameter(torch.randn(2, 384) * 0.02)
        self.slot_embed = nn.Parameter(torch.randn(2, 384) * 0.02)
        self.visual_embed = nn.Parameter(torch.randn(384) * 0.02)
        self.visual_norm = nn.LayerNorm(384)
        self.heads = nn.ModuleList([nn.Linear(384, 1) for _ in range(2)])
        if variant == "queryoff":
            self.rule.requires_grad_(False)

    def forward(
        self,
        spatial,
        h5,
        text_mask,
        times,
        duration,
        valid,
        coverage,
        *,
        query_h5=None,
        query_mask=None,
        return_details=False,
    ):
        b, layers, t, s, d = spatial.shape
        if (
            (layers, t, s, d) != (2, 32, 49, 768)
            or h5.shape[0] != b
            or h5.shape[2] != 384
        ):
            raise ValueError("Input dimensions changed")
        if h5.shape[1] > 256 or not text_mask.any(-1).all() or not valid.any(-1).all():
            raise ValueError("Invalid mask/length")
        # Null control never receives real visual content, duration or geometry.
        if self.variant == "null":
            spatial = torch.zeros_like(spatial)
            times = torch.linspace(0, 1, 32, device=spatial.device)[None].expand(b, -1)
            duration = torch.ones(b, device=spatial.device)
            valid = torch.ones((b, 32), device=spatial.device, dtype=torch.bool)
            coverage = torch.ones((b, 32, 49), device=spatial.device)
        qr = h5 if query_h5 is None else query_h5
        qm = text_mask if query_mask is None else query_mask
        mean = (qr * qm[..., None]).sum(1) / qm.sum(1, keepdim=True)
        condition = self.rule(mean)
        if self.variant == "queryoff":
            condition = torch.zeros_like(condition)
        visible = valid[:, :, None] & (coverage > 0)
        safe = coverage.float().masked_fill(~valid[:, :, None], 0).clone()
        safe[:, :, 0] = torch.where(valid, safe[:, :, 0], 1.0)
        prior = safe.clamp_min(1e-8).log()
        slots = []
        attentions = []
        for layer in range(2):
            values = spatial[:, layer].float().masked_fill(~visible[:, :, :, None], 0)
            values = F.layer_norm(values, (768,))
            query = self.queries[layer][None] + condition[:, None]
            score = (
                torch.einsum("btsd,bqd->btqs", self.keys[layer](values), query) / 8.0
            )
            score = (score + prior[:, :, None]).masked_fill(
                safe[:, :, None] <= 0, -torch.inf
            )
            attention = score.softmax(-1)
            z = torch.einsum("btqs,btsd->btqd", attention, values)
            slots.append(z.masked_fill(~valid[:, :, None, None], 0))
            if return_details:
                attentions.append(attention)
        z = self.project(torch.stack(slots, 1))  # B,2,32,2,384
        u = times.float() / duration[:, None]
        frequencies = 10000 ** (
            2 * torch.arange(192, device=z.device, dtype=torch.float32) / 384
        )
        phase = 31 * u[:, :, None] / frequencies[None, None]
        pe = torch.stack((phase.sin(), phase.cos()), -1).flatten(-2)
        z = z + pe[:, None, :, None, :] + self.layer_embed[None, :, None, None, :]
        z = z + self.slot_embed[None, None, None, :, :] + self.visual_embed
        z = self.visual_norm(z).reshape(b, 128, 384)
        visual_valid = valid[:, None, :, None].expand(b, 2, 32, 2).reshape(b, 128)
        full_mask = torch.cat((visual_valid, text_mask.bool()), 1)
        mask = torch.zeros_like(full_mask, dtype=z.dtype).masked_fill(
            ~full_mask, -torch.inf
        )[:, None, None, :]
        joint = torch.cat((z, h5.float()), 1)
        output = self.block(joint, attention_mask=mask)[0][:, :128].reshape(
            b, 2, 32, 2, 384
        )
        weight = valid[:, None, :, None, None].float()
        pooled = (output * weight).sum((1, 2)) / (2 * valid.sum(1))[:, None, None]
        cbd = self.heads[0](pooled[:, 0]).squeeze(-1)
        vio = self.heads[1](pooled[:, 1]).squeeze(-1)
        decidable = F.logsigmoid(-cbd)
        logp = torch.stack(
            (
                decidable + F.logsigmoid(vio),
                decidable + F.logsigmoid(-vio),
                F.logsigmoid(cbd),
            ),
            -1,
        )
        if return_details:
            return logp, {
                "visual_summary": pooled,
                "attention": torch.stack(attentions, 1),
            }
        return logp


class PackedData:
    """Hash-verified development-only pack; no test rows enter training."""

    def __init__(self, root, verify=True):
        self.root = Path(root)
        self.manifest = read(self.root / "manifest.json")
        if self.manifest["status"] != "passed" or self.manifest["test_used"]:
            raise ValueError("Invalid development attestation")
        if verify:
            for name, digest in self.manifest["file_hashes"].items():
                if sha(self.root / name) != digest:
                    raise ValueError("Changed pack: " + name)
        self.rows = read(self.root / "rows.json")
        self.meta = load_file(str(self.root / "metadata.safetensors"))
        self.text = load_file(str(self.root / "text_h5.safetensors"))
        self.spatial_file = safe_open(
            str(self.root / "spatial.safetensors"), framework="pt", device="cpu"
        )
        self.spatial = self.spatial_file.get_tensor("spatial")
        self.labels = torch.tensor([r["label"] for r in self.rows], dtype=torch.long)
        self.partitions = {
            p: [i for i, r in enumerate(self.rows) if r["partition"] == p]
            for p in ("train", "validation")
        }
        if [len(self.partitions[p]) for p in ("train", "validation")] != [1977, 452]:
            raise ValueError("Unexpected data scope")
        if len(self.rows) != 2429 or any(
            r["partition"] not in self.partitions for r in self.rows
        ):
            raise ValueError("Non-development row")

    def batch(self, ids, device="cuda", donors=None):
        v = self.meta["row_video"][ids]
        rules = self.meta["row_rule"][ids]
        offsets = self.text["offsets"]
        lengths = offsets[rules + 1] - offsets[rules]
        h = torch.zeros((len(ids), int(lengths.max()), 384), dtype=torch.float32)
        m = torch.zeros(h.shape[:2], dtype=torch.bool)
        for j, r in enumerate(rules.tolist()):
            values = self.text["h5"][offsets[r] : offsets[r + 1]]
            h[j, : len(values)] = values
            m[j, : len(values)] = True
        return (
            self.spatial[v].to(device),
            h.to(device),
            m.to(device),
            self.meta["times"][v].to(device),
            self.meta["duration"][v].to(device),
            self.meta["valid"][v].to(device),
            self.meta["coverage"][v].to(device),
        )


def make_model(data, variant, seed, device):
    seed_all(seed)
    model = JointReader(
        read(data.root / "bert_config.json"),
        load_file(str(data.root / "block.safetensors")),
        variant,
    )
    path = data.root / f"initial_s{seed}.safetensors"
    model.load_state_dict(load_file(str(path)), strict=True)
    return model.to(device)


def metrics(labels, probabilities):
    pred = probabilities.argmax(-1)
    cm = torch.zeros((3, 3), dtype=torch.int64)
    for y, p in zip(labels.tolist(), pred.tolist()):
        cm[y, p] += 1
    tp = cm.diag().double()
    denom = cm.sum(0) + cm.sum(1)
    f1 = torch.where(denom > 0, 2 * tp / denom, torch.zeros(3, dtype=torch.float64))
    return {
        "macro_f1": float(f1.mean()),
        "per_class_f1": f1.tolist(),
        "accuracy": float(tp.sum() / cm.sum()),
        "confusion_matrix": cm.tolist(),
        "predicted_counts": cm.sum(0).tolist(),
    }


def epoch_order(ids, seed, epoch):
    n = int(hashlib.sha256(f"{seed}:{epoch}".encode()).hexdigest()[:16], 16)
    gen = torch.Generator().manual_seed(n)
    return [ids[i] for i in torch.randperm(len(ids), generator=gen).tolist()]


def optimizer_for(model, cfg):
    lora = []
    other = []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (lora if n.endswith((".A", ".B")) else other).append(p)
    return torch.optim.AdamW(
        [
            {"params": other, "lr": cfg["head_lr"]},
            {"params": lora, "lr": cfg["lora_lr"]},
        ],
        weight_decay=cfg["weight_decay"],
    )
