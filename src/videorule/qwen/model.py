"""Explicit local LoRA allowlists and last-valid-token three-class readout."""

import hashlib, math, re
import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, base, name, seed, rank=8, alpha=16):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        # Module-specific CPU RNG keeps language adapters identical across variants.
        gen = torch.Generator(device="cpu").manual_seed(
            (seed + int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)) % 2**63
        )
        a = torch.empty(rank, base.in_features, dtype=torch.float32)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=gen)
        self.lora_A = nn.Parameter(a.to(base.weight.device))
        self.lora_B = nn.Parameter(
            torch.zeros(
                base.out_features, rank, device=base.weight.device, dtype=torch.float32
            )
        )
        self.base.requires_grad_(False)

    def forward(self, x):
        base = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return base + delta.to(base.dtype)


def adapter_targets(base, variant):
    if variant not in ("Q-Frozen", "Q-Lang", "Q-LangVision"):
        raise ValueError(variant)
    if variant == "Q-Frozen":
        return []
    depth = base.config.vision_config.depth
    expected = [
        f"language_model.layers.{i}.self_attn.{proj}"
        for i in range(base.config.text_config.num_hidden_layers)
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj")
    ]
    if variant == "Q-LangVision":
        expected += [
            f"visual.blocks.{i}.attn.{proj}"
            for i in range(depth - 4, depth)
            for proj in ("qkv", "proj")
        ]
    modules = dict(base.named_modules())
    for name in expected:
        if name not in modules or not isinstance(modules[name], nn.Linear):
            raise ValueError("LoRA target absent/not Linear: " + name)
    return expected


def last_valid(hidden, mask):
    if mask.ndim != 2 or not mask.bool().any(dim=1).all():
        raise ValueError("Empty attention mask")
    positions = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    last = positions.masked_fill(~mask.bool(), -1).amax(dim=1)
    return hidden[torch.arange(len(hidden), device=hidden.device), last]


class Classifier(nn.Module):
    def __init__(
        self, base, variant, seed=20261130, rank=8, alpha=16, checkpointing=False
    ):
        super().__init__()
        self.backbone = base
        self.variant = variant
        base.requires_grad_(False)
        self.targets = adapter_targets(base, variant)
        for name in self.targets:
            parent, leaf = name.rsplit(".", 1)
            module = base.get_submodule(parent)
            setattr(
                module, leaf, LoRALinear(getattr(module, leaf), name, seed, rank, alpha)
            )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.head = nn.Linear(
                base.config.text_config.hidden_size, 3, dtype=torch.float32
            )
        self.head.to(next(base.parameters()).device)
        self.backbone.config.text_config.use_cache = False
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0
        if checkpointing and variant != "Q-Frozen":
            base.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        for name, p in self.named_parameters():
            allowed = name.startswith("head.") or name.endswith((".lora_A", ".lora_B"))
            if p.requires_grad != allowed:
                raise ValueError("Unexpected trainable parameter: " + name)

    def features(self, inputs):
        # No detach/no_grad on visual path: frozen merger still passes gradients.
        output = self.backbone(**inputs, use_cache=False, return_dict=True)
        return last_valid(output.last_hidden_state, inputs["attention_mask"])

    def forward(self, inputs):
        return self.head(self.features(inputs).float())

    def parameter_report(self):
        params = {n: p.numel() for n, p in self.named_parameters() if p.requires_grad}
        return {
            "total": sum(p.numel() for p in self.parameters()),
            "trainable": sum(params.values()),
            "head": sum(v for n, v in params.items() if n.startswith("head.")),
            "language": sum(v for n, v in params.items() if "language_model" in n),
            "vision": sum(v for n, v in params.items() if "visual." in n),
            "targets": self.targets,
            "trainable_names": params,
        }


def class_weights(counts=(333, 1468, 176)):
    u = torch.tensor(
        [min(2, math.sqrt(sum(counts) / (3 * n))) for n in counts], dtype=torch.float32
    )
    return u / u.mean()


def weighted_loss(logits, labels, weights, logical_batch_size):
    return (
        F.cross_entropy(logits.float(), labels, reduction="none") * weights[labels]
    ).sum() / logical_batch_size


def optimizer(model, recipe, weight_decay=0.01):
    groups = []
    for region, lr in [
        ("head", recipe["head_lr"]),
        ("language", recipe["language_lr"]),
        ("vision", recipe["vision_lr"]),
    ]:
        for bias in (False, True):
            params = [
                p
                for n, p in model.named_parameters()
                if p.requires_grad
                and (
                    (region == "head" and n.startswith("head."))
                    or (region == "language" and "language_model" in n)
                    or (region == "vision" and "visual." in n)
                )
                and n.endswith("bias") == bias
            ]
            if params:
                groups.append(
                    {
                        "params": params,
                        "lr": lr,
                        "weight_decay": 0.0 if bias else weight_decay,
                        "region": region,
                    }
                )
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)


import collections, json
from pathlib import Path
from safetensors import safe_open
from transformers import Qwen3VLForConditionalGeneration


def validate_loading_info(info):
    bad = {
        k: info.get(k)
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        if info.get(k)
    }
    if bad:
        raise RuntimeError(
            "Incomplete pretrained checkpoint loading: " + json.dumps(bad, default=str)
        )


def load_base(weights, device="cuda"):
    weights = Path(weights)
    # Official checkpoint is keyed model.language_model.* and model.visual.*.
    # Base Qwen3VLModel has base_model_prefix='', so loading it directly does
    # not strip model. in Transformers4.57.3. Load the published wrapper first.
    wrapper, info = Qwen3VLForConditionalGeneration.from_pretrained(
        weights,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    validate_loading_info(info)
    base = wrapper.model
    del wrapper
    index = json.loads((weights / "model.safetensors.index.json").read_text())
    params = dict(base.named_parameters())
    expected = {"model." + name for name in params}
    if set(index["weight_map"]) != expected:
        raise RuntimeError("Checkpoint tensor coverage differs from complete backbone")
    by_shard = collections.defaultdict(list)
    for name in sorted(params):
        by_shard[index["weight_map"]["model." + name]].append(name)
    digest = hashlib.sha256()
    dtypes = collections.Counter()
    count = 0
    numel = 0
    for filename, names in sorted(by_shard.items()):
        with safe_open(str(weights / filename), framework="pt", device="cpu") as reader:
            for name in names:
                stored = reader.get_tensor("model." + name)
                actual = params[name].detach()
                if actual.device.type != "cpu":
                    raise RuntimeError("Audit must run before GPU transfer")
                if actual.shape != stored.shape or not torch.equal(
                    actual, stored.to(actual.dtype)
                ):
                    raise RuntimeError(
                        "Loaded tensor differs from official checkpoint: " + name
                    )
                digest.update(name.encode())
                digest.update(actual.contiguous().view(torch.uint8).numpy().tobytes())
                dtypes[str(stored.dtype)] += 1
                count += 1
                numel += actual.numel()
    base._pretrained_load_audit = {
        "status": "passed",
        "loader": "Qwen3VLForConditionalGeneration.from_pretrained(...).model",
        "missing_keys": info.get("missing_keys", []),
        "unexpected_keys": info.get("unexpected_keys", []),
        "mismatched_keys": info.get("mismatched_keys", []),
        "all_backbone_tensors_equal_to_checkpoint": True,
        "tensor_count": count,
        "numel": numel,
        "stored_dtypes": dict(dtypes),
        "backbone_sha256": digest.hexdigest(),
        "checkpoint_index_sha256": hashlib.sha256(
            (weights / "model.safetensors.index.json").read_bytes()
        ).hexdigest(),
    }
    print("PRETRAINED_TENSORS_VERIFIED", count, numel, digest.hexdigest(), flush=True)
    return base.to(device)
