"""Isolated last-query projection residual; the upstream Q/K/V code stays intact."""

import contextlib
from contextvars import ContextVar
import hashlib, json, sys
from pathlib import Path
from ..common import ROOT
from . import core as old
from .core import *

VARIANT = "R0"
CACHE = None
INIT_SEED = 20261130
_condition = ContextVar("rule_query_condition", default=None)


class RuleCache:
    def __init__(self, path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "manifest.json").read_text())
        assert self.meta["status"] == "passed" and not self.meta["identity"]["lora"]
        assert (
            self.meta["identity"]["base_sha256"]
            == "bdb3adb98355f6824198aa853d175827988a755ce703dc62fe2f61ce190c63ce"
        )
        assert digest(self.path / "vectors.pt") == self.meta["vector_sha256"]
        self.vectors = torch.load(
            self.path / "vectors.pt", map_location="cpu", weights_only=True
        )
        self.lookup = {r["rule_text"]: r["index"] for r in self.meta["entries"]}
        assert (
            self.vectors.shape == (len(self.lookup), 4096)
            and self.vectors.dtype == torch.bfloat16
        )
        assert torch.isfinite(self.vectors).all()
        self.sha = digest(self.path / "manifest.json")

    def get(self, rows):
        indices = []
        for row in rows:
            i = self.lookup[row["rule_text"]]
            assert self.meta["sample_to_index"][row["sample_id"]] == i
            indices.append(i)
        return self.vectors[indices]


def configure(variant, cache=None, seed=20261130):
    global VARIANT, CACHE, INIT_SEED
    assert variant in ("R0", "R1", "R2")
    VARIANT = variant
    INIT_SEED = seed
    CACHE = RuleCache(cache) if cache else None
    assert variant != "R2" or CACHE is not None


class QResidual(torch.nn.Module):
    def __init__(self, variant, d=1024, text_d=4096, seed=20261130):
        super().__init__()
        self.variant = variant
        rank = 24 if variant == "R1" else 8
        # Allocate/init on CPU inside a fork to preserve the original LoRA/dropout RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.down = torch.nn.Linear(d, rank, bias=False, dtype=torch.float32)
            self.up = torch.nn.Linear(rank, d, bias=False, dtype=torch.float32)
            self.rule = (
                torch.nn.Linear(text_d, rank, bias=False, dtype=torch.float32)
                if variant == "R2"
                else None
            )
            torch.nn.init.xavier_uniform_(self.down.weight, gain=1.0)
            if self.rule is not None:
                torch.nn.init.xavier_uniform_(self.rule.weight, gain=1.0)
            torch.nn.init.zeros_(self.up.weight)

    def forward(self, h, e):
        x = self.down(h.float())
        if self.variant == "R2":
            assert e is not None and e.shape[0] == h.shape[0]
            x = x * torch.tanh(
                self.rule(e.to(h.device, dtype=torch.float32))
            ).unsqueeze(1)
        else:
            assert e is None
        return self.up(x)


class RuleQueryModel(torch.nn.Module):
    def __init__(self, model, base, variant, seed, cache_sha=None):
        super().__init__()
        self.model = model
        self.variant = variant
        self.cache_sha = cache_sha
        # The base is already a child of the PEFT model; avoid registering it twice.
        object.__setattr__(self, "base", base)
        q = base.abstractor.encoder.layers[-1].crossattention.attention.query
        self.q_adapter = None
        if variant != "R0":
            self.q_adapter = QResidual(
                variant, q.in_features, base.language_model.config.hidden_size, seed
            ).to(q.weight.device)
            self.hook = q.register_forward_hook(self._query_hook)
        self.calls = 0
        self.last_delta_norm = None
        self.adapter_enabled = True

    def _query_hook(self, module, args, output):
        if not self.adapter_enabled:
            return output
        context = _condition.get()
        assert context is not None and context[0] is self, (
            "Q adapter called outside explicit per-call scope"
        )
        e = context[1]
        delta = self.q_adapter(args[0], e)
        assert delta.shape == output.shape and torch.isfinite(delta).all()
        self.calls += 1
        self.last_delta_norm = float(delta.detach().norm())
        return output + delta.to(output.dtype)

    @contextlib.contextmanager
    def scoped(self, rule_vectors):
        assert (rule_vectors is not None) == (self.variant == "R2")
        assert _condition.get() is None, (
            "Nested/concurrent mutable condition is forbidden"
        )
        token = _condition.set((self, rule_vectors))
        try:
            yield
        finally:
            _condition.reset(token)

    def forward(self, rule_vectors=None, **kwargs):
        with self.scoped(rule_vectors):
            return self.model(**kwargs)

    def generate(self, rule_vectors=None, **kwargs):
        with self.scoped(rule_vectors):
            return self.model.generate(**kwargs)

    def save_pretrained(self, path, **kwargs):
        path = Path(path)
        self.model.save_pretrained(path, **kwargs)
        if self.q_adapter is not None:
            torch.save(self.q_adapter.state_dict(), path / "q_adapter.pt")
        identity = {
            "variant": self.variant,
            "cache_manifest_sha256": self.cache_sha,
            "q_sha256": digest(path / "q_adapter.pt")
            if self.q_adapter is not None
            else None,
        }
        (path / "rule_query.json").write_text(json.dumps(identity, indent=2) + "\n")


def lora_hash(model):
    h = hashlib.sha256()
    for n, p in model.named_parameters():
        if ".lora_" in n:
            h.update(n.encode())
            h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def attach(base, tiny=False):
    model = old.attach(base, tiny)
    wrapped = RuleQueryModel(
        model, base, VARIANT, INIT_SEED, CACHE.sha if CACHE else None
    )
    params = [(n, p) for n, p in wrapped.named_parameters() if p.requires_grad]
    assert all(".lora_" in n or n.startswith("q_adapter.") for n, p in params)
    assert all(p.dtype == torch.float32 for n, p in params)
    if not tiny:
        assert sum(p.numel() for n, p in params) == 79953920 + (
            0 if VARIANT == "R0" else 49152
        )
    return wrapped


def reload_adapter(base, path):
    path = Path(path)
    identity = json.loads((path / "rule_query.json").read_text())
    base.language_model.config.use_cache = False
    assert identity["variant"] == VARIANT
    assert identity["cache_manifest_sha256"] == (CACHE.sha if CACHE else None)
    wrapped = RuleQueryModel(
        old.reload_adapter(base, path),
        base,
        VARIANT,
        INIT_SEED,
        CACHE.sha if CACHE else None,
    )
    if wrapped.q_adapter is not None:
        assert digest(path / "q_adapter.pt") == identity["q_sha256"]
        wrapped.q_adapter.load_state_dict(
            torch.load(path / "q_adapter.pt", map_location="cpu", weights_only=True),
            strict=True,
        )
    return wrapped


def batch(rows, pixels, tokenizer, device, dtype):
    b, m = old.batch(rows, pixels, tokenizer, device, dtype)
    if VARIANT == "R2":
        b["rule_vectors"] = CACHE.get(rows).to(device)
    return b, m


def infer(model, row, pixels, tokenizer, device, dtype, rule_vectors=None):
    prompt = torch.tensor([tokens(tokenizer, row["rule_text"])], device=device)
    extra = {}
    if VARIANT == "R2":
        extra["rule_vectors"] = (
            CACHE.get([row]).to(device) if rule_vectors is None else rule_vectors
        )
    ids = model.generate(
        input_ids=prompt,
        attention_mask=torch.ones_like(prompt),
        video_pixel_values=pixels.unsqueeze(0).to(device, dtype=dtype),
        do_sample=False,
        use_cache=True,
        max_new_tokens=1,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        **extra,
    )
    raw = tokenizer.decode(ids[0].tolist(), skip_special_tokens=True)
    return {
        "raw_output": raw,
        "raw_token_ids": ids[0].tolist(),
        "parsed_label": v1.parse_output(raw),
    }


def set_train(model, base):
    old.set_train(model, base)
