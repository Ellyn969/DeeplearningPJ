"""Canonical one-digit rule answers; full-vocabulary digit-only FP32 cross entropy."""

import hashlib, json, os, sys, time
from pathlib import Path
from ..common import ROOT
from . import runtime as v1
import torch
from mplug_owl_video.processing_mplug_owl import _tokenize_prompt
from template import PROMPT_RULE
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file

processors = v1.processors
decode_video = v1.decode_video
digest = v1.digest


def tokens(tokenizer, rule, label=None):
    prompt = v1.prompt_ids(tokenizer, rule)
    if label is None:
        return prompt
    assert label in (0, 1, 2)
    full = _tokenize_prompt(
        PROMPT_RULE.format(rule=rule) + str(label), tokenizer, add_BOS=True
    )
    assert full[: len(prompt)] == prompt, "Answer changed the prompt boundary"
    suffix = full[len(prompt) :]
    assert suffix == [class_ids(tokenizer)[label]], suffix
    assert len(full) <= 2048, "Silent truncation forbidden"
    return prompt, suffix


def class_ids(tokenizer):
    return [tokenizer.convert_tokens_to_ids(str(x)) for x in (0, 1, 2)]


def batch(rows, pixels, tokenizer, device, dtype):
    pairs = [tokens(tokenizer, r["rule_text"], r["label"]) for r in rows]
    n = max(len(p) + 1 for p, a in pairs)
    ids = torch.full((len(rows), n), tokenizer.eos_token_id, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    attention = torch.zeros_like(ids)
    for i, (p, a) in enumerate(pairs):
        ids[i, : len(p) + 1] = torch.tensor(p + a)
        labels[i, len(p)] = a[0]
        attention[i, : len(p) + 1] = 1
    assert (labels != -100).sum() == len(rows)
    assert (labels[ids < 0] == -100).all() and (labels[attention == 0] == -100).all()
    kwargs = {
        "input_ids": ids,
        "labels": labels,
        "attention_mask": attention,
        "num_images": torch.zeros(len(rows), dtype=torch.long),
        "num_videos": torch.ones(len(rows), dtype=torch.long),
        "non_padding_mask": attention[:, 1:],
        "non_media_mask": (ids[:, 1:] >= 0).long(),
        "prompt_mask": (labels[:, 1:] != -100).long(),
    }
    kwargs = {k: v.to(device) for k, v in kwargs.items()}
    kwargs.update(
        pixel_values=None,
        video_pixel_values=torch.stack(pixels).to(device, dtype=dtype),
    )
    return kwargs, {
        "positions": [len(p) - 1 for p, a in pairs],
        "answer_ids": [a for p, a in pairs],
        "prompt_lengths": [len(p) for p, a in pairs],
        "supervised_tokens": len(rows),
        "padding_tokens": int((attention == 0).sum()),
    }


def forward_digits(model, b, meta):
    # Keep the upstream causal/visual path. Compute the optimized loss separately in FP32.
    output = v1.forward(model, b)
    ii = torch.arange(len(meta["positions"]), device=output.logits.device)
    logits = output.logits[ii, meta["positions"]].float()
    targets = b["labels"][ii, torch.tensor(meta["positions"], device=ii.device) + 1]
    loss = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    return loss, logits


def infer(model, row, pixels, tokenizer, device, dtype):
    prompt = torch.tensor([tokens(tokenizer, row["rule_text"])], device=device)
    ids = model.generate(
        input_ids=prompt,
        attention_mask=torch.ones_like(prompt),
        video_pixel_values=pixels.unsqueeze(0).to(device, dtype=dtype),
        do_sample=False,
        use_cache=True,
        max_new_tokens=1,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    raw = tokenizer.decode(ids[0].tolist(), skip_special_tokens=True)
    return {
        "raw_output": raw,
        "raw_token_ids": ids[0].tolist(),
        "parsed_label": v1.parse_output(raw),
    }


def set_train(model, base):
    model.train()
    base.vision_model.eval()
    base.abstractor.eval()


def strict_base(weights, tiny=False):
    base, info = v1.load_base(weights, tiny)
    if tiny:
        return base, {"tiny": True, "loading": info}
    # Independent full tensor identity check, stronger than warning-free from_pretrained.
    state = torch.load(
        Path(weights) / "pytorch_model.bin",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    actual = base.state_dict()
    assert set(state) == set(actual), (len(state), len(actual))
    count = 0
    parameters = 0
    for name, saved in state.items():
        got = actual[name]
        assert torch.equal(got, saved.to(got.dtype)), name
        count += 1
        parameters += got.numel()
    del state, actual
    return base, {
        "loading": info,
        "all_checkpoint_tensors_exact_after_dtype_cast": True,
        "tensors": count,
        "elements": parameters,
    }


def attach(base, tiny=False):
    return v1.attach_lora(base, tiny)


def reload_adapter(base, path):
    model = get_peft_model(base, LoraConfig.from_pretrained(path))
    for n, p in model.named_parameters():
        if ".lora_" in n:
            p.data = p.data.float()
    state = load_file(str(Path(path) / "adapter_model.safetensors"))
    result = set_peft_model_state_dict(model, state)
    assert not result.unexpected_keys
    for n, p in model.named_parameters():
        if ".lora_" in n:
            assert torch.equal(
                p.detach().cpu(), state[n.replace(".default.weight", ".weight")]
            ), n
    return model


def metrics(rows):
    confusion = [[0] * 4 for _ in range(3)]
    for r in rows:
        confusion[r["target"]][
            r["parsed_label"] if r["parsed_label"] in (0, 1, 2) else 3
        ] += 1
    classes = []
    for c in range(3):
        tp = confusion[c][c]
        support = sum(confusion[c])
        pred = sum(row[c] for row in confusion)
        precision = tp / pred if pred else 0.0
        recall = tp / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        classes.append(
            {
                "label": c,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )
    return {
        "macro_f1": sum(c["f1"] for c in classes) / 3,
        "accuracy": sum(confusion[c][c] for c in range(3)) / len(rows),
        "classes": classes,
        "confusion_true_012_pred_012_invalid": confusion,
        "parse_failures": sum(row[3] for row in confusion),
        "samples": len(rows),
    }


class CardMonitor:
    def __init__(self, enabled=True):
        import threading

        self.start = time.perf_counter()
        self.samples = []
        self.errors = []
        self.stop = threading.Event()
        self.thread = None
        if enabled:
            self.uuid = str(torch.cuda.get_device_properties(0).uuid)
            if not self.uuid.startswith("GPU-"):
                self.uuid = "GPU-" + self.uuid
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()

    def run(self):
        import subprocess

        while not self.stop.is_set():
            try:
                parts = (
                    subprocess.check_output(
                        [
                            "nvidia-smi",
                            "--id=" + self.uuid,
                            "--query-gpu=memory.used,utilization.gpu",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                        timeout=5,
                    )
                    .strip()
                    .split(",")
                )
                self.samples.append(
                    {
                        "seconds": time.perf_counter() - self.start,
                        "memory_mib": float(parts[0]),
                        "utilization": float(parts[1]),
                    }
                )
            except Exception as e:
                self.errors.append(repr(e))
            self.stop.wait(2)

    def finish(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=6)
        return {
            "samples": self.samples,
            "errors": self.errors,
            "whole_card_peak_mib": max(
                (v["memory_mib"] for v in self.samples), default=None
            ),
            "includes_other_processes": True,
        }
