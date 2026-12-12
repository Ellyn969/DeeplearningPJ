"""Local Qwen native-input extraction, frozen-head controls, and LoRA training."""

import argparse
import json
import math
import time
from pathlib import Path
import torch
from torch import nn
from ..common import ROOT, file_hash, read_json, write_json, write_jsonl
from ..data import DEFAULT_DATA, load_dataset


class CachedHead(nn.Module):
    def __init__(self, seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.head = nn.Linear(2560, 3, dtype=torch.float32)

    def forward(self, x):
        return self.head(x.float())


class Inputs:
    """Check each source hash and record deterministic native input identities."""

    def __init__(self, weights, media_root, protocol, output):
        self.processor = load_processor(weights)
        self.pad = self.processor.tokenizer.pad_token_id
        self.media_root = media_root
        self.protocol = protocol
        self.expected = {}
        self.output = output
        if self.output.exists():
            self.expected = read_json(self.output)

    def get(self, row):
        inp, record = prepare(self.processor, row, self.media_root, self.protocol)
        sid = row["sample_id"]
        if (
            sid in self.expected
            and self.expected[sid]["input_identity"] != record["input_identity"]
        ):
            raise ValueError("Changed native input: " + sid)
        self.expected[sid] = record
        write_json(self.output, self.expected)
        return inp

    def batch(self, rows):
        return collate([self.get(r) for r in rows], self.pad)


def text_input(processor, rule, template):
    text = template.format(original_rule_text=rule)
    messages = [{"role": "user", "content": [{"type": "text", "text": text}]}]
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    batch = processor(
        text=[prompt], return_tensors="pt", padding=False, truncation=False
    )
    if set(batch) != {"input_ids", "attention_mask"}:
        raise ValueError("Unexpected text input fields")
    blocked = ("<|video_pad|>", "<|image_pad|>", "<|vision_start|>", "<|vision_end|>")
    ids = batch["input_ids"][0].tolist()
    blocked_ids = {
        i
        for i in processor.tokenizer.convert_tokens_to_ids(list(blocked))
        if i is not None
    }
    if any(t in prompt for t in blocked) or set(ids) & blocked_ids:
        raise ValueError("Visual token in text-only input")
    if not ids or len(ids) > 8192 or len(ids) != int(batch["attention_mask"].sum()):
        raise ValueError("Unexpected padding/truncation")
    return dict(batch)


def restored_model(args):
    base = load_base(args.weights, args.device)
    model = Classifier(base, args.variant, seed=20261130)
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        identity = checkpoint["identity"]
        if identity.get("variant") != args.variant or identity.get(
            "protocol"
        ) != read_json(args.config):
            raise ValueError("Adapter checkpoint variant/protocol differs")
        if identity["provenance"]["data_sha256"] != file_hash(
            args.data / "manifest.json"
        ):
            raise ValueError("Adapter belongs to another data release")
        if identity["base_audit"] != base._pretrained_load_audit:
            raise ValueError("Adapter backbone identity differs")
        t.restore_trainables(model, checkpoint["trainables"])
    return model.eval()


def extract(args, splits, cfg):
    if args.arm == "Text" and args.variant != "Q-Frozen":
        raise ValueError("The text-only comparison uses the frozen base")
    args.output.mkdir(parents=True, exist_ok=False)
    model = restored_model(args)
    model.requires_grad_(False)
    processor = load_processor(args.weights)
    spec = {
        "arm": args.arm,
        "variant": args.variant,
        "protocol": cfg,
        "checkpoint_sha256": file_hash(args.checkpoint) if args.checkpoint else None,
        "base_audit": model.backbone._pretrained_load_audit,
        "data_sha256": file_hash(args.data / "manifest.json"),
        "source_sha256": {
            f.name: file_hash(f) for f in Path(__file__).parent.glob("*.py")
        },
        "processor_sha256": {
            f.name: file_hash(f)
            for f in args.weights.iterdir()
            if f.is_file()
            and f.suffix in (".json", ".txt", ".model")
            and f.name != "weights_receipt.json"
        },
        "files": {},
    }
    for split in args.splits:
        values = []
        records = []
        dedup = {}
        for i, row in enumerate(splits[split]):
            key = row["rule_text"] if args.arm == "Text" else None
            if key is not None and key in dedup:
                feature = dedup[key]
            else:
                if args.arm == "Text":
                    inputs = text_input(processor, row["rule_text"], cfg["prompt"])
                else:
                    inputs, record = prepare(processor, row, args.media_root, cfg)
                    records.append(record)
                    inputs = collate([inputs], processor.tokenizer.pad_token_id)
                with torch.inference_mode():
                    feature = (
                        model.features(
                            {k: v.to(args.device) for k, v in inputs.items()}
                        )
                        .float()
                        .cpu()[0]
                    )
                if key is not None:
                    dedup[key] = feature
            if feature.shape != (2560,) or not torch.isfinite(feature).all():
                raise ValueError("Invalid frozen representation")
            values.append(feature)
            if (i + 1) % 20 == 0:
                print(split, i + 1, len(splits[split]), flush=True)
        path = args.output / (split + ".pt")
        torch.save(
            {
                "features": torch.stack(values),
                "sample_ids": [r["sample_id"] for r in splits[split]],
                "labels": [r["label"] for r in splits[split]],
                "split": split,
            },
            path,
        )
        write_jsonl(args.output / (split + "_inputs.jsonl"), records)
        spec["files"][path.name] = file_hash(path)
        write_json(args.output / "manifest.json", spec)


def cache(args, splits):
    manifest = read_json(args.cache / "manifest.json")
    values = {}
    if manifest["data_sha256"] != file_hash(args.data / "manifest.json"):
        raise ValueError("Feature cache belongs to another final snapshot")
    if manifest["source_sha256"] != {
        f.name: file_hash(f) for f in Path(__file__).parent.glob("*.py")
    }:
        raise ValueError("Qwen implementation changed after feature extraction")
    for split, rows in splits.items():
        path = args.cache / (split + ".pt")
        if file_hash(path) != manifest["files"][path.name]:
            raise ValueError("Changed cache")
        item = torch.load(path, map_location="cpu", weights_only=True)
        if (
            item["split"] != split
            or item["sample_ids"] != [r["sample_id"] for r in rows]
            or item["labels"] != [r["label"] for r in rows]
        ):
            raise ValueError("Cache row identity mismatch")
        if (
            item["features"].shape != (len(rows), 2560)
            or not torch.isfinite(item["features"]).all()
        ):
            raise ValueError("Invalid feature bank")
        values[split] = item["features"]
    return values


def train_head(args, splits, cfg):
    # Both arms use identical CPU/FP32 arithmetic and one-row accumulation.
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    t.seed_all(args.seed)
    values = cache(args, {s: splits[s] for s in ("train", "validation")})
    args.output.mkdir(parents=True, exist_ok=False)
    model = CachedHead(args.seed)
    opt = optimizer(model, cfg["training"]["recipes"]["R1"])
    rates = [g["lr"] for g in opt.param_groups]
    tr = splits["train"]
    va = splits["validation"]
    labels = torch.tensor([r["label"] for r in tr])
    weights = class_weights(tuple(torch.bincount(labels, minlength=3).tolist()))
    total = math.ceil(len(tr) / 16) * 10
    step = 0
    best = -1.0
    history = []
    identity = {
        "arm": read_json(args.cache / "manifest.json")["arm"],
        "seed": args.seed,
        "selection": args.selection,
        "cache_sha256": file_hash(args.cache / "manifest.json"),
        "data_sha256": file_hash(args.data / "manifest.json"),
        "epochs": 10,
        "feature_identity": {
            k: v
            for k, v in read_json(args.cache / "manifest.json").items()
            if k != "files"
        },
    }
    for epoch in range(10):
        model.train()
        order = t.order_for_epoch(len(tr), args.seed, epoch)
        for start in range(0, len(order), 16):
            ids = order[start : start + 16]
            opt.zero_grad(set_to_none=True)
            for group, rate in zip(opt.param_groups, rates):
                group["lr"] = rate * t.lr_factor(step, total, 0.1)
            for index in ids:
                loss = weighted_loss(
                    model(values["train"][index : index + 1]),
                    labels[index : index + 1],
                    weights,
                    len(ids),
                )
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite loss")
                loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            step += 1
        ck = {
            "trainables": t.trainable_state(model),
            "identity": identity,
            "epoch": epoch + 1,
            "step": step,
        }
        torch.save(ck, args.output / "last.pt")
        rec = {"epoch": epoch + 1, "updates": step}
        if args.selection == "validation-best":
            with torch.inference_mode():
                prob = model(values["validation"]).softmax(-1)
            score = metrics(va, prob)["macro_f1"]
            rec["validation_macro_f1"] = score
            if score > best:
                best = score
                torch.save(ck, args.output / "best.pt")
        history.append(rec)
        write_json(args.output / "history.json", history)
    chosen = args.output / ("last.pt" if args.selection == "fixed" else "best.pt")
    t.restore_trainables(
        model, torch.load(chosen, map_location="cpu", weights_only=True)["trainables"]
    )
    with torch.inference_mode():
        prob = model(values["validation"]).softmax(-1)
    output_predictions(args.output / "validation.jsonl", va, prob)
    write_json(args.output / "metrics.json", metrics(va, prob))


def metrics(rows, prob):
    return t.classification_metrics(
        [
            {"label": r["label"], "prediction": int(p.argmax())}
            for r, p in zip(rows, prob)
        ]
    )


def output_predictions(path, rows, prob):
    write_jsonl(
        path,
        [
            {
                "sample_id": r["sample_id"],
                "video_id": r["video_id"],
                "probabilities": p.tolist(),
                "prediction": int(p.argmax()),
            }
            for r, p in zip(rows, prob)
        ],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["extract", "train-head", "train", "predict"])
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--media-root", type=Path, default=ROOT / "data/media")
    p.add_argument("--config", type=Path, default=ROOT / "configs/qwen.json")
    p.add_argument("--weights", type=Path, default=ROOT / "models/qwen3_vl_4b")
    p.add_argument(
        "--variant", choices=["Q-Frozen", "Q-Lang", "Q-LangVision"], default="Q-Frozen"
    )
    p.add_argument("--arm", choices=["Joint", "Text"], default="Joint")
    p.add_argument("--seed", type=int, default=20261140)
    p.add_argument("--selection", choices=["fixed", "validation-best"], default="fixed")
    p.add_argument("--cache", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "validation", "test"],
        default=["train", "validation"],
    )
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-seconds", type=float, default=7 * 24 * 3600)
    a = p.parse_args()
    global \
        load_processor, \
        prepare, \
        collate, \
        Classifier, \
        load_base, \
        class_weights, \
        weighted_loss, \
        optimizer, \
        t
    from .input import load_processor, prepare, collate
    from .model import Classifier, load_base, class_weights, weighted_loss, optimizer
    from . import training as t

    splits, _ = load_dataset(a.data)
    cfg = read_json(a.config)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if a.command == "train-head":
        if a.cache is None:
            p.error("train-head needs --cache")
        train_head(a, splits, cfg)
    elif a.command == "extract":
        extract(a, splits, cfg)
    elif a.command == "train":
        if a.device != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Online LoRA reproduction requires CUDA")
        if a.arm != "Joint":
            raise ValueError("Online adaptation uses joint native video and rule input")
        from .online import StopBoundary, run

        a.output.mkdir(parents=True, exist_ok=a.resume)
        a.recipe = "R1"
        inputs = Inputs(
            a.weights, a.media_root, cfg, a.output / "input_identities.json"
        )
        monitor = t.CardMonitor(a.output / "gpu_samples.jsonl")
        stop = StopBoundary(time.time() + a.max_seconds)
        stop.install()
        try:
            result = run(
                a,
                ROOT,
                a.output,
                cfg,
                splits["train"],
                splits["validation"],
                inputs,
                monitor,
                {
                    "data_sha256": file_hash(a.data / "manifest.json"),
                    "sources": {
                        f.name: file_hash(f) for f in Path(__file__).parent.glob("*.py")
                    },
                },
                stop,
            )
            write_json(a.output / "report.json", result)
        finally:
            monitor.close()
            stop.close()
    else:
        if a.cache is None or a.checkpoint is None or len(a.splits) != 1:
            p.error("predict needs --cache, --checkpoint, and one --splits value")
        if a.output.exists():
            raise ValueError("Refusing to overwrite predictions")
        split = a.splits[0]
        values = cache(a, {split: splits[split]})
        head = CachedHead(a.seed)
        checkpoint = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        identity = checkpoint["identity"]
        representation = read_json(a.cache / "manifest.json")
        if "feature_identity" in identity:
            if identity["feature_identity"] != {
                k: v for k, v in representation.items() if k != "files"
            }:
                raise ValueError("Cached head and representation identities differ")
        else:
            if (
                representation["variant"] != identity["variant"]
                or representation["arm"] != "Joint"
                or representation["protocol"] != identity["protocol"]
                or representation["base_audit"] != identity["base_audit"]
                or representation["data_sha256"]
                != identity["provenance"]["data_sha256"]
            ):
                raise ValueError("Online head and representation identities differ")
            if identity["variant"] != "Q-Frozen" and representation[
                "checkpoint_sha256"
            ] != file_hash(a.checkpoint):
                raise ValueError(
                    "Adapted representation must come from this exact checkpoint"
                )
        saved = checkpoint["trainables"]
        t.restore_trainables(
            head, {k: v for k, v in saved.items() if k.startswith("head.")}
        )
        with torch.inference_mode():
            prob = head(values[split]).softmax(-1)
        output_predictions(a.output, splits[split], prob)
        write_json(a.output.with_suffix(".metrics.json"), metrics(splits[split], prob))


if __name__ == "__main__":
    main()
