"""Portable final VideoMAE extraction, N3 training, and fixed-checkpoint scoring."""

import argparse
import json
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
from .common import ROOT, file_hash, read_json, write_json, write_jsonl
from .data import DEFAULT_DATA, load_dataset, media_path
from .metrics import classification_metrics, epoch_indices, set_reproducible, state_hash
from .preprocess import prepare_video, pool_spatial_tokens, spatial_coverage
from .videomae_model import make_reader


def extract(args, splits):
    from transformers import (
        VideoMAEForVideoClassification,
        VideoMAEImageProcessor,
        AutoTokenizer,
        AutoModel,
    )

    cfg = read_json(args.config)
    out = args.cache
    out.mkdir(parents=True, exist_ok=True)
    vision = args.models / Path(cfg["vision_model"]["local_dir"]).name
    textdir = args.models / Path(cfg["text_model"]["local_dir"]).name
    selected = {s: splits[s] for s in args.splits}
    signature = {
        "config_sha256": file_hash(args.config),
        "models": {
            str(p.relative_to(args.models)): file_hash(p)
            for directory in (vision, textdir)
            for p in directory.iterdir()
            if p.suffix in (".json", ".safetensors")
        },
        "source_files": {
            p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")
        },
    }
    if (out / "manifest.json").exists():
        manifest = read_json(out / "manifest.json")
        if manifest["identity"] != signature:
            raise ValueError("Cache identity changed; use a new cache directory")
    else:
        manifest = {"identity": signature, "videos": {}, "text": {}}
    proc = VideoMAEImageProcessor.from_pretrained(vision, local_files_only=True)
    model = (
        VideoMAEForVideoClassification.from_pretrained(
            vision, local_files_only=True, use_safetensors=True
        )
        .to(args.device)
        .eval()
        .requires_grad_(False)
    )
    videos = {r["video_id"]: r for rows in selected.values() for r in rows}
    for n, (vid, row) in enumerate(videos.items(), 1):
        path = out / (vid + ".safetensors")
        if vid in manifest["videos"]:
            if file_hash(path) != manifest["videos"][vid]["sha256"]:
                raise ValueError("Changed cached video: " + vid)
            continue
        pixels, meta = prepare_video(media_path(row, args.media_root), cfg, proc)
        with torch.inference_mode():
            result = model(
                pixel_values=pixels.to(args.device), output_hidden_states=True
            )
        values = {
            f"layer_{k}": pool_spatial_tokens(result.hidden_states[k])
            .half()
            .cpu()
            .contiguous()
            for k in (8, 12)
        }
        values.update(
            coverage=spatial_coverage(meta),
            times=torch.tensor(
                [sum(s) / 2 for w in meta["windows"] for s in w["tubelet_spans_s"]]
            ),
            valid=torch.tensor(
                [x for w in meta["windows"] for x in w["tubelet_valid_mask"]],
                dtype=torch.bool,
            ),
            duration=torch.tensor(meta["timeline"]["duration_s"]),
        )
        save_file(values, str(path))
        write_json(out / (vid + ".json"), meta)
        manifest["videos"][vid] = {
            "sha256": file_hash(path),
            "media_sha256": row["video_sha256"],
            "metadata_sha256": file_hash(out / (vid + ".json")),
        }
        write_json(out / "manifest.json", manifest)
        print("video", n, len(videos), flush=True)
    del model
    if args.device == "cuda":
        torch.cuda.empty_cache()
    tok = AutoTokenizer.from_pretrained(textdir, local_files_only=True)
    model = (
        AutoModel.from_pretrained(textdir, local_files_only=True, use_safetensors=True)
        .to(args.device)
        .eval()
        .requires_grad_(False)
    )
    for split, rows in selected.items():
        values = []
        if (
            max(
                map(
                    len,
                    tok([r["rule_text"] for r in rows], truncation=False)["input_ids"],
                )
            )
            > 256
        ):
            raise ValueError("Text too long; no silent truncation")
        with torch.inference_mode():
            for i in range(0, len(rows), 64):
                inp = tok(
                    [r["rule_text"] for r in rows[i : i + 64]],
                    return_tensors="pt",
                    padding=True,
                    truncation=False,
                ).to(args.device)
                h = model(**inp).last_hidden_state
                m = inp["attention_mask"].unsqueeze(-1)
                values.append(
                    torch.nn.functional.normalize(
                        (h * m).sum(1) / m.sum(1).clamp_min(1), dim=-1
                    ).cpu()
                )
        path = out / (split + "_text.safetensors")
        save_file({"embeddings": torch.cat(values)}, str(path))
        manifest["text"][split] = {
            "sha256": file_hash(path),
            "sample_ids": [r["sample_id"] for r in rows],
            "rows_sha256": file_hash(args.data / (split + ".jsonl")),
        }
        write_json(out / "manifest.json", manifest)


class Cache:
    def __init__(self, path, splits, data_root=DEFAULT_DATA, include_visual=True):
        self.path = Path(path)
        self.manifest = read_json(self.path / "manifest.json")
        if self.manifest["identity"]["source_files"] != {
            p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")
        }:
            raise ValueError("VideoMAE implementation changed after feature extraction")
        self.rows = []
        self.text = []
        self.partitions = {}
        self.visual = {}
        for split, rows in splits.items():
            entry = self.manifest["text"][split]
            textpath = self.path / (split + "_text.safetensors")
            if (
                entry["sample_ids"] != [r["sample_id"] for r in rows]
                or file_hash(textpath) != entry["sha256"]
                or entry["rows_sha256"]
                != file_hash(Path(data_root) / (split + ".jsonl"))
            ):
                raise ValueError("Text cache/sample identity mismatch")
            values = load_file(str(textpath))["embeddings"]
            if values.shape != (len(rows), 384) or not torch.isfinite(values).all():
                raise ValueError("Invalid text cache")
            self.partitions[split] = list(
                range(len(self.rows), len(self.rows) + len(rows))
            )
            self.rows.extend(rows)
            self.text.append(values)
        self.text = torch.cat(self.text)
        self.labels = torch.tensor([r["label"] for r in self.rows])
        if not include_visual:
            return
        for row in self.rows:
            vid = row["video_id"]
            if vid in self.visual:
                continue
            entry = self.manifest["videos"][vid]
            p = self.path / (vid + ".safetensors")
            if (
                row["video_sha256"] != entry["media_sha256"]
                or file_hash(p) != entry["sha256"]
            ):
                raise ValueError("Visual cache identity mismatch")
            v = load_file(str(p))
            if any(v[f"layer_{k}"].shape != (32, 49, 768) for k in (8, 12)) or not all(
                torch.isfinite(x).all() for x in v.values()
            ):
                raise ValueError("Invalid visual cache")
            self.visual[vid] = v

    def batch(self, ids, device, arm):
        rule = self.text[ids].to(device)
        if arm in ("null", "p1w"):
            return None, rule, None, None, None, None
        v = [self.visual[self.rows[i]["video_id"]] for i in ids]
        return (
            torch.stack([torch.stack([x["layer_8"], x["layer_12"]]) for x in v]).to(
                device
            ),
            rule,
            torch.stack([x["times"] for x in v]).to(device),
            torch.stack([x["duration"] for x in v]).to(device),
            torch.stack([x["valid"] for x in v]).to(device),
            torch.stack([x["coverage"] for x in v]).to(device),
        )


def predict(model, data, ids, device, arm):
    model.eval()
    values = []
    with torch.inference_mode():
        for i in range(0, len(ids), 64):
            values.append(
                model(*data.batch(ids[i : i + 64], device, arm)).softmax(-1).cpu()
            )
    return torch.cat(values)


def train(args, splits):
    if args.arm == "p1w" and args.selection != "validation-best":
        raise ValueError("The final P1-W reference uses validation-best selection")
    data = Cache(
        args.cache,
        {s: splits[s] for s in ("train", "validation")},
        args.data,
        include_visual=args.arm != "p1w",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    set_reproducible(args.seed, args.device)
    model = make_reader(args.arm).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    tr, va = data.partitions["train"], data.partitions["validation"]
    counts = torch.bincount(data.labels[tr], minlength=3)
    if (counts == 0).any():
        raise ValueError("Training requires all three classes")
    weights = counts.float().reciprocal()
    weights = (weights / weights.mean()).to(args.device)
    identity = {
        "arm": args.arm,
        "seed": args.seed,
        "selection": args.selection,
        "epochs": 30,
        "learning_rate": 0.001,
        "class_weights": weights.tolist(),
        "initial_state": state_hash(model),
        "data_sha256": file_hash(args.data / "manifest.json"),
        "cache_sha256": file_hash(args.cache / "manifest.json"),
        "extractor_identity": data.manifest["identity"],
    }
    write_json(args.output / "identity.json", identity)
    best = -1.0
    stale = 0
    history = []
    for epoch in range(1, 31):
        model.train()
        order = epoch_indices(tr, args.seed, epoch)
        for i in range(0, len(order), 64):
            ids = order[i : i + 64]
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(
                model(*data.batch(ids, args.device, args.arm)),
                data.labels[ids].to(args.device),
                weight=weights,
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5.0, error_if_nonfinite=True
            )
            opt.step()
        ck = {"model": model.state_dict(), "identity": identity, "epoch": epoch}
        torch.save(ck, args.output / "last.pt")
        record = {"epoch": epoch, "loss_last_batch": float(loss)}
        if args.selection == "validation-best":
            p = predict(model, data, va, args.device, args.arm)
            score = classification_metrics(data.labels[va], p)["macro_f1"]
            record["validation_macro_f1"] = score
            if score > best:
                best = score
                stale = 0
                torch.save(ck, args.output / "best.pt")
            else:
                stale += 1
        history.append(record)
        write_json(args.output / "history.json", history)
        print(record, flush=True)
        if args.selection == "validation-best" and stale >= 5:
            break
    chosen = args.output / (
        "best.pt" if args.selection == "validation-best" else "last.pt"
    )
    model.load_state_dict(
        torch.load(chosen, map_location=args.device, weights_only=True)["model"]
    )
    p = predict(model, data, va, args.device, args.arm)
    write_json(args.output / "metrics.json", classification_metrics(data.labels[va], p))
    export_predictions(args.output / "validation.jsonl", data, va, p)


def export_predictions(path, data, ids, probs):
    write_jsonl(
        path,
        [
            {
                "sample_id": data.rows[i]["sample_id"],
                "video_id": data.rows[i]["video_id"],
                "probabilities": p.tolist(),
                "prediction": int(p.argmax()),
            }
            for i, p in zip(ids, probs)
        ],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["extract", "train", "predict"])
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--media-root", type=Path, default=ROOT / "data/media")
    p.add_argument("--models", type=Path, default=ROOT / "models")
    p.add_argument("--config", type=Path, default=ROOT / "configs/videomae.json")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "validation", "test"],
        default=["train", "validation"],
    )
    p.add_argument(
        "--arm", choices=["full", "queryoff", "mean", "null", "p1w"], default="full"
    )
    p.add_argument("--seed", type=int, default=20261230)
    p.add_argument("--selection", choices=["fixed", "validation-best"], default="fixed")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    torch.set_num_threads(4)
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; choose --device cpu explicitly")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    splits, _ = load_dataset(a.data)
    if a.command == "extract":
        extract(a, splits)
    elif a.command == "train":
        if a.output is None:
            p.error("--output required")
        train(a, splits)
    else:
        if a.checkpoint is None or a.output is None or len(a.splits) != 1:
            p.error(
                "predict needs --checkpoint, --output, and exactly one --splits value"
            )
        if a.output.exists():
            raise ValueError("Refusing to overwrite predictions")
        ck = torch.load(a.checkpoint, map_location=a.device, weights_only=True)
        data = Cache(
            a.cache,
            {s: splits[s] for s in a.splits},
            a.data,
            include_visual=ck["identity"]["arm"] != "p1w",
        )
        if (
            ck["identity"]["data_sha256"] != file_hash(a.data / "manifest.json")
            or ck["identity"]["extractor_identity"] != data.manifest["identity"]
        ):
            raise ValueError("Checkpoint data or feature definition differs")
        arm = ck["identity"]["arm"]
        model = make_reader(arm).to(a.device)
        model.load_state_dict(ck["model"], strict=True)
        ids = list(range(len(data.rows)))
        probs = predict(model, data, ids, a.device, arm)
        export_predictions(a.output, data, ids, probs)
        write_json(
            a.output.with_suffix(".metrics.json"),
            classification_metrics(data.labels, probs),
        )


if __name__ == "__main__":
    main()
