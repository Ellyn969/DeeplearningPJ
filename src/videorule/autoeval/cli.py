"""Local AutoEval rule encoding, training, and fixed-adapter scoring."""

import argparse
import json
import sys
from pathlib import Path


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        from .train import main as train

        sys.argv = [sys.argv[0], *sys.argv[2:]]
        train()
        return
    import torch
    from ..common import ROOT, file_hash, read_json, write_json, write_jsonl
    from ..data import load_dataset, DEFAULT_DATA

    p = argparse.ArgumentParser(
        description=__doc__,
        epilog="For the training options: python -m videorule.autoeval.cli train --help",
    )
    p.add_argument("command", choices=["cache-rules", "train", "predict"])
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--media-root", type=Path, default=ROOT / "data/media")
    p.add_argument("--weights", type=Path, default=ROOT / "models/videocon_physics")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rule-cache", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--variant", choices=["R0", "R1", "R2"], default="R2")
    p.add_argument("--seed", type=int, default=20261130)
    p.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "validation", "test"],
        default=["train", "validation"],
    )
    a = p.parse_args()
    from . import query as c

    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("AutoEval reproduction requires CUDA")
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    splits, _ = load_dataset(a.data)
    rows = [r for s in a.splits for r in splits[s]]
    tok, ip = c.processors(a.weights)
    base, loading = c.strict_base(a.weights)
    base.requires_grad_(False)
    base.eval().to("cuda", dtype=torch.bfloat16)

    def encode(texts):
        vectors = {}
        with torch.inference_mode():
            for rule in sorted(set(texts)):
                ids = [tok.bos_token_id] + tok(rule, add_special_tokens=False)[
                    "input_ids"
                ]
                if not 1 < len(ids) <= 2048:
                    raise ValueError("Rule too long; no truncation")
                x = torch.tensor([ids], device="cuda")
                v = base.language_model.model(
                    input_ids=x,
                    attention_mask=torch.ones_like(x),
                    use_cache=False,
                    return_dict=True,
                ).last_hidden_state[0, -1]
                if v.shape != (4096,) or not torch.isfinite(v).all():
                    raise ValueError("Invalid rule vector")
                vectors[rule] = v.detach().cpu()
        return vectors

    if a.command == "cache-rules":
        a.output.mkdir(parents=True, exist_ok=False)
        vectors = encode(r["rule_text"] for r in rows)
        names = sorted(vectors)
        lookup = {t: i for i, t in enumerate(names)}
        torch.save(torch.stack([vectors[t] for t in names]), a.output / "vectors.pt")
        write_json(
            a.output / "manifest.json",
            {
                "status": "passed",
                "identity": {
                    "lora": False,
                    "base_sha256": file_hash(a.weights / "pytorch_model.bin"),
                },
                "vector_sha256": file_hash(a.output / "vectors.pt"),
                "entries": [{"rule_text": t, "index": lookup[t]} for t in names],
                "sample_to_index": {
                    r["sample_id"]: lookup[r["rule_text"]] for r in rows
                },
                "data_sha256": file_hash(a.data / "manifest.json"),
            },
        )
    else:
        if a.adapter is None or a.rule_cache is None or len(a.splits) != 1:
            p.error("predict needs --adapter, --rule-cache, and one --splits value")
        if a.output.exists():
            raise ValueError("Refusing to overwrite predictions")
        if read_json(a.rule_cache / "manifest.json")["data_sha256"] != file_hash(
            a.data / "manifest.json"
        ):
            raise ValueError("Rule cache from another data release")
        # Test representations come from the frozen base before adapter attachment.
        vectors = encode(r["rule_text"] for r in rows) if a.variant == "R2" else {}
        c.configure(a.variant, a.rule_cache, a.seed)
        model = c.reload_adapter(base, a.adapter).eval().requires_grad_(False)
        pred = []
        with torch.inference_mode():
            for i, r in enumerate(rows):
                px, _ = c.decode_video(r, a.media_root, ip)
                vector = (
                    vectors[r["rule_text"]].unsqueeze(0).to("cuda") if vectors else None
                )
                value = c.infer(
                    model, r, px, tok, "cuda", torch.bfloat16, rule_vectors=vector
                )
                pred.append(
                    {
                        "sample_id": r["sample_id"],
                        "video_id": r["video_id"],
                        "target": r["label"],
                        **value,
                    }
                )
                if (i + 1) % 20 == 0:
                    print(i + 1, len(rows), flush=True)
        write_jsonl(a.output, pred)
        write_json(a.output.with_suffix(".metrics.json"), c.metrics(pred))


if __name__ == "__main__":
    main()
