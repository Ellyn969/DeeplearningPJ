"""Train one final joint-reader arm from a verified public development pack."""

import argparse, gc, hashlib, json, signal, time
from pathlib import Path
from importlib.metadata import version
import torch
from safetensors.torch import load_file, save_file
from .vm_joint import (
    PackedData,
    make_model,
    metrics,
    model_hash,
    optimizer_for,
    epoch_order,
    read,
    write,
    sha,
    save_model,
    seed_all,
)
from .common import ROOT

STOP = False


def stop(signum, frame):
    global STOP
    STOP = True


def evaluate(model, data, ids, batch):
    model.eval()
    allp = []
    with torch.no_grad():
        for start in range(0, len(ids), batch):
            p = model(*data.batch(ids[start : start + batch])).exp().cpu()
            if not torch.isfinite(p).all() or not torch.allclose(
                p.sum(-1), torch.ones(len(p)), atol=1e-6
            ):
                raise ValueError("Invalid probabilities")
            allp.append(p)
    p = torch.cat(allp)
    return metrics(data.labels[ids], p), p


def write_predictions(path, data, ids, probabilities):
    rows = [
        {**data.rows[i], "probabilities": p.tolist(), "prediction": int(p.argmax())}
        for i, p in zip(ids, probabilities)
    ]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def weights(data):
    w = (
        torch.bincount(data.labels[data.partitions["train"]], minlength=3)
        .float()
        .reciprocal()
    )
    return (w / w.mean()).cuda()


def train_one(data, cfg, out, variant, seed, profile=False, deadline=None):
    out.mkdir(parents=True, exist_ok=False)
    model = make_model(data, variant, seed, "cuda")
    initial = model_hash(model)
    frozen = model_hash(model, True)
    opt = optimizer_for(model, cfg)
    w = weights(data)
    write(
        out / "identity.json",
        {
            "variant": variant,
            "seed": seed,
            "initial_state_sha256": initial,
            "pack_manifest_sha256": sha(data.root / "manifest.json"),
            "config": cfg,
            "source_hashes": {
                p.name: sha(p)
                for p in [Path(__file__), Path(__file__).with_name("vm_joint.py")]
            },
            "device": torch.cuda.get_device_name(0),
            "packages": {
                p: version(p) for p in ("torch", "transformers", "safetensors", "numpy")
            },
            "trainable_parameters": sum(
                p.numel() for p in model.parameters() if p.requires_grad
            ),
            "profile_discard": profile,
            "test_used": False,
        },
    )
    history = []
    best = -1.0
    best_epoch = 0
    stale = 0
    steps = 0
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, (1 if profile else cfg["max_epochs"]) + 1):
        begin = time.perf_counter()
        model.train()
        order = epoch_order(data.partitions["train"], seed, epoch)
        num = den = 0.0
        for start in range(0, len(order), cfg["batch_size"]):
            if STOP or (deadline is not None and time.time() > deadline):
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "epoch": epoch,
                        "next_offset": start,
                        "seed": seed,
                        "variant": variant,
                        "cpu_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(),
                        "steps": steps,
                    },
                    out / "paused.pt",
                )
                write(
                    out / "status.json",
                    {
                        "status": "incomplete_budget_or_signal",
                        "epoch": epoch,
                        "next_offset": start,
                    },
                )
                raise RuntimeError("Stopped without shortening the declared budget")
            take = order[start : start + cfg["batch_size"]]
            y = data.labels[take].cuda()
            opt.zero_grad(set_to_none=True)
            logp = model(*data.batch(take))
            loss = torch.nn.functional.nll_loss(logp, y, weight=w)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite train loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["gradient_clip"], error_if_nonfinite=True
            )
            opt.step()
            steps += 1
            mass = float(w[y].sum())
            num += float(loss.detach()) * mass
            den += mass
        metric, _ = evaluate(
            model, data, data.partitions["validation"], cfg["batch_size"]
        )
        if metric["macro_f1"] > best:
            best = metric["macro_f1"]
            best_epoch = epoch
            stale = 0
            save_model(model, out / "best.safetensors")
        else:
            stale += 1
        torch.cuda.synchronize()
        record = {
            "epoch": epoch,
            "train_loss": num / den,
            "validation": metric,
            "optimizer_steps": steps,
            "seconds": time.perf_counter() - begin,
            "order_sha256": hashlib.sha256(
                json.dumps([data.rows[i]["sample_id"] for i in order]).encode()
            ).hexdigest(),
        }
        history.append(record)
        write(out / "history.json", history)
        write(
            out / "status.json",
            {"status": "running", "epoch": epoch, "best_macro_f1": best},
        )
        print(json.dumps({"variant": variant, "seed": seed, **record}), flush=True)
        if stale >= cfg["patience"]:
            break
    assert model_hash(model, True) == frozen, "Frozen parameters changed"
    model.load_state_dict(load_file(str(out / "best.safetensors")))
    metric, pred = evaluate(
        model, data, data.partitions["validation"], cfg["batch_size"]
    )
    assert metric["macro_f1"] == best
    write_predictions(
        out / "validation_predictions.jsonl", data, data.partitions["validation"], pred
    )
    train_metric, train_pred = evaluate(
        model, data, data.partitions["train"], cfg["batch_size"]
    )
    write_predictions(
        out / "train_predictions.jsonl", data, data.partitions["train"], train_pred
    )
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    replay = make_model(data, variant, seed, "cuda")
    replay.load_state_dict(load_file(str(out / "best.safetensors")))
    _, p2 = evaluate(replay, data, data.partitions["validation"], cfg["batch_size"])
    assert torch.equal(pred, p2), "Independent-object reload mismatch"
    result = {
        "status": "complete",
        "variant": variant,
        "seed": seed,
        "profile_discard": profile,
        "best_epoch": best_epoch,
        "epochs": len(history),
        "optimizer_steps": steps,
        "validation": metric,
        "train": train_metric,
        "seconds": time.perf_counter() - started,
        "epoch_seconds": [x["seconds"] for x in history],
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "frozen_unchanged": True,
        "checkpoint_sha256": sha(out / "best.safetensors"),
        "reload_max_difference": 0,
        "test_used": False,
    }
    write(out / "report.json", result)
    write(out / "status.json", {"status": "complete"})
    del replay
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--variant", choices=["full", "null", "queryoff"], required=True)
    p.add_argument("--seed", type=int, choices=[20261130, 20261131], required=True)
    p.add_argument("--config", type=Path, default=ROOT / "configs/vm_joint.json")
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Joint-reader reproduction requires CUDA")
    torch.set_num_threads(4)
    seed_all(a.seed)
    data = PackedData(a.pack)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    train_one(data, read(a.config), a.output, a.variant, a.seed)


if __name__ == "__main__":
    main()
