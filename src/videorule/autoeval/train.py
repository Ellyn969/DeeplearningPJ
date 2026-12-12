"""Finite full-development trainer and full-epoch profiler using the same v2 path."""

import argparse, gc, json, math, random, time, traceback
from collections import OrderedDict
from pathlib import Path
import torch
from ..data import load_dataset, DEFAULT_DATA
import signal

STOP_REQUESTED = False


def request_stop(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


signal.signal(signal.SIGUSR1, request_stop)
signal.signal(signal.SIGTERM, request_stop)


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


class Media:
    def __init__(self, media_root, processor, max_items=16):
        self.root = media_root
        self.processor = processor
        self.cache = OrderedDict()
        self.max_items = max_items
        self.inputs = {}
        self.hits = 0
        self.misses = 0
        self.seconds = 0.0

    def get(self, row):
        t = time.perf_counter()
        key = row["video_sha256"]
        if key in self.cache:
            self.hits += 1
            px = self.cache.pop(key)
        else:
            self.misses += 1
            px, meta = decode_video(row, self.root, self.processor)
            if key in self.inputs:
                assert meta["pixel_sha256"] == self.inputs[key]["pixel_sha256"]
            self.inputs[key] = {
                "video_id": row["video_id"],
                "video_path": row["video_path"],
                **meta,
            }
        self.cache[key] = px
        if len(self.cache) > self.max_items:
            self.cache.popitem(last=False)
        self.seconds += time.perf_counter() - t
        return px


def evaluate(model, rows, media, tok, device, dtype, out, epoch):
    model.eval()
    pred = []
    start = time.perf_counter()
    data_start = media.seconds
    with torch.no_grad():
        for i, row in enumerate(rows):
            px = media.get(row)
            b, m = batch([row], [px], tok, device, dtype)
            loss, logits = forward_digits(model, b, m)
            cl = logits[0, class_ids(tok)]
            pred.append(
                {
                    "sample_id": row["sample_id"],
                    "video_id": row["video_id"],
                    "target": row["label"],
                    "digit_ce": float(loss[0]),
                    "class_conditional_probs_012": cl.softmax(-1).cpu().tolist(),
                    "class_vocab_mass": float(
                        logits[0].softmax(-1)[class_ids(tok)].sum()
                    ),
                    **infer(model, row, px, tok, device, dtype),
                }
            )
            if (i + 1) % 100 == 0:
                print(
                    json.dumps(
                        {"validation_epoch": epoch, "done": i + 1, "total": len(rows)}
                    ),
                    flush=True,
                )
    result = {
        "epoch": epoch,
        "metrics": metrics(pred),
        "mean_digit_ce": sum(x["digit_ce"] for x in pred) / len(pred),
        "seconds": time.perf_counter() - start,
        "input_seconds": media.seconds - data_start,
        "predictions_file": f"predictions_epoch{epoch}.json",
    }
    write_json(out / result["predictions_file"], pred)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--media-root", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--mode", choices=["profile", "formal"], default="formal")
    p.add_argument("--learning-rate", type=float, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--variant", choices=["R0", "R1", "R2"], required=True)
    p.add_argument("--rule-cache", required=True)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--resume")
    a = p.parse_args()
    from . import query as rq

    globals().update(
        {name: getattr(rq, name) for name in dir(rq) if not name.startswith("_")}
    )
    globals()["rq"] = rq
    rq.configure(a.variant, a.rule_cache, a.seed)
    cfg = json.loads(Path(a.config).read_text())
    assert (
        a.learning_rate in cfg["learning_rates"]
        and a.seed in cfg["seeds"]
        and 1 <= cfg["max_epochs"] <= 3
    )
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    mon = CardMonitor(a.device == "cuda")
    report = {
        "status": "running",
        "variant": a.variant,
        "cache_manifest_sha256": rq.CACHE.sha,
        "mode": a.mode,
        "tiny": a.tiny,
        "config": cfg,
        "learning_rate": a.learning_rate,
        "seed": a.seed,
        "test_used": False,
        "validation_used": not a.tiny,
        "fresh_base_not_small_fit_adapter": True,
        "epochs": [],
        "updates": 0,
        "best_epoch": None,
        "best_macro_f1": None,
    }
    try:
        torch.set_num_threads(4)
        torch.manual_seed(a.seed)
        random.seed(a.seed)
        dtype = torch.float32 if a.tiny else torch.bfloat16
        if a.device == "cuda":
            assert torch.cuda.is_available()
            torch.cuda.manual_seed_all(a.seed)
        splits, _ = load_dataset(a.data)
        train = splits["train"]
        val = splits["validation"]
        if a.tiny:
            raise ValueError(
                "Use unit tests for shape-only fixtures; public runs require pretrained weights"
            )
        tok, ip = processors(a.weights)
        media = Media(a.media_root, ip, cfg["decoded_video_lru_entries"])
        for r in train + val:
            tokens(tok, r["rule_text"], r["label"])
        counts = torch.bincount(torch.tensor([r["label"] for r in train]), minlength=3)
        weights = counts.float().rsqrt()
        weights = (weights / weights.mean()).clamp(max=cfg["class_weight_cap"])
        report.update(
            train_count=len(train),
            validation_count=len(val),
            train_class_counts=counts.tolist(),
            class_weights=weights.tolist(),
        )
        t = time.perf_counter()
        base, report["load_info"] = strict_base(a.weights, a.tiny)
        report["load_and_identity_seconds"] = time.perf_counter() - t
        if a.tiny:
            base.save_pretrained(out / "tiny_base")
        base.to(a.device, dtype=dtype)
        model = attach(base, a.tiny)
        trainable = [p for p in model.parameters() if p.requires_grad]
        assert all(p.dtype == torch.float32 for p in trainable)
        report["trainable_parameters"] = sum(p.numel() for p in trainable)
        report["initial_lora_sha256"] = lora_hash(model)
        opt = torch.optim.AdamW(
            trainable, lr=a.learning_rate, weight_decay=cfg["weight_decay"]
        )
        total_updates = math.ceil(len(train) / cfg["accumulation"]) * cfg["max_epochs"]
        warmup = max(1, math.ceil(total_updates * cfg["warmup_fraction"]))
        epochs = 1 if a.mode == "profile" or a.tiny else cfg["max_epochs"]
        best = -1.0
        stale = 0
        run_identity = {
            "variant": a.variant,
            "seed": a.seed,
            "learning_rate": a.learning_rate,
            "config_sha256": digest(a.config),
            "data_sha256": digest(a.data / "manifest.json"),
            "cache_manifest_sha256": rq.CACHE.sha,
            "mode": a.mode,
            "source_sha256": {
                p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))
            },
        }
        start_epoch = 1
        start_offset = 0
        partial_epoch = None
        if a.resume:
            ck = torch.load(a.resume, map_location="cpu", weights_only=False)
            assert ck["identity"] == run_identity
            owned = dict(model.named_parameters())
            assert set(ck["trainable"]) == {
                n for n, p in owned.items() if p.requires_grad
            }
            with torch.no_grad():
                for n, value in ck["trainable"].items():
                    owned[n].copy_(value.to(owned[n].device))
            opt.load_state_dict(ck["optimizer"])
            torch.set_rng_state(ck["torch_rng"])
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
            random.setstate(ck["python_rng"])
            report["updates"] = ck["updates"]
            report["epochs"] = ck["epochs"]
            report["best_epoch"] = ck["best_epoch"]
            report["best_macro_f1"] = ck["best_macro_f1"]
            best = ck["best_macro_f1"] if ck["best_macro_f1"] is not None else -1.0
            start_epoch = ck["next_epoch"]
            start_offset = ck["next_offset"]
            partial_epoch = ck.get("partial_epoch")
            report["resume_from"] = a.resume
            # Preserve earlier epoch predictions/adapters in the independent resumed directory.
            import shutil

            prior = Path(a.resume).parent
            for previous in report["epochs"]:
                shutil.copy2(
                    prior / previous["predictions_file"],
                    out / previous["predictions_file"],
                )
                shutil.copytree(
                    prior / previous["adapter_dir"], out / previous["adapter_dir"]
                )
            del owned, ck, value

        def checkpoint(next_epoch, next_offset):
            value = {
                "identity": run_identity,
                "trainable": {
                    n: p.detach().cpu()
                    for n, p in model.named_parameters()
                    if p.requires_grad
                },
                "optimizer": opt.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
                "python_rng": random.getstate(),
                "updates": report["updates"],
                "next_epoch": next_epoch,
                "next_offset": next_offset,
                "epochs": report["epochs"],
                "best_epoch": report["best_epoch"],
                "best_macro_f1": report["best_macro_f1"],
                "partial_epoch": {
                    "seen": seen,
                    "numerator": numerator,
                    "denominator": denominator,
                    "rawsum": rawsum,
                    "forward_s": forward_s,
                    "backward_s": backward_s,
                    "optimizer_s": optimizer_s,
                }
                if next_offset
                else None,
            }
            temp = out / "resume_state.pt.tmp"
            torch.save(value, temp)
            temp.replace(out / "resume_state.pt")

        log = (out / "updates.jsonl").open("w")
        report["updates_log"] = "updates.jsonl"
        for epoch in range(start_epoch, epochs + 1):
            epoch_start = time.perf_counter()
            input_start = media.seconds
            order = list(range(len(train)))
            random.Random(a.seed + epoch * 100003).shuffle(order)
            set_train(model, base)
            numerator = 0.0
            denominator = 0.0
            rawsum = 0.0
            forward_s = 0.0
            backward_s = 0.0
            optimizer_s = 0.0
            seen = []
            if epoch == start_epoch and start_offset:
                assert partial_epoch is not None
                seen = partial_epoch["seen"]
                numerator = partial_epoch["numerator"]
                denominator = partial_epoch["denominator"]
                rawsum = partial_epoch["rawsum"]
                forward_s = partial_epoch["forward_s"]
                backward_s = partial_epoch["backward_s"]
                optimizer_s = partial_epoch["optimizer_s"]
            for offset in range(
                start_offset if epoch == start_epoch else 0,
                len(order),
                cfg["accumulation"],
            ):
                group = order[offset : offset + cfg["accumulation"]]
                norm = sum(float(weights[train[i]["label"]]) for i in group)
                opt.zero_grad(set_to_none=True)
                update = report["updates"] + 1
                scale = (
                    min(1.0, update / warmup)
                    if update <= warmup
                    else cfg["lr_floor_fraction"]
                    + (1 - cfg["lr_floor_fraction"])
                    * (1 - (update - warmup) / max(1, total_updates - warmup))
                )
                for pg in opt.param_groups:
                    pg["lr"] = a.learning_rate * scale
                group_loss = 0.0
                for index in group:
                    row = train[index]
                    px = media.get(row)
                    b, m = batch([row], [px], tok, a.device, dtype)
                    if a.device == "cuda":
                        torch.cuda.synchronize()
                    t = time.perf_counter()
                    loss, train_logits = forward_digits(model, b, m)
                    if a.device == "cuda":
                        torch.cuda.synchronize()
                    forward_s += time.perf_counter() - t
                    t = time.perf_counter()
                    w = float(weights[row["label"]])
                    (loss.mean() * w / norm).backward()
                    if a.device == "cuda":
                        torch.cuda.synchronize()
                    backward_s += time.perf_counter() - t
                    value = float(loss.detach().mean())
                    numerator += value * w
                    denominator += w
                    rawsum += value
                    group_loss += value * w / norm
                    seen.append(row["sample_id"])
                    # A checkpointed logits grad_fn retains layer closures even after backward.
                    # Drop it now so independent reloading cannot keep a second 7B base alive.
                    del loss, train_logits
                t = time.perf_counter()
                grad = torch.nn.utils.clip_grad_norm_(trainable, cfg["clip_grad_norm"])
                assert torch.isfinite(grad) and grad > 0
                opt.step()
                if a.device == "cuda":
                    torch.cuda.synchronize()
                optimizer_s += time.perf_counter() - t
                report["updates"] = update
                if a.device == "cuda" and time.perf_counter() - mon.start > 30:
                    assert (
                        mon.samples
                        and time.perf_counter() - mon.start - mon.samples[-1]["seconds"]
                        <= 30
                    ), "Whole-card telemetry stale for over 30s"
                entry = {
                    "epoch": epoch,
                    "update": update,
                    "microbatches": len(group),
                    "weighted_digit_ce": group_loss,
                    "gradient_norm": float(grad),
                    "learning_rate": a.learning_rate * scale,
                    "elapsed": time.perf_counter() - start,
                }
                log.write(json.dumps(entry) + "\n")
                log.flush()
                if STOP_REQUESTED:
                    checkpoint(epoch, offset + len(group))
                    report["status"] = "paused_complete_checkpoint"
                    write_json(out / "progress.json", report)
                    log.close()
                    return
                if update % 25 == 0:
                    print(json.dumps(entry), flush=True)
                    write_json(out / "progress.json", report)
            assert len(seen) == len(train) and len(set(seen)) == len(train)
            train_seconds = time.perf_counter() - epoch_start
            data_seconds = media.seconds - input_start
            ev = evaluate(model, val, media, tok, a.device, dtype, out, epoch)
            t = time.perf_counter()
            path = out / f"adapter_epoch{epoch}"
            model.save_pretrained(path, safe_serialization=True)
            save_s = time.perf_counter() - t
            ev.update(
                train_seconds=train_seconds,
                train_input_seconds=data_seconds,
                forward_seconds=forward_s,
                backward_seconds=backward_s,
                optimizer_seconds=optimizer_s,
                train_mean_digit_ce=rawsum / len(seen),
                train_weighted_digit_ce=numerator / denominator,
                train_samples_once_sha256=hashlib.sha256(
                    "\n".join(seen).encode()
                ).hexdigest(),
                save_seconds=save_s,
                adapter_dir=path.name,
                adapter_sha256=digest(path / "adapter_model.safetensors"),
                total_epoch_seconds=time.perf_counter() - epoch_start,
            )
            report["epochs"].append(ev)
            score = ev["metrics"]["macro_f1"]
            if score > best:
                best = score
                report["best_epoch"] = epoch
                report["best_macro_f1"] = score
                stale = 0
            else:
                stale += 1
            write_json(out / "progress.json", report)
            print(
                json.dumps(
                    {
                        "epoch_complete": epoch,
                        "train_digit_ce": ev["train_mean_digit_ce"],
                        "validation_macro_f1": score,
                        "validation_accuracy": ev["metrics"]["accuracy"],
                        "epoch_seconds": ev["total_epoch_seconds"],
                    }
                ),
                flush=True,
            )
            checkpoint(epoch + 1, 0)
            # Fixed full three epochs; no outcome-dependent early stopping.
        log.close()
        best_path = out / f"adapter_epoch{report['best_epoch']}"
        reference = json.loads(
            (out / f"predictions_epoch{report['best_epoch']}.json").read_text()
        )
        # Independently rebuild the actual base and load the selected adapter; rerun ALL validation predictions.
        del opt, model, base, trainable, grad, b, pg
        gc.collect()
        if a.device == "cuda":
            torch.cuda.empty_cache()
        t = time.perf_counter()
        if a.tiny:
            base = v1.MplugOwlForConditionalGeneration.from_pretrained(
                out / "tiny_base", local_files_only=True
            )
        else:
            base, report["reload_info"] = v1.load_base(a.weights)
        base.to(a.device, dtype=dtype)
        base.language_model.config.use_cache = False
        model = reload_adapter(base, best_path)
        model.eval()
        check = evaluate(model, val, media, tok, a.device, dtype, out, "reload")
        restored = json.loads((out / "predictions_epochreload.json").read_text())
        assert [r["raw_token_ids"] for r in restored] == [
            r["raw_token_ids"] for r in reference
        ]
        assert check["metrics"]["macro_f1"] == best
        report.update(
            reload_all_raw_tokens_equal=True,
            reload_seconds=time.perf_counter() - t,
            reload_evaluation=check,
            selected_adapter=best_path.name,
            status="tiny_engineering_passed" if a.tiny else "passed",
        )
        report["input_pipeline"] = {
            "unique_videos": len(media.inputs),
            "cache_hits": media.hits,
            "cache_misses": media.misses,
            "input_seconds": media.seconds,
            "decoded_lru_entries": media.max_items,
        }
        write_json(out / "input_receipts.json", media.inputs)
    except BaseException as e:
        report.update(status="failed", error=repr(e), traceback=traceback.format_exc())
        raise
    finally:
        report["wall_seconds"] = time.perf_counter() - start
        report["card_monitor"] = mon.finish()
        if a.device == "cuda":
            report.update(
                gpu=torch.cuda.get_device_name(0),
                allocated_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                reserved_peak_mib=torch.cuda.max_memory_reserved() / 2**20,
            )
        write_json(out / "report.json", report)
    print("DEVELOPMENT_RUN_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
