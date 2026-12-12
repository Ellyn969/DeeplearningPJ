"""Final online Qwen updates with portable identity-bound checkpoint resume."""

import json
import math
import signal
import time
from pathlib import Path

import torch

from . import training as old


class StopBoundary:
    def __init__(self, stop_at, clock=time.time):
        self.stop_at, self.clock, self.signal = stop_at, clock, None

    def requested(self):
        return self.signal is not None or self.clock() >= self.stop_at

    def install(self):
        self.previous = {}
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
            self.previous[sig] = signal.getsignal(sig)
            signal.signal(sig, self.receive)

    def receive(self, number, frame):
        self.signal = number

    def close(self):
        for sig, handler in getattr(self, "previous", {}).items():
            signal.signal(sig, handler)


class ValidationInterrupted(Exception):
    pass


class BoundaryInputs:
    def __init__(self, inputs, stop):
        self.inputs, self.stop = inputs, stop
        self.expected = inputs.expected

    def batch(self, rows):
        if self.stop.requested():
            raise ValidationInterrupted()
        return self.inputs.batch(rows)


def reconcile_steps(output, checkpoint, count):
    """Checkpoint is authoritative; preserve an interrupted uncommitted log tail."""
    updates = math.ceil(count / 16)
    step, epoch, cursor = (checkpoint[k] for k in ("step", "epoch", "cursor"))
    assert 0 <= cursor <= count and (cursor % 16 == 0 or cursor == count)
    assert step == epoch * updates + math.ceil(cursor / 16)
    path = output / "steps.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    assert len(lines) >= step
    for i, line in enumerate(lines[:step]):
        row = json.loads(line)
        offset = i % updates * 16
        assert (row["step"], row["epoch"], row["offset"], row["logical_size"]) == (
            i + 1,
            i // updates + 1,
            offset,
            min(16, count - offset),
        )
    if len(lines) > step:
        (output / f"uncommitted_steps_{time.time_ns()}.jsonl").write_bytes(
            b"".join(lines[step:])
        )
        tmp = path.with_suffix(".reconcile_tmp")
        tmp.write_bytes(b"".join(lines[:step]))
        tmp.replace(path)


def run(
    args,
    root,
    output,
    protocol,
    rows,
    validation,
    inputs,
    monitor,
    provenance,
    stop,
    base_factory=None,
):
    old.seed_all(args.seed)
    started = time.monotonic()
    base = (base_factory or old.load_base)(args.weights)
    audit = getattr(base, "_pretrained_load_audit", {"tiny_engineering_only": True})
    model = old.Classifier(base, args.variant, seed=args.seed, checkpointing=True)
    recipe = protocol["training"]["recipes"][args.recipe]
    opt = old.optimizer(model, recipe)
    initial_lrs = [g["lr"] for g in opt.param_groups]
    weights = old.class_weights().cuda()
    identity = {
        "role": "train",
        "variant": args.variant,
        "recipe": args.recipe,
        "seed": args.seed,
        "microbatch": 1,
        "effective_batch": 16,
        "planned_epochs": 10,
        "provenance": provenance,
        "base_audit": audit,
        "protocol": protocol,
        "runner": "public_online_v1",
        "classes": ["violated", "followed", "cannot_be_determined"],
    }
    if args.resume:
        assert json.loads((output / "identity.json").read_text()) == identity
    else:
        old.write_json(output / "identity.json", identity)
        old.write_json(output / "parameters.json", model.parameter_report())
    start_epoch = cursor = step = 0
    best = {"macro_f1": -1.0, "epoch": None}
    if args.resume:
        ck = old.load_checkpoint(output / "latest.pt", model, opt, identity)
        start_epoch, cursor, step, best = (
            ck[k] for k in ("epoch", "cursor", "step", "best")
        )
        reconcile_steps(output, ck, len(rows))
    total_steps = math.ceil(len(rows) / 16) * 10
    load_seconds = time.monotonic() - started

    def pause(epoch, cursor):
        old.save_checkpoint(
            output / "latest.pt", model, opt, identity, epoch, cursor, step, best
        )
        saved = torch.load(output / "latest.pt", map_location="cpu", weights_only=False)
        assert (
            saved["identity"] == identity
            and saved["step"] == step
            and saved["cursor"] == cursor
        )
        assert saved["scheduler"]["next_step"] == step
        assert set(saved["rng"]) == {"python", "numpy", "torch", "cuda"}
        for name, value in old.trainable_state(model).items():
            assert torch.equal(saved["trainables"][name], value)
        result = {
            "status": "paused",
            "mode": "train",
            "completed_epochs": epoch,
            "cursor": cursor,
            "step": step,
            "best": best,
            "load_seconds": load_seconds,
            "checkpoint_sha256": old.sha256(output / "latest.pt"),
            "checkpoint_verified_after_save": True,
            "pause_reason": "signal" if stop.signal else "session_deadline",
            "signal": stop.signal,
            "planned_epochs": 10,
            "resume_requires_same_identity": True,
            "session_stop_at": stop.stop_at,
            "full_training_started": step > 0,
        }
        old.write_json(output / "pause.json", result)
        return result

    with (output / "steps.jsonl").open("a", buffering=1) as log:
        for epoch in range(start_epoch, 10):
            order = old.order_for_epoch(len(rows), args.seed, epoch)
            order_ids = [rows[i]["sample_id"] for i in order]
            order_path = output / f"order_epoch_{epoch + 1}.json"
            if order_path.exists():
                assert json.loads(order_path.read_text()) == order_ids
            else:
                old.write_json(order_path, order_ids)
            model.train()
            torch.cuda.reset_peak_memory_stats()
            for offset in range(cursor, len(rows), 16):
                if stop.requested():
                    return pause(epoch, offset)
                chunk = [rows[i] for i in order[offset : offset + 16]]
                factor = old.lr_factor(step, total_steps, 0.1)
                for group, lr in zip(opt.param_groups, initial_lrs):
                    group["lr"] = lr * factor
                stats = old.logical_update(model, opt, chunk, 1, inputs, weights)
                step += 1
                stats.update(
                    epoch=epoch + 1,
                    step=step,
                    offset=offset,
                    lr_factor=factor,
                    wall_time=time.time(),
                )
                log.write(json.dumps(stats, allow_nan=False) + "\n")
                print(
                    json.dumps(
                        {
                            "epoch": epoch + 1,
                            "step": step,
                            "pairs": offset + len(chunk),
                            "loss": stats["loss"],
                        }
                    ),
                    flush=True,
                )
                monitor.check()
                # Every committed update has its own atomic recovery point.
                old.save_checkpoint(
                    output / "latest.pt",
                    model,
                    opt,
                    identity,
                    epoch,
                    offset + len(chunk),
                    step,
                    best,
                )
                if stop.requested():
                    return pause(epoch, offset + len(chunk))
            if stop.requested():
                return pause(epoch, len(rows))
            try:
                preds, metrics = old.validate(
                    model,
                    validation,
                    1,
                    BoundaryInputs(inputs, stop),
                    weights,
                    monitor,
                    epoch + 1,
                )
            except ValidationInterrupted:
                # No validation updates parameters; resume restarts this full validation.
                return pause(epoch, len(rows))
            pred_path = output / f"validation_epoch_{epoch + 1}.jsonl"
            pred_path.write_text("".join(json.dumps(p) + "\n" for p in preds))
            if metrics["macro_f1"] > best["macro_f1"]:
                best = {
                    "macro_f1": metrics["macro_f1"],
                    "epoch": epoch + 1,
                    "predictions_file": pred_path.name,
                    "selection": "strict improvement; exact ties keep earliest",
                }
                old.save_checkpoint(
                    output / "best.pt", model, opt, identity, epoch + 1, 0, step, best
                )
            all_steps = [
                json.loads(s) for s in (output / "steps.jsonl").read_text().splitlines()
            ]
            epoch_steps = [s for s in all_steps if s["epoch"] == epoch + 1]
            assert sum(s["logical_size"] for s in epoch_steps) == len(rows)
            old.write_json(
                output / f"epoch_{epoch + 1}.json",
                {
                    "epoch": epoch + 1,
                    "training_pairs_total": len(rows),
                    "updates": len(epoch_steps),
                    "validation": metrics,
                    "best": best,
                    "peak_allocated_mib_this_session": torch.cuda.max_memory_allocated()
                    / 2**20,
                },
            )
            cursor = 0
            old.save_checkpoint(
                output / "latest.pt", model, opt, identity, epoch + 1, 0, step, best
            )
        return {
            "status": "passed",
            "mode": "train",
            "completed_epochs": 10,
            "step": step,
            "best": best,
            "load_seconds": load_seconds,
            "full_training_started": True,
        }
