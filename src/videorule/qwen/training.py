"""Original final Qwen optimizer, loss, validation, and checkpoint kernels."""

import gc, hashlib, json, math, random, subprocess, threading, time
from pathlib import Path
import numpy as np
import torch
from .input import collate, load_processor, prepare, sha256
from .model import Classifier, class_weights, load_base, optimizer, weighted_loss


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def order_for_epoch(count, seed, epoch):
    return torch.randperm(
        count, generator=torch.Generator().manual_seed(seed + epoch)
    ).tolist()


def lr_factor(step, total, warmup_fraction):
    """step is the zero-based update about to execute; final update reaches zero."""
    warmup = max(1, math.ceil(total * warmup_fraction))
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step + 1 - warmup) / (total - warmup)))


def trainable_state(model):
    return {
        n: p.detach().cpu().clone()
        for n, p in model.named_parameters()
        if p.requires_grad
    }


def trained_state_digest(model):
    h = hashlib.sha256()
    for name, value in trainable_state(model).items():
        h.update(name.encode())
        h.update(value.contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def restore_trainables(model, state):
    current = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if current.keys() != state.keys():
        raise ValueError("Checkpoint trainable names differ")
    with torch.no_grad():
        for name, p in current.items():
            if p.shape != state[name].shape:
                raise ValueError("Checkpoint tensor shape differs: " + name)
            p.copy_(state[name])


def save_checkpoint(path, model, opt, identity, epoch, cursor, step, best):
    value = dict(
        identity=identity,
        trainables=trainable_state(model),
        optimizer=opt.state_dict(),
        epoch=epoch,
        cursor=cursor,
        step=step,
        best=best,
        scheduler={"type": "closed_form_warmup_cosine", "next_step": step},
        rng={
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all(),
        },
    )
    tmp = Path(str(path) + ".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def load_checkpoint(path, model, opt, identity):
    # Only locally produced, explicitly requested run checkpoints are accepted.
    value = torch.load(path, map_location="cpu", weights_only=False)
    if value["identity"] != identity:
        raise ValueError("Resume identity mismatch (including profile/formal role)")
    if value["scheduler"]["next_step"] != value["step"]:
        raise ValueError("Scheduler cursor mismatch")
    restore_trainables(model, value["trainables"])
    opt.load_state_dict(value["optimizer"])
    r = value["rng"]
    random.setstate(r["python"])
    np.random.set_state(r["numpy"])
    torch.set_rng_state(r["torch"])
    torch.cuda.set_rng_state_all(r["cuda"])
    return value


class CardMonitor:
    def __init__(self, output):
        self.output = Path(output)
        self.stop = threading.Event()
        self.records = []
        self.started = time.time()
        self.uuid = str(torch.cuda.get_device_properties(0).uuid)
        if not self.uuid.startswith("GPU-"):
            self.uuid = "GPU-" + self.uuid
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        for _ in range(120):
            if any("memory_mib" in x for x in self.records):
                return
            time.sleep(0.1)
        raise RuntimeError("No allocated-card telemetry at startup")

    def _run(self):
        with self.output.open("a", buffering=1) as f:
            while not self.stop.is_set():
                try:
                    raw = subprocess.check_output(
                        [
                            "nvidia-smi",
                            "-i",
                            self.uuid,
                            "--query-gpu=memory.used,utilization.gpu",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                        timeout=10,
                    )
                    mem, util = map(int, raw.strip().split(","))
                    rec = {"time": time.time(), "memory_mib": mem, "utilization": util}
                except Exception as exc:
                    rec = {"time": time.time(), "error": str(exc)}
                self.records.append(rec)
                f.write(json.dumps(rec) + "\n")
                self.stop.wait(1)

    def check(self):
        times = [r["time"] for r in self.records if "memory_mib" in r]
        if not times or time.time() - times[-1] > 30:
            raise RuntimeError("Allocated-card telemetry stale for >30 seconds")

    def close(self):
        self.stop.set()
        self.thread.join(timeout=12)
        valid = [r for r in self.records if "memory_mib" in r]
        times = [self.started] + [r["time"] for r in valid] + [time.time()]
        return {
            "uuid": self.uuid,
            "samples": len(valid),
            "errors": len(self.records) - len(valid),
            "peak_mib": max((r["memory_mib"] for r in valid), default=None),
            "max_gap_seconds": max(np.diff(times), default=0),
        }


def move(inputs):
    return {k: v.to("cuda") for k, v in inputs.items()}


def logical_update(model, opt, rows, microbatch, inputs, weights, ready=None):
    """All micro losses divide by the REAL logical size, including the 9-pair tail."""
    opt.zero_grad(set_to_none=True)
    stats = dict(
        data_seconds=0.0,
        transfer_seconds=0.0,
        compute_seconds=0.0,
        optimizer_seconds=0.0,
    )
    loss_sum = 0.0
    for offset in range(0, len(rows), microbatch):
        chunk = rows[offset : offset + microbatch]
        started = time.monotonic()
        cpu = (
            inputs.batch(chunk)
            if ready is None
            else collate(ready[offset : offset + microbatch], inputs.pad)
        )
        stats["data_seconds"] += time.monotonic() - started
        started = time.monotonic()
        batch = move(cpu)
        labels = torch.tensor([r["label"] for r in chunk], device="cuda")
        torch.cuda.synchronize()
        stats["transfer_seconds"] += time.monotonic() - started
        started = time.monotonic()
        logits = model(batch)
        loss = weighted_loss(logits, labels, weights, len(rows))
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss; no skipped batches")
        loss.backward()
        loss_sum += float(loss.detach())
        torch.cuda.synchronize()
        stats["compute_seconds"] += time.monotonic() - started
        del cpu, batch, labels, logits, loss
    started = time.monotonic()
    norm = torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True
    )
    opt.step()
    torch.cuda.synchronize()
    stats["optimizer_seconds"] = time.monotonic() - started
    stats.update(loss=loss_sum, grad_norm=float(norm), logical_size=len(rows))
    return stats


def classification_metrics(predictions):
    matrix = np.zeros((3, 3), dtype=np.int64)
    for p in predictions:
        matrix[p["label"], p["prediction"]] += 1
    tp = np.diag(matrix)
    denominator = matrix.sum(0) + matrix.sum(1)
    f1 = np.divide(
        2 * tp, denominator, out=np.zeros(3, dtype=float), where=denominator != 0
    )
    precision = np.divide(
        tp, matrix.sum(0), out=np.zeros(3, dtype=float), where=matrix.sum(0) != 0
    )
    recall = np.divide(
        tp, matrix.sum(1), out=np.zeros(3, dtype=float), where=matrix.sum(1) != 0
    )
    return {
        "macro_f1": float(f1.mean()),
        "class_f1": f1.tolist(),
        "class_precision": precision.tolist(),
        "class_recall": recall.tolist(),
        "accuracy": float(tp.sum() / matrix.sum()),
        "confusion_matrix": matrix.tolist(),
    }


def validate(model, rows, microbatch, inputs, weights, monitor, epoch):
    model.eval()
    preds, weighted_ce = [], 0.0
    state_digest = trained_state_digest(model)
    started = time.monotonic()
    with torch.no_grad():
        for i in range(0, len(rows), microbatch):
            chunk = rows[i : i + microbatch]
            x = move(inputs.batch(chunk))
            logits = model(x).float()
            labels = torch.tensor([r["label"] for r in chunk], device="cuda")
            weighted_ce += float(weighted_loss(logits, labels, weights, len(rows)))
            prob = logits.softmax(-1).cpu().tolist()
            for row, p in zip(chunk, prob):
                preds.append(
                    {
                        "sample_id": row["sample_id"],
                        "video_id": row["video_id"],
                        "label": row["label"],
                        "probabilities": p,
                        "prediction": int(np.argmax(p)),
                        "epoch": epoch,
                        "input_identity": inputs.expected[row["sample_id"]][
                            "input_identity"
                        ],
                    }
                )
                preds[-1]["trained_state_sha256"] = state_digest
            monitor.check()
    torch.cuda.synchronize()
    return preds, dict(
        classification_metrics(preds),
        weighted_ce=weighted_ce,
        seconds=time.monotonic() - started,
        count=len(preds),
    )
