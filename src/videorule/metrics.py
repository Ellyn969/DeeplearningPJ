"""Fixed class order, paired initialization, and sample ordering."""

import hashlib
import os
import random
import numpy as np
import torch


def classification_metrics(labels, probabilities):
    labels = torch.as_tensor(labels, dtype=torch.long, device="cpu")
    probs = torch.as_tensor(probabilities, dtype=torch.float64, device="cpu")
    if (
        labels.ndim != 1
        or not len(labels)
        or probs.shape != (len(labels), 3)
        or (labels < 0).any()
        or (labels > 2).any()
        or not torch.isfinite(probs).all()
        or (probs < 0).any()
        or (probs > 1).any()
        or not torch.allclose(
            probs.sum(-1), torch.ones(len(labels), dtype=probs.dtype), atol=1e-6, rtol=0
        )
    ):
        raise ValueError("Invalid labels or three-class probabilities")
    predicted = probs.argmax(-1)
    matrix = torch.bincount(labels * 3 + predicted, minlength=9).reshape(3, 3)
    classes = []
    for k in range(3):
        tp, support, assigned = (
            int(matrix[k, k]),
            int(matrix[k].sum()),
            int(matrix[:, k].sum()),
        )
        classes.append(
            {
                "label": k,
                "precision": tp / assigned if assigned else 0.0,
                "recall": tp / support if support else None,
                "f1": 2 * tp / (support + assigned) if support + assigned else 0.0,
                "support": support,
            }
        )
    return {
        "macro_f1": sum(c["f1"] for c in classes) / 3,
        "accuracy": float((predicted == labels).double().mean()),
        "confusion_matrix": matrix.tolist(),
        "per_class": classes,
        "label_order": [0, 1, 2],
        "zero_division": 0,
        "samples": len(labels),
    }


def epoch_indices(indices, seed, epoch):
    # Dedicated data RNG: model construction, dropout, and evaluation cannot alter it.
    order_seed = int(hashlib.sha256(f"{seed}:{epoch}".encode()).hexdigest()[:16], 16)
    generator = torch.Generator(device="cpu").manual_seed(order_seed)
    return [
        indices[i]
        for i in torch.randperm(
            len(indices), generator=generator, device="cpu"
        ).tolist()
    ]


def state_hash(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def set_reproducible(seed, device):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in this process; no CPU fallback")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
