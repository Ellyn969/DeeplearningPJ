"""Fit the report's ordinary and balanced offsets from training-action OOF logits.

The included scores were produced by five action-disjoint folds and three paired
head seeds. This command refits only two scalar offsets per arm/objective; it
never uses validation or test labels. Requires NumPy.
"""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def objective(z, y, weights, b, l2=0.001):
    shifted = z + np.array([b[0], 0, b[1]])
    shifted -= shifted.max(1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(1, keepdims=True))
    p = np.exp(logp)
    value = -(weights * logp[np.arange(len(y)), y]).sum() + 0.5 * l2 * (b @ b)
    selected = p[:, [0, 2]]
    target = np.column_stack([y == 0, y == 2])
    gradient = (weights[:, None] * (selected - target)).sum(0) + l2 * b
    hessian = np.diag((weights[:, None] * selected).sum(0))
    hessian -= np.einsum("n,ni,nj->ij", weights, selected, selected)
    hessian += l2 * np.eye(2)
    return value, gradient, hessian


def fit_offsets(oof, labels, balanced):
    if oof.shape != (3, len(labels), 3) or not np.isfinite(oof).all():
        raise ValueError("Expected finite logits [3 seeds, samples, 3 classes]")
    counts = np.bincount(labels, minlength=3)
    if np.any(counts == 0):
        raise ValueError("Offset fitting requires all three training classes")
    w = 1 / (3 * counts[labels]) if balanced else np.full(len(labels), 1 / len(labels))
    weights = np.tile(w, 3) / 3
    z = oof.reshape(-1, 3).astype(float)
    y = np.tile(labels, 3)
    b = np.zeros(2)
    for iteration in range(101):
        value, gradient, hessian = objective(z, y, weights, b)
        if not all(np.isfinite(x).all() for x in [value, gradient, hessian]):
            raise ValueError("Non-finite offset objective")
        if abs(gradient).max() <= 1e-9:
            return {
                "offset": [float(b[0]), 0.0, float(b[1])],
                "objective": float(value),
                "iterations": iteration,
                "gradient_linf": float(abs(gradient).max()),
                "l2": 0.001,
            }
        direction = -np.linalg.solve(hessian, gradient)
        for backtrack in range(40):
            alpha = 2.0 ** (-backtrack)
            candidate = b + alpha * direction
            candidate_value, _, _ = objective(z, y, weights, candidate)
            if candidate_value <= value + 1e-4 * alpha * (gradient @ direction):
                b = candidate
                break
        else:
            raise RuntimeError("Offset line search did not converge")
    raise RuntimeError("Offset optimizer did not converge")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof", type=Path, default=ROOT / "results/decision_oof.jsonl")
    args = parser.parse_args()
    records = [json.loads(x) for x in args.oof.read_text().splitlines()]
    training = [
        json.loads(x)
        for x in (ROOT / "data/final/train.jsonl").read_text().splitlines()
    ]
    by_id = {r["sample_id"]: r for r in training}
    if len(records) != len(by_id) or {r["sample_id"] for r in records} != set(by_id):
        raise ValueError("OOF records do not match the final training set")
    for r in records:
        if r["label"] != by_id[r["sample_id"]]["label"]:
            raise ValueError("OOF training label differs from final data")
    if set(r["fold"] for r in records) != set(range(5)):
        raise ValueError("Expected five OOF folds")
    for field in ["video_id", "scene_component_id", "action_block_id"]:
        groups = {}
        for r in records:
            g = by_id[r["sample_id"]][field]
            groups.setdefault(g, set()).add(r["fold"])
        if any(len(folds) != 1 for folds in groups.values()):
            raise ValueError("OOF folds cross " + field)
    labels = np.array([r["label"] for r in records])
    expected = json.loads((ROOT / "results/decision_offsets.json").read_text())
    result = {}
    for arm in ["joint", "text"]:
        logits = np.array([r[arm + "_logits"] for r in records]).transpose(1, 0, 2)
        result[arm] = {}
        for name, balanced in [("ordinary_nll", False), ("balanced_nll", True)]:
            fit = fit_offsets(logits, labels, balanced)
            if not np.allclose(
                fit["offset"], expected[arm][name]["offset"], rtol=0, atol=1e-9
            ):
                raise AssertionError(
                    "Fitted offsets differ from the final reported values"
                )
            result[arm][name] = fit
    print(
        json.dumps(
            {
                "status": "passed",
                "training_pairs": len(records),
                "folds": 5,
                "head_seeds": 3,
                "fitted": result,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
