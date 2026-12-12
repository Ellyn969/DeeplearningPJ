"""Recalculate released scores and test intervals without models, videos or training.

Run from any directory: python results/verify_results.py
Requires NumPy. No files are modified.
"""

from pathlib import Path
import json

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data/final"
SEEDS = [20261140, 20261141, 20261142]


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def check(actual, expected, name, atol=1e-9):
    if not np.allclose(actual, expected, atol=atol, rtol=0):
        raise AssertionError(f"{name}: {actual!r} != {expected!r}")


def macro(confusion):
    """Last column may contain invalid generations, which remain errors."""
    confusion = np.asarray(confusion, dtype=float)
    tp = np.diagonal(confusion[..., :3], axis1=-2, axis2=-1)
    denominator = confusion.sum(-1) + confusion[..., :3].sum(-2)
    return np.divide(
        2 * tp, denominator, out=np.zeros_like(tp), where=denominator > 0
    ).mean(-1)


def score(y, prediction):
    pred = np.where(np.isin(prediction, [0, 1, 2]), prediction, 3).astype(int)
    confusion = np.bincount(4 * y + pred, minlength=12).reshape(3, 4)
    return {
        "macro_f1": float(macro(confusion)),
        "accuracy": float(np.trace(confusion[:, :3]) / len(y)),
        "confusion": confusion,
    }


def validate_prediction_file(path, gold):
    records = rows(path)
    if [(r["sample_id"], r["video_id"]) for r in records] != [
        (r["sample_id"], r["video_id"]) for r in gold
    ]:
        raise AssertionError(f"Sample identity or order differs: {path.name}")
    return records


def predictions(records, offset=None):
    if "logits" in records[0]:
        z = np.array([r["logits"] for r in records], dtype=np.float64)
        if offset is not None:
            z = z + np.asarray(offset, dtype=np.float64)
        if not np.isfinite(z).all():
            raise ValueError("Non-finite logits")
        return z.argmax(-1), z
    pred = np.array(
        [r["prediction"] if r["prediction"] is not None else 3 for r in records],
        dtype=int,
    )
    if "probabilities" in records[0]:
        p = np.array([r["probabilities"] for r in records])
        if not np.isfinite(p).all() or (p < 0).any():
            raise ValueError("Invalid saved probabilities")
        check(p.sum(-1), np.ones(len(records)), "probability sums", atol=2e-6)
        check(p.argmax(-1), pred, "saved probabilities versus prediction")
    return pred, None


def verify_reference(actual, reference, name):
    check(actual["macro_f1"], reference["macro_f1"], name + " macro-F1")
    check(actual["accuracy"], reference["accuracy"], name + " accuracy")
    for key in ("confusion_matrix", "confusion_true012_pred012_invalid"):
        if key in reference:
            expected = np.asarray(reference[key])
            check(
                actual["confusion"][:, : expected.shape[1]],
                expected,
                name + " confusion counts",
            )


def main():
    index = read(HERE / "prediction_index.json")
    offsets = read(HERE / "decision_offsets.json")
    test = rows(DATA / "test.jsonl")
    val = rows(DATA / "validation.jsonl")
    if len(test) != 319 or len(val) != 452:
        raise AssertionError("Unexpected final cohort size")
    y = np.array([r["label"] for r in test])
    check(np.bincount(y, minlength=3), [80, 212, 27], "test class support")
    blocks = read(DATA / "bootstrap_blocks.json")
    draws = np.load(DATA / "bootstrap_indices.npy", allow_pickle=False)
    if draws.shape != (2000, 22) or len(blocks) != 22:
        raise AssertionError("Unexpected shared block resampling design")
    if set(blocks) != {r["action_block_id"] for r in test}:
        raise AssertionError("Bootstrap block IDs differ from final test set")
    row_blocks = np.array([blocks.index(r["action_block_id"]) for r in test])
    qwen = read(HERE / "test/qwen_metrics.json")
    other = read(HERE / "test/other_metrics.json")
    reference = {**qwen["scores"], **other["scores"]}
    all_scores, all_bootstrap = {}, {}
    for model, spec in index["test"].items():
        records = validate_prediction_file(HERE / spec["path"], test)
        settings = (
            offsets["joint" if model.startswith("QP1-Joint") else "text"]
            if model.startswith("QP1")
            else {"identity": {"offset": [0, 0, 0]}}
        )
        for setting, definition in settings.items():
            name = model + "/" + setting if spec["family"] == "Qwen" else model
            pred, z = predictions(records, definition["offset"])
            actual = score(y, pred)
            verify_reference(actual, reference[name], name)
            if z is not None:
                z = z - z.max(-1, keepdims=True)
                log_prob = z - np.log(np.exp(z).sum(-1, keepdims=True))
                p = np.exp(log_prob)
                check(
                    -log_prob[np.arange(len(y)), y].mean(),
                    reference[name]["nll"],
                    name + " NLL",
                )
                check(
                    ((p - np.eye(3)[y]) ** 2).sum(-1).mean(),
                    reference[name]["brier"],
                    name + " Brier",
                )
            matrix = np.zeros((len(blocks), 3, 4), dtype=int)
            for b in range(len(blocks)):
                take = row_blocks == b
                matrix[b] = score(y[take], pred[take])["confusion"]
            boot = macro(matrix[draws].sum(1))
            interval_key = (
                "descriptive_action_bootstrap_interval_pct"
                if spec["family"] == "Qwen"
                else "action_bootstrap_interval_pct"
            )
            check(
                np.percentile(boot * 100, [2.5, 97.5]),
                reference[name][interval_key],
                name + " interval",
            )
            all_scores[name] = actual["macro_f1"]
            all_bootstrap[name] = boot
    if set(all_scores) != set(reference) or len(all_scores) != 39:
        raise AssertionError("Missing or extra held-out settings")

    contrasts = {
        "A_Q-Lang_minus_Q-Frozen": (["Q-Lang/identity"], ["Q-Frozen/identity"]),
        "A_Q-LangVision_minus_Q-Lang": (["Q-LangVision/identity"], ["Q-Lang/identity"]),
        "AutoEval_R2_minus_R1": (
            [f"AutoEval_R2_{s}" for s in [20261130, 20261131]],
            [f"AutoEval_R1_{s}" for s in [20261130, 20261131]],
        ),
    }
    for arm in ["queryoff", "mean", "null"]:
        contrasts["N3_full_minus_" + arm] = (
            [f"N3_full_{s}" for s in [20261230, 20261231, 20261232]],
            [f"N3_{arm}_{s}" for s in [20261230, 20261231, 20261232]],
        )
    for setting in ["identity", "balanced_nll", "ordinary_nll"]:
        contrasts["B_Joint_minus_Text_" + setting] = (
            [f"QP1-Joint_s{s}/{setting}" for s in SEEDS],
            [f"QP1-Text_s{s}/{setting}" for s in SEEDS],
        )
    for arm in ["Joint", "Text"]:
        for setting in ["balanced_nll", "ordinary_nll"]:
            contrasts[f"C_{arm}_{setting}_minus_identity"] = (
                [f"QP1-{arm}_s{s}/{setting}" for s in SEEDS],
                [f"QP1-{arm}_s{s}/identity" for s in SEEDS],
            )
    reference_contrasts = {**qwen["comparisons"], **other["contrasts"]}
    if set(contrasts) != set(reference_contrasts):
        raise AssertionError("Contrast names do not match published results")
    for name, (left, right) in contrasts.items():
        r = reference_contrasts[name]
        deltas = [100 * (all_scores[a] - all_scores[b]) for a, b in zip(left, right)]
        check(deltas, r["per_seed_delta_pp"], name + " seed differences")
        check(np.mean(deltas), r["mean_delta_pp"], name + " mean difference")
        boot = np.mean(
            [all_bootstrap[a] - all_bootstrap[b] for a, b in zip(left, right)], axis=0
        )
        interval = r.get(
            "descriptive_action_bootstrap_interval_pp",
            r.get("action_bootstrap_interval_pp"),
        )
        check(
            np.percentile(boot * 100, [2.5, 97.5]), interval, name + " paired interval"
        )

    yval = np.array([r["label"] for r in val])
    check(np.bincount(yval, minlength=3), [116, 283, 53], "validation class support")
    dev = {}
    for model, spec in index["validation"].items():
        records = validate_prediction_file(HERE / spec["path"], val)
        pred, _ = predictions(records)
        actual = score(yval, pred)
        verify_reference(actual, spec["reference_metrics"], model)
        dev[model] = records
    decision = read(HERE / "validation/decision_metrics.json")
    for arm in ["joint", "text"]:
        for setting in offsets[arm]:
            for i, seed in enumerate(SEEDS):
                pred, _ = predictions(
                    dev[f"QP1-{arm.title()}_s{seed}"], offsets[arm][setting]["offset"]
                )
                verify_reference(
                    score(yval, pred),
                    decision["per_seed"][f"{arm}/{setting}"][i],
                    f"validation {arm}/{setting}/{seed}",
                )
    catalog = rows(HERE / "same_rule_pairs.jsonl")
    if len(catalog) != 26:
        raise AssertionError("Unexpected same-rule catalog")
    pair_successes = []
    for seed in SEEDS:
        model = f"QP1-Joint_s{seed}"
        pred, _ = predictions(dev[model])
        lookup = dict(zip((r["sample_id"] for r in val), pred))
        successes = [
            p
            for p in catalog
            if lookup[p["left_id"]] == p["left_label"]
            and lookup[p["right_id"]] == p["right_label"]
        ]
        check(len(successes), 5, model + " same-rule pair successes")
        if any(0 in (p["left_label"], p["right_label"]) for p in successes):
            raise AssertionError("Unexpected successful violation pair")
        pair_successes.append(len(successes))
    print(
        json.dumps(
            {
                "status": "passed",
                "test_rows": len(test),
                "test_model_settings": len(all_scores),
                "paired_test_contrasts": len(contrasts),
                "shared_action_bootstrap_draws": len(draws),
                "validation_prediction_sets": len(dev),
                "validation_decision_settings": 18,
                "same_rule_pair_successes": pair_successes,
                "new_training_or_inference": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
