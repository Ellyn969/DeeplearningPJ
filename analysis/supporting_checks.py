"""Recalculate development stratification and window diagnostics from final outputs.

This does not run models or assign labels to intervened videos. Requires NumPy.
"""

from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "results"))
from verify_results import (
    check,
    macro,
    predictions,
    read,
    rows,
    validate_prediction_file,
)


def main():
    data = rows(ROOT / "data/final/validation.jsonl")
    index = read(ROOT / "results/prediction_index.json")["validation"]
    expected = read(ROOT / "results/decisions_and_robustness.json")["target_weighting"]
    y = np.array([r["label"] for r in data])
    groups = np.array([r["action_block_id"] for r in data])
    generators = np.array([r["generator_id"] for r in data])
    counts = Counter(groups)
    balanced_weight = np.array([1 / counts[g] for g in groups])
    seeds = [20261130, 20261131]
    models = {name: [f"AutoEval_{name}_s{s}" for s in seeds] for name in ["R1", "R2"]}
    models.update(
        {
            name: [f"Joint_{name}_s{s}" for s in seeds]
            for name in ["full", "null", "queryoff"]
        }
    )
    models.update({name: [f"{name}_s{s}" for s in seeds] for name in ["N3", "P1-W"]})
    models.update(
        {name: [f"{name}_s20261130"] for name in ["Q-Frozen", "Q-Lang", "Q-LangVision"]}
    )
    models.update(
        {
            name: [f"{name}_s{s}" for s in [20261140, 20261141, 20261142]]
            for name in ["QP1-Joint", "QP1-Text"]
        }
    )
    pred = {
        name: predictions(
            validate_prediction_file(ROOT / "results" / spec["path"], data)
        )[0]
        for name, spec in index.items()
    }

    def difference(left, right, take=None, weight=None):
        if take is None:
            take = np.ones(len(y), dtype=bool)
        w = np.ones(len(y)) if weight is None else weight

        def f1(p):
            cm = np.bincount(
                3 * y[take] + p[take], weights=w[take], minlength=9
            ).reshape(3, 3)
            return macro(cm)

        return 100 * np.mean(
            [f1(pred[a]) - f1(pred[b]) for a, b in zip(models[left], models[right])]
        )

    for ref in expected:
        left, right = ref["left"], ref["right"]
        check(difference(left, right), ref["row_weighted_pp"], left + " row weighting")
        check(
            difference(left, right, weight=balanced_weight),
            ref["equal_block_pp"],
            left + " equal block weighting",
        )
        for g in sorted(set(generators)):
            check(
                difference(left, right, generators == g),
                ref["generator_pp"][g],
                left + " " + g,
            )
        deleted = [difference(left, right, groups != g) for g in sorted(set(groups))]
        check(
            [min(deleted), max(deleted)],
            ref["leave_one_block_range_pp"],
            left + " block deletion",
        )

    with (ROOT / "results/window_conditions.csv").open() as stream:
        conditions = list(csv.DictReader(stream))
    baseline = {
        (r["case"], r["seed"]): r for r in conditions if r["condition"] == "original"
    }
    window = read(ROOT / "results/window_diagnostic.json")
    aggregate = {}
    for row in conditions:
        if row["condition"] == "original":
            continue
        if row["original_label"]:
            raise AssertionError("Intervention must not inherit an original gold label")
        base = baseline[(row["case"], row["seed"])]
        name = (
            "mask"
            if row["condition"].startswith(("leave_", "only_"))
            else row["condition"]
        )
        group = aggregate.setdefault(
            name,
            {"comparisons": 0, "argmax_changes": 0, "max_probability_abs_delta": 0},
        )
        group["comparisons"] += 1
        group["argmax_changes"] += int(row["prediction"] != base["prediction"])
        delta = max(
            abs(float(row[k]) - float(base[k]))
            for k in ["p_violated", "p_followed", "p_cbd"]
        )
        check(
            delta,
            float(row["probability_max_abs_delta"]),
            "window probability difference",
        )
        group["max_probability_abs_delta"] = max(
            group["max_probability_abs_delta"], delta
        )
    for name in aggregate:
        for key, value in aggregate[name].items():
            check(value, window["groups"][name][key], name + " " + key)
    print(
        json.dumps(
            {
                "status": "passed",
                "development_stratified_contrasts": len(expected),
                "generators": len(set(generators)),
                "action_blocks": len(set(groups)),
                "window_case_conditions": len(conditions),
                "mask_comparisons": 48,
                "new_training_or_inference": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
