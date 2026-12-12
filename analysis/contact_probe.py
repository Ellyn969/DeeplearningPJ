"""Final seven-video contact-state probe: fixed grouped ridge and score replay.

The released arrays contain 14 selected positions in six action/scene groups.
A is the 49-cell pre-sum representation, B its spatial sum, C metadata only.
This is a development diagnostic on training videos, not test performance.
"""

from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (20261130, 20261131)
ARMS = ("A_20261130", "B_20261130", "A_20261131", "B_20261131", "C")


class DFRidge:
    """Weighted centered linear-kernel ridge with a label-independent fixed effective df."""

    def fit(self, x, y, weight, target_df):
        x, y, weight = (
            np.asarray(x, dtype=np.float64),
            np.asarray(y, dtype=np.float64),
            np.asarray(weight, dtype=np.float64),
        )
        if x.ndim != 2 or y.shape != (len(x),) or weight.shape != y.shape:
            raise ValueError("Invalid feature/target/weight dimensions")
        if (
            not (
                np.isfinite(x).all()
                and np.isfinite(y).all()
                and np.isfinite(weight).all()
            )
            or (weight <= 0).any()
        ):
            raise ValueError("Non-finite input or non-positive weight")
        weight = weight / weight.sum()
        self.mean_x = weight @ x
        self.mean_y = float(weight @ y)
        centered = x - self.mean_x
        self.scale = float(np.sum(weight[:, None] * centered**2))
        if self.scale <= 0:
            raise ValueError("Constant representation")
        self.train = centered / np.sqrt(self.scale)
        rootw = np.sqrt(weight)
        kernel = self.train @ self.train.T
        weighted = rootw[:, None] * kernel * rootw[None, :]
        values = np.maximum(np.linalg.eigvalsh(weighted), 0)
        rank = int(np.sum(values > max(values[-1], 1.0) * 1e-10))
        if not 0 < target_df < rank:
            raise ValueError(f"Effective df {target_df} unsupported by rank {rank}")
        low, high = 0.0, max(1.0, float(values[-1]))
        while np.sum(values / (values + high)) > target_df:
            high *= 2
        for _ in range(100):
            middle = (low + high) / 2
            if np.sum(values / (values + middle)) > target_df:
                low = middle
            else:
                high = middle
        self.regularization = (low + high) / 2
        self.effective_df = float(np.sum(values / (values + self.regularization)))
        self.rank = rank
        dual = np.linalg.solve(
            weighted + self.regularization * np.eye(len(x)), rootw * (y - self.mean_y)
        )
        self.coefficients = rootw * dual
        self.weight = weight
        if abs(self.effective_df - target_df) > 1e-8:
            raise AssertionError("Effective-df root solver failed")
        return self

    def predict(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.train.shape[1] or not np.isfinite(x).all():
            raise ValueError("Prediction dimensions or finite values invalid")
        centered = (x - self.mean_x) / np.sqrt(self.scale)
        return centered @ self.train.T @ self.coefficients + self.mean_y


def nuisance_budget(rank, target_df_ab):
    """Prespecified feature-only C budget; no outcomes/hyperparameter search."""
    if not isinstance(rank, (int, np.integer)) or rank < 0 or target_df_ab <= 0:
        raise ValueError("Invalid nuisance rank or A/B target df")
    return 0.0 if rank == 0 else min(float(target_df_ab), rank / 2.0)


class NuisanceRidge:
    """C uses min(d_AB, rank_C/2); rank-zero features yield a weighted constant score."""

    def fit(self, x, y, weight, target_df_ab):
        x, y, weight = (
            np.asarray(x, dtype=np.float64),
            np.asarray(y, dtype=np.float64),
            np.asarray(weight, dtype=np.float64),
        )
        if x.ndim != 2 or y.shape != (len(x),) or weight.shape != y.shape:
            raise ValueError("Invalid nuisance feature/target/weight dimensions")
        if (
            not (
                np.isfinite(x).all()
                and np.isfinite(y).all()
                and np.isfinite(weight).all()
            )
            or (weight <= 0).any()
        ):
            raise ValueError("Non-finite nuisance data or invalid weights")
        weight = weight / weight.sum()
        centered = x - weight @ x
        scale = float(np.sum(weight[:, None] * centered**2))
        if scale <= 0:
            rank = 0
        else:
            z = centered / np.sqrt(scale)
            weighted = np.sqrt(weight[:, None]) * (z @ z.T) * np.sqrt(weight[None, :])
            values = np.maximum(np.linalg.eigvalsh(weighted), 0)
            rank = int(np.sum(values > max(values[-1], 1.0) * 1e-10))
        self.rank = rank
        self.target_df = nuisance_budget(rank, target_df_ab)
        self.width = x.shape[1]
        self.constant_score = float(weight @ y)
        self.model = None if rank == 0 else DFRidge().fit(x, y, weight, self.target_df)
        self.effective_df = 0.0 if self.model is None else self.model.effective_df
        return self

    def predict(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.width or not np.isfinite(x).all():
            raise ValueError("Invalid nuisance prediction input")
        return (
            np.full(len(x), self.constant_score)
            if self.model is None
            else self.model.predict(x)
        )


def groups_and_weights(records):
    """Unify scene/action links; one pair per video, each block/video/label equally weighted."""
    parent = {}

    def find(v):
        parent.setdefault(v, v)
        if parent[v] != v:
            parent[v] = find(parent[v])
        return parent[v]

    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    for r in records:
        union("action:" + r["action_block_id"], "scene:" + r["scene_component_id"])
    groups = [find("action:" + r["action_block_id"]) for r in records]
    videos = defaultdict(set)
    for r, g in zip(records, groups):
        videos[g].add(r["video_id"])
    weights = np.array(
        [1 / len(videos) / len(videos[g]) / 2 for r, g in zip(records, groups)]
    )
    return groups, weights


def require(condition, message):
    if not condition:
        raise ValueError(message)


def kernel_rank(x, weight):
    """Feature-only preflight, identical rank threshold and global scale to DFRidge."""
    x, weight = np.asarray(x, dtype=np.float64), np.asarray(weight, dtype=np.float64)
    weight = weight / weight.sum()
    centered = x - weight @ x
    scale = float(np.sum(weight[:, None] * centered**2))
    if scale <= 0:
        return 0, scale
    z = centered / np.sqrt(scale)
    values = np.maximum(
        np.linalg.eigvalsh(
            np.sqrt(weight[:, None]) * (z @ z.T) * np.sqrt(weight[None, :])
        ),
        0,
    )
    return int(np.sum(values > max(float(values[-1]), 1.0) * 1e-10)), scale


def validate_pairs(records):
    pairs, positions = defaultdict(list), set()
    for r in records:
        require(
            type(r["label"]) is int and r["label"] in (0, 1),
            "Only binary resolved labels are accepted",
        )
        key = (r["video_id"], r["window_id"], r["tubelet_index"])
        require(key not in positions, "Repeated selected point")
        positions.add(key)
        pairs[r["pair_id"]].append(r)
    videos = set()
    for items in pairs.values():
        require(
            len(items) == 2 and {r["label"] for r in items} == {0, 1},
            "Incomplete contact/separated pair",
        )
        for field in (
            "video_id",
            "sample_id",
            "action_block_id",
            "scene_component_id",
            "window_id",
            "card_id",
        ):
            require(
                len({r[field] for r in items}) == 1, "Pair identity mismatch: " + field
            )
        require(items[0]["video_id"] not in videos, "Multiple pairs per video")
        videos.add(items[0]["video_id"])


def fit_plan(api, records, arms):
    """All split/rank/capacity checks are feature/identity-only; no target scores."""
    require(tuple(arms) == ARMS, "Fixed arm set/order cannot change")
    require(
        all(
            x.ndim == 2 and len(x) == len(records) and np.isfinite(x).all()
            for x in arms.values()
        ),
        "Feature rows differ from records or are nonfinite",
    )
    groups, _ = api.groups_and_weights(records)
    components = sorted(set(groups))
    require(len(components) >= 3, "At least three action/scene components are needed")
    folds = []
    for held in components:
        fit = np.array([i for i, g in enumerate(groups) if g != held], dtype=int)
        test = np.array([i for i, g in enumerate(groups) if g == held], dtype=int)
        train_records = [records[i] for i in fit]
        fit_groups, weight = api.groups_and_weights(
            train_records
        )  # Recompute, never subset full-batch weights.
        nfit = len({r["video_id"] for r in train_records})
        df = min(8, nfit // 2)
        require(
            df >= 2 and len(set(fit_groups)) >= 2,
            "Fold has insufficient independent fit support",
        )
        require(abs(float(weight.sum()) - 1) < 1e-12, "Fold weights are not normalized")
        stats = {}
        for arm, x in arms.items():
            rank, scale = kernel_rank(x[fit], weight)
            if arm != "C":
                require(
                    rank > df,
                    f"{held}/{arm}: rank {rank} cannot support fixed df {df}; no fallback/search",
                )
            stats[arm] = {
                "rank": rank,
                "scale": scale,
                "target_df": api.nuisance_budget(rank, df) if arm == "C" else float(df),
            }
        folds.append(
            {
                "held": held,
                "fit": fit,
                "test": test,
                "weights": weight,
                "fit_groups": fit_groups,
                "fit_videos": nfit,
                "target_df_AB": df,
                "feature_preflight": stats,
            }
        )
    return groups, folds


def grouped_means(videos, key):
    groups = defaultdict(list)
    for v in videos:
        groups[v[key]].append(v)
    rows = []
    for name, items in sorted(groups.items()):
        rows.append(
            {
                key: name,
                "videos": len(items),
                "pair_rank": float(np.mean([x["pair_rank"] for x in items])),
                "balanced_accuracy": float(
                    np.mean([x["balanced_accuracy"] for x in items])
                ),
            }
        )
    return {
        "groups": len(rows),
        "videos": len(videos),
        "pair_rank": float(np.mean([r["pair_rank"] for r in rows])) if rows else None,
        "balanced_accuracy": float(np.mean([r["balanced_accuracy"] for r in rows]))
        if rows
        else None,
        "per_group": rows,
    }


def summarize_arm(scores):
    pairs = defaultdict(list)
    for point in scores:
        pairs[point["pair_id"]].append(point)
    videos = []
    for pair_id, items in sorted(pairs.items()):
        require(len(items) == 2, "Heldout pair has missing scores")
        contact = next(x for x in items if x["label"] == 1)
        separated = next(x for x in items if x["label"] == 0)
        margin = contact["score"] - separated["score"]
        videos.append(
            {
                "pair_id": pair_id,
                "video_id": contact["video_id"],
                "action_block_id": contact["action_block_id"],
                "heldout_component": contact["heldout_component"],
                "pair_rank": 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5,
                "margin": margin,
                "balanced_accuracy": 0.5
                * (int(contact["score"] > 0) + int(separated["score"] <= 0)),
                "temporal_order": "contact_earlier"
                if contact["tubelet_index"] < separated["tubelet_index"]
                else "contact_later",
            }
        )
    strata = {}
    for order in ("contact_earlier", "contact_later"):
        subset = [v for v in videos if v["temporal_order"] == order]
        strata[order] = {
            "action_block_equal": grouped_means(subset, "action_block_id"),
            "component_equal": grouped_means(subset, "heldout_component"),
        }
    return {
        "action_block_equal": grouped_means(videos, "action_block_id"),
        "component_equal": grouped_means(videos, "heldout_component"),
        "temporal_order_strata": strata,
        "per_video": videos,
        "zero_score_points": sum(x["score"] == 0 for x in scores),
    }


def compare_arms(summaries):
    result = {}
    for seed in SEEDS:
        a, b = summaries[f"A_{seed}"], summaries[f"B_{seed}"]
        comparisons = {}
        for grouping, key in (
            ("action_block_equal", "action_block_id"),
            ("component_equal", "heldout_component"),
        ):
            left = {r[key]: r for r in a[grouping]["per_group"]}
            right = {r[key]: r for r in b[grouping]["per_group"]}
            comparisons[grouping] = {
                "pair_rank_delta": a[grouping]["pair_rank"] - b[grouping]["pair_rank"],
                "balanced_accuracy_delta": a[grouping]["balanced_accuracy"]
                - b[grouping]["balanced_accuracy"],
                "per_group": [
                    {
                        key: k,
                        "videos": left[k]["videos"],
                        "pair_rank_delta": left[k]["pair_rank"] - right[k]["pair_rank"],
                        "balanced_accuracy_delta": left[k]["balanced_accuracy"]
                        - right[k]["balanced_accuracy"],
                    }
                    for k in sorted(left)
                ],
            }
        result[str(seed)] = comparisons
    mean = {}
    for grouping, key in (
        ("action_block_equal", "action_block_id"),
        ("component_equal", "heldout_component"),
    ):
        values = [result[str(seed)][grouping] for seed in SEEDS]
        mean[grouping] = {
            metric: float(np.mean([x[metric] for x in values]))
            for metric in ("pair_rank_delta", "balanced_accuracy_delta")
        }
        mean[grouping]["per_group"] = [
            {
                key: row[key],
                "videos": row["videos"],
                **{
                    metric: float(np.mean([v["per_group"][i][metric] for v in values]))
                    for metric in ("pair_rank_delta", "balanced_accuracy_delta")
                },
            }
            for i, row in enumerate(values[0]["per_group"])
        ]
    return {
        "matched_seed_differences": result,
        "arithmetic_mean_of_both_seeds": mean,
        "seed_selected": False,
        "bootstrap_performed": False,
    }


def descriptive_deletions(summaries):
    """Delete one component's existing heldout scores; never refit or select."""
    components = sorted(
        {r["heldout_component"] for r in summaries[ARMS[0]]["per_video"]}
    )
    rows = []
    for deleted in components:
        differences = {}
        for seed in SEEDS:
            values = {}
            for letter in ("A", "B"):
                remaining = [
                    v
                    for v in summaries[f"{letter}_{seed}"]["per_video"]
                    if v["heldout_component"] != deleted
                ]
                values[letter] = grouped_means(remaining, "action_block_id")
            differences[str(seed)] = {
                "pair_rank_delta": values["A"]["pair_rank"] - values["B"]["pair_rank"],
                "balanced_accuracy_delta": values["A"]["balanced_accuracy"]
                - values["B"]["balanced_accuracy"],
            }
        rows.append(
            {
                "deleted_component": deleted,
                "matched_seed_differences": differences,
                "both_seed_mean": {
                    metric: float(np.mean([d[metric] for d in differences.values()]))
                    for metric in ("pair_rank_delta", "balanced_accuracy_delta")
                },
            }
        )
    return {
        "method": "Delete one component from existing heldout scores, then recompute video/action-block means; no refit",
        "inferential_claim": False,
        "rows": rows,
    }


def run_cross_validation(api, records, arms, *, mode):
    require(
        mode in {"synthetic_only", "released_human_submission"}, "Unknown fitting mode"
    )
    expected_origin = "synthetic" if mode == "synthetic_only" else "human_submission"
    require(
        all(r.get("label_origin") == expected_origin for r in records),
        "Record origin differs from permitted mode",
    )
    if mode == "synthetic_only":
        require(
            all(r["sample_id"].startswith("synthetic_") for r in records),
            "Real records in synthetic path",
        )
    validate_pairs(records)
    groups, folds = fit_plan(api, records, arms)
    y = np.array([2 * r["label"] - 1 for r in records], dtype=np.float64)
    all_scores, diagnostics = [], []
    for fold in folds:
        fit, test, weight = fold["fit"], fold["test"], fold["weights"]
        for arm, x in arms.items():
            model = (api.NuisanceRidge() if arm == "C" else api.DFRidge()).fit(
                x[fit], y[fit], weight, fold["target_df_AB"]
            )
            require(
                model.rank == fold["feature_preflight"][arm]["rank"],
                "Fit/preflight rank mismatch",
            )
            expected_df = fold["feature_preflight"][arm]["target_df"]
            require(
                abs(model.effective_df - expected_df) < 1e-8,
                "Actual effective df differs from fixed target",
            )
            held_scores = model.predict(x[test])
            train_scores = model.predict(x[fit])
            require(
                np.isfinite(held_scores).all() and np.isfinite(train_scores).all(),
                "Nonfinite fitted scores",
            )
            ridge = model.model if arm == "C" else model
            diagnostics.append(
                {
                    "arm": arm,
                    "heldout_component": fold["held"],
                    "fit_video_count": fold["fit_videos"],
                    "fit_component_count": len(set(fold["fit_groups"])),
                    "fit_record_indices": fit.tolist(),
                    "heldout_record_indices": test.tolist(),
                    "fit_weights": weight.tolist(),
                    "fit_weights_sum": float(weight.sum()),
                    "fit_target_values": sorted(set(y[fit].tolist())),
                    "rank": int(model.rank),
                    "target_df_AB": fold["target_df_AB"],
                    "target_df": expected_df,
                    "actual_df": float(model.effective_df),
                    "lambda": float(ridge.regularization)
                    if ridge is not None
                    else None,
                    "mode": "constant_weighted_mean"
                    if ridge is None
                    else "weighted_kernel_ridge",
                    "global_fit_scale": float(ridge.scale)
                    if ridge is not None
                    else 0.0,
                    "train_weighted_mse": float(
                        weight @ ((train_scores - y[fit]) ** 2)
                    ),
                    "train_weighted_classification_error": float(
                        weight @ ((train_scores > 0) != (y[fit] > 0))
                    ),
                    "feature_dimension": int(x.shape[1]),
                    "normalization_fit_only": True,
                }
            )
            for index, score in zip(test, held_scores):
                all_scores.append(
                    {
                        **records[index],
                        "record_index": int(index),
                        "arm": arm,
                        "seed": None if arm == "C" else int(arm.split("_")[1]),
                        "heldout_component": groups[index],
                        "score": float(score),
                        "predicted_label": int(score > 0),
                    }
                )
    require(
        len(all_scores) == len(records) * len(ARMS),
        "Missing or repeated cross-validation outputs",
    )
    summaries = {
        arm: summarize_arm([x for x in all_scores if x["arm"] == arm]) for arm in ARMS
    }
    order_support = {
        order: len(
            {
                v["heldout_component"]
                for v in summaries[ARMS[0]]["per_video"]
                if v["temporal_order"] == order
            }
        )
        for order in ("contact_earlier", "contact_later")
    }
    return {
        "heldout_scores": all_scores,
        "fold_diagnostics": diagnostics,
        "arm_summaries": summaries,
        "A_minus_B": compare_arms(summaries),
        "fold_count": len(folds),
        "delete_one_component_descriptive": descriptive_deletions(summaries),
        "interpretation_gates": {
            "temporal_order_component_counts": order_support,
            "each_order_has_at_least_two_components": all(
                n >= 2 for n in order_support.values()
            ),
            "gate_meaning": "Interpretation safeguard, not a power calculation; no fitted arm/fold is selected by it",
        },
        "scope": "Exploratory probe within N3 training-data exposure; not unseen-system action generalization.",
        "no_bootstrap_reason": "Only a few independent components; report every component without small-n bootstrap inference.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Repeat the fixed small CPU ridge fits from released arrays",
    )
    args = parser.parse_args()
    folder = ROOT / "results/contact_probe"
    scores = [json.loads(x) for x in (folder / "scores.jsonl").read_text().splitlines()]
    expected = json.loads((folder / "summary.json").read_text())
    summaries = {
        arm: summarize_arm([x for x in scores if x["arm"] == arm]) for arm in ARMS
    }
    if summaries != expected["arm_summaries"]:
        raise AssertionError("Probe rankings differ from final archived summary")
    if compare_arms(summaries) != expected["A_minus_B"]:
        raise AssertionError("Probe contrasts differ from final archived summary")
    if descriptive_deletions(summaries) != expected["delete_one_component_descriptive"]:
        raise AssertionError(
            "Component-deletion results differ from final archived summary"
        )
    max_error = None
    if args.refit:
        records = [
            json.loads(x) for x in (folder / "records.jsonl").read_text().splitlines()
        ]
        arrays = np.load(folder / "features.npz", allow_pickle=False)
        arms = {arm: arrays[arm] for arm in ARMS}
        api = SimpleNamespace(
            DFRidge=DFRidge,
            NuisanceRidge=NuisanceRidge,
            nuisance_budget=nuisance_budget,
            groups_and_weights=groups_and_weights,
        )
        result = run_cross_validation(
            api, records, arms, mode="released_human_submission"
        )
        key = lambda r: (r["arm"], r["record_index"])
        old = {key(r): r["score"] for r in scores}
        new = {key(r): r["score"] for r in result["heldout_scores"]}
        if set(old) != set(new):
            raise AssertionError("Refit has different held-out records")
        max_error = max(abs(new[k] - old[k]) for k in old)
        if max_error > 1e-8:
            raise AssertionError(f"Ridge replay score difference: {max_error}")
    print(
        json.dumps(
            {
                "status": "passed",
                "videos": 7,
                "points": 14,
                "action_scene_components": 6,
                "arms": len(ARMS),
                "refit_max_score_error": max_error,
                "scope": "training-video diagnostic",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
