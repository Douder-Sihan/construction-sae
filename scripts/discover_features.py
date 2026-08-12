#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Discover construction-selective SAE features.")
    parser.add_argument("--activation-dir", default="/home/s202510009/workspace/sihan/goushi/outputs/sae_activations")
    parser.add_argument("--output-dir", default="/home/s202510009/workspace/sihan/goushi/outputs/feature_discovery")
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-examples", type=int, default=8)
    parser.add_argument("--positive-condition", default="positive")
    parser.add_argument(
        "--condition-order",
        nargs="+",
        default=["positive", "form_control", "meaning_control", "unrelated"],
        help="Condition columns to summarize in the discovery table.",
    )
    return parser.parse_args()


def cohen_d(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    pos_var = pos.var(axis=0, ddof=1) if len(pos) > 1 else np.zeros(pos.shape[1])
    neg_var = neg.var(axis=0, ddof=1) if len(neg) > 1 else np.zeros(neg.shape[1])
    pooled = np.sqrt(((len(pos) - 1) * pos_var + (len(neg) - 1) * neg_var) / max(len(pos) + len(neg) - 2, 1))
    return (pos.mean(axis=0) - neg.mean(axis=0)) / (pooled + 1e-8)


def safe_auc(y: np.ndarray, scores: np.ndarray) -> np.ndarray:
    aucs = np.full(scores.shape[1], np.nan, dtype=np.float32)
    if len(np.unique(y)) < 2:
        return aucs
    for j in range(scores.shape[1]):
        try:
            aucs[j] = roc_auc_score(y, scores[:, j])
        except ValueError:
            pass
    return aucs


def top_example_rows(
    X: np.ndarray,
    metadata: pd.DataFrame,
    feature: int,
    target_construction: str,
    candidate_idx: np.ndarray,
    top_examples: int,
) -> list[dict]:
    if candidate_idx.size == 0:
        return []
    scores = X[candidate_idx, feature]
    ordered = candidate_idx[np.argsort(-scores, kind="stable")[:top_examples]]
    rows = []
    for rank, idx in enumerate(ordered, start=1):
        sample = metadata.iloc[int(idx)]
        rows.append(
            {
                "target_construction": target_construction,
                "sample_construction": sample.get("construction", ""),
                "feature": int(feature),
                "rank": rank,
                "activation": float(X[int(idx), feature]),
                "id": sample.get("id", ""),
                "condition": sample.get("condition", ""),
                "subtype": sample.get("subtype", ""),
                "domain": sample.get("domain", ""),
                "sentence": sample.get("sentence", ""),
                "target_span": sample.get("target_span", ""),
            }
        )
    return rows


def discover_for_layer(
    layer_dir: Path,
    metadata: pd.DataFrame,
    out_dir: Path,
    top_k: int,
    top_examples: int,
    positive_condition: str,
    condition_order: list[str],
) -> None:
    layer = layer_dir.name
    data = np.load(layer_dir / "feature_matrix.npz", allow_pickle=True)
    X = data["features"].astype("float32")
    if len(metadata) != X.shape[0]:
        raise ValueError(f"Metadata rows ({len(metadata)}) do not match feature rows ({X.shape[0]}) for {layer}")

    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    within_target_example_rows = []
    global_example_rows = []
    constructions = sorted(metadata["construction"].dropna().unique())
    all_idx = np.arange(len(metadata))

    for construction in constructions:
        same_construction = metadata["construction"].eq(construction).to_numpy()
        positive = same_construction & metadata["condition"].eq(positive_condition).to_numpy()
        controls = same_construction & ~metadata["condition"].eq(positive_condition).to_numpy()
        if positive.sum() == 0 or controls.sum() == 0:
            continue

        pos_X = X[positive]
        ctrl_X = X[controls]
        y = np.concatenate([np.ones(len(pos_X)), np.zeros(len(ctrl_X))])
        scores = np.vstack([pos_X, ctrl_X])
        pos_mean = pos_X.mean(axis=0)
        ctrl_mean = ctrl_X.mean(axis=0)
        diff = pos_mean - ctrl_mean
        effect = cohen_d(pos_X, ctrl_X)
        auc = safe_auc(y, scores)
        pos_rate = (pos_X > 0).mean(axis=0)
        ctrl_rate = (ctrl_X > 0).mean(axis=0)
        _, p_value = stats.ttest_ind(pos_X, ctrl_X, axis=0, equal_var=False, nan_policy="omit")
        p_value = np.nan_to_num(p_value, nan=1.0)
        condition_means = {}
        condition_counts = {}
        for condition in condition_order:
            condition_mask = same_construction & metadata["condition"].eq(condition).to_numpy()
            condition_counts[condition] = int(condition_mask.sum())
            if condition_mask.sum() == 0:
                condition_means[condition] = np.full(X.shape[1], np.nan, dtype=np.float32)
            else:
                condition_means[condition] = X[condition_mask].mean(axis=0)

        order = np.lexsort((-auc, -effect, -diff))[::-1]
        # lexsort is awkward with NaNs; use a direct score for the final ranking.
        ranking_score = diff * np.maximum(effect, 0) * np.nan_to_num(auc - 0.5, nan=0)
        order = np.argsort(-ranking_score)[:top_k]

        for feature in order:
            row = {
                "layer": layer,
                "construction": construction,
                "feature": int(feature),
                "ranking_score": float(ranking_score[feature]),
                "pos_mean": float(pos_mean[feature]),
                "control_mean": float(ctrl_mean[feature]),
                "mean_diff": float(diff[feature]),
                "cohen_d": float(effect[feature]),
                "auc": float(auc[feature]) if not np.isnan(auc[feature]) else "",
                "pos_activation_rate": float(pos_rate[feature]),
                "control_activation_rate": float(ctrl_rate[feature]),
                "welch_p": float(p_value[feature]),
                "n_positive": int(positive.sum()),
                "n_control": int(controls.sum()),
            }
            for condition in condition_order:
                mean_value = condition_means[condition][feature]
                row[f"mean_{condition}"] = float(mean_value) if not np.isnan(mean_value) else ""
                row[f"n_{condition}"] = condition_counts[condition]
            all_rows.append(row)

            target_idx = np.flatnonzero(same_construction)
            within_target_example_rows.extend(
                top_example_rows(X, metadata, int(feature), construction, target_idx, top_examples)
            )
            global_example_rows.extend(
                top_example_rows(X, metadata, int(feature), construction, all_idx, top_examples)
            )

    discovery = pd.DataFrame(all_rows)
    discovery.to_csv(out_dir / f"{layer}_feature_discovery.csv", index=False)
    pd.DataFrame(within_target_example_rows).to_csv(
        out_dir / f"{layer}_top_examples_within_target.csv", index=False
    )
    pd.DataFrame(global_example_rows).to_csv(
        out_dir / f"{layer}_top_examples_global.csv", index=False
    )

    old_jsonl = out_dir / f"{layer}_top_examples.jsonl"
    if old_jsonl.exists():
        old_jsonl.unlink()


def main() -> None:
    args = parse_args()
    activation_dir = Path(args.activation_dir)
    out_dir = Path(args.output_dir)
    metadata = pd.read_csv(activation_dir / "metadata.csv")
    layer_dirs = sorted(p for p in activation_dir.glob("layer_*") if (p / "feature_matrix.npz").exists())
    if not layer_dirs:
        raise FileNotFoundError(f"No layer_*/feature_matrix.npz files found under {activation_dir}")
    for layer_dir in layer_dirs:
        discover_for_layer(
            layer_dir,
            metadata,
            out_dir,
            args.top_k,
            args.top_examples,
            args.positive_condition,
            args.condition_order,
        )


if __name__ == "__main__":
    main()
