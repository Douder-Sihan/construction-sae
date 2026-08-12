#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (PROJECT_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import run_matched_random_meaning_ablation as matched
import run_meaning_feature_ablation as base


ALIGNED_CONDITIONS = {
    "constructional_clean": ["positive"],
    "semantic_paraphrase": ["positive", "meaning_control"],
    "form_control": ["positive", "form_control"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Predefined target-active, hypothesis-aligned sensitivity analyses for "
            "the 10-feature matched-random experiment."
        )
    )
    parser.add_argument(
        "--dataset",
        default="/home/s202510009/workspace/sihan/goushi/outputs/usable_meaning_ablation_dataset/meaning_ablation_eval_dataset.csv",
    )
    parser.add_argument(
        "--activation-root",
        default="/home/s202510009/workspace/sihan/goushi/outputs/prompt_sentence_sae_activations_batch16",
    )
    parser.add_argument(
        "--existing-ablation-dir",
        default="/home/s202510009/workspace/sihan/goushi/outputs/meaning_feature_ablation",
    )
    parser.add_argument(
        "--matched-random-dir",
        default="/home/s202510009/workspace/sihan/goushi/outputs/meaning_prompt_matched_random_ablation_batch16",
    )
    parser.add_argument(
        "--output-dir",
        default="/home/s202510009/workspace/sihan/goushi/outputs/meaning_matched_random_sensitivity_batch16",
    )
    parser.add_argument("--n-random", type=int, default=10)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260813)
    return parser.parse_args()


def add_fdr(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for metric in ["accuracy", "logit_gap"]:
        p_col = f"target_minus_random_{metric}_p_two_sided"
        frame[f"target_minus_random_{metric}_q_bh"] = matched.benjamini_hochberg(
            frame[p_col]
        )
    return frame


def empirical_rank(
    target: pd.DataFrame,
    random: pd.DataFrame,
    meta: pd.DataFrame,
    random_names: list[str],
    metric: str,
) -> tuple[dict[str, float], pd.DataFrame]:
    baseline_col = f"baseline_{metric}"
    target_part = target[["source_id", metric, baseline_col]].copy()
    target_part["drop"] = (
        target_part[baseline_col].astype(float) - target_part[metric].astype(float)
    )
    target_part = target_part.merge(
        meta[["source_id", "group_id"]], on="source_id", how="left"
    )
    target_mean = float(target_part.groupby("group_id")["drop"].mean().mean())

    random_part = random[["source_id", "ablation", metric, baseline_col]].copy()
    random_part["drop"] = (
        random_part[baseline_col].astype(float) - random_part[metric].astype(float)
    )
    random_part = random_part.merge(
        meta[["source_id", "group_id"]], on="source_id", how="left"
    )
    random_means = (
        random_part.groupby(["group_id", "ablation"])["drop"]
        .mean()
        .groupby("ablation")
        .mean()
        .reindex(random_names)
    )
    if random_means.isna().any():
        missing = random_means[random_means.isna()].index.tolist()
        raise ValueError(f"Missing random predictions for {missing}")

    values = random_means.to_numpy(float)
    summary = {
        f"target_drop_{metric}_rank_among_11": int(1 + np.sum(values > target_mean)),
        f"random_below_target_{metric}": int(np.sum(values < target_mean)),
        f"empirical_one_sided_p_{metric}": float(
            (1 + np.sum(values >= target_mean)) / (len(values) + 1)
        ),
    }
    detail = random_means.rename("random_drop").reset_index()
    detail["metric"] = metric
    detail["target_drop"] = target_mean
    detail["target_minus_this_random"] = target_mean - detail["random_drop"]
    return summary, detail


def subset_rows(
    construction: str,
    feature_type: str,
    dataset: pd.DataFrame,
    layer_matrices: dict[int, np.ndarray],
) -> set[str]:
    spec = base.SELECTED_FEATURES[construction][feature_type]
    mask = (
        (dataset["construction"].astype(str).to_numpy() == construction)
        & dataset["source_condition"].isin(ALIGNED_CONDITIONS[feature_type]).to_numpy()
        & (layer_matrices[int(spec["layer"])][:, int(spec["feature"])] > 0)
    )
    return set(dataset.loc[mask, "source_id"].astype(str))


def contrast(
    target: pd.DataFrame,
    random: pd.DataFrame,
    meta: pd.DataFrame,
    random_names: list[str],
    rng: np.random.Generator,
    args: argparse.Namespace,
    labels: dict,
) -> tuple[dict, list[pd.DataFrame]]:
    row = dict(labels)
    detail_frames = []
    for metric in ["accuracy", "logit_gap"]:
        row.update(
            matched.bootstrap_cluster_contrast(
                target,
                random,
                meta,
                random_names,
                rng,
                args.bootstrap_samples,
                metric,
            )
        )
        rank, detail = empirical_rank(
            target, random, meta, random_names, metric
        )
        row.update(rank)
        for key, value in labels.items():
            detail[key] = value
        detail_frames.append(detail)
    return row, detail_frames


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = pd.read_csv(args.dataset)
    dataset["source_id"] = dataset["source_id"].astype(str)
    # Prefix construction so pooled resampling never merges identically named groups.
    dataset["group_id"] = (
        dataset["construction"].astype(str) + "::" + dataset["group_id"].astype(str)
    )
    meta = dataset[["source_id", "group_id", "construction", "source_condition"]]
    existing = pd.read_csv(
        Path(args.existing_ablation_dir) / "ablation_predictions.csv"
    )
    random = pd.read_csv(
        Path(args.matched_random_dir) / "matched_random_predictions.csv"
    )
    for frame in (existing, random):
        frame["source_id"] = frame["source_id"].astype(str)
    baseline = existing[existing["ablation"] == "baseline"][
        ["source_id", "accuracy", "logit_gap"]
    ].rename(
        columns={"accuracy": "baseline_accuracy", "logit_gap": "baseline_logit_gap"}
    )
    if "baseline_accuracy" not in existing.columns:
        existing = existing.merge(baseline, on="source_id", how="left")
    random = random.merge(baseline, on="source_id", how="left")

    layers = sorted(matched.selected_by_layer())
    layer_matrices = {
        layer: matched.load_eval_layer_matrix(
            Path(args.activation_root), layer, dataset["source_id"].tolist()
        )
        for layer in layers
    }
    rng = np.random.default_rng(args.seed)

    rows = []
    rank_details = []
    pooled_parts: dict[str, dict[str, list[pd.DataFrame]]] = {
        feature_type: {"target": [], "random": []}
        for feature_type in matched.FEATURE_TYPES
    }
    for construction, construction_spec in base.SELECTED_FEATURES.items():
        for feature_type in matched.FEATURE_TYPES:
            ids = subset_rows(
                construction, feature_type, dataset, layer_matrices
            )
            random_names = [
                f"matched_random_{feature_type}_r{replicate:02d}"
                for replicate in range(1, args.n_random + 1)
            ]
            target = existing[
                (existing["construction"] == construction)
                & (existing["ablation"] == feature_type)
                & existing["source_id"].isin(ids)
            ].copy()
            random_sub = random[
                (random["construction"] == construction)
                & random["ablation"].isin(random_names)
                & random["source_id"].isin(ids)
            ].copy()
            spec = construction_spec[feature_type]
            labels = {
                "construction": construction,
                "construction_name": construction_spec["construction_name"],
                "feature_type": feature_type,
                "target_layer": int(spec["layer"]),
                "target_feature": int(spec["feature"]),
                "subset": "target_active_and_hypothesis_aligned",
                "aligned_conditions": "+".join(ALIGNED_CONDITIONS[feature_type]),
                "n_random": args.n_random,
            }
            row, details = contrast(
                target, random_sub, meta, random_names, rng, args, labels
            )
            rows.append(row)
            rank_details.extend(details)
            pooled_parts[feature_type]["target"].append(target)
            pooled_parts[feature_type]["random"].append(random_sub)

    by_feature = add_fdr(pd.DataFrame(rows))
    by_feature.to_csv(out_dir / "aligned_target_active_by_feature.csv", index=False)
    pd.concat(rank_details, ignore_index=True).to_csv(
        out_dir / "aligned_target_active_random_rank_details.csv", index=False
    )

    pooled_rows = []
    pooled_rank_details = []
    for feature_type, parts in pooled_parts.items():
        random_names = [
            f"matched_random_{feature_type}_r{replicate:02d}"
            for replicate in range(1, args.n_random + 1)
        ]
        labels = {
            "construction": "pooled_three_constructions",
            "construction_name": "Pooled three constructions",
            "feature_type": feature_type,
            "subset": "target_active_and_hypothesis_aligned",
            "aligned_conditions": "+".join(ALIGNED_CONDITIONS[feature_type]),
            "n_random": args.n_random,
        }
        row, details = contrast(
            pd.concat(parts["target"], ignore_index=True),
            pd.concat(parts["random"], ignore_index=True),
            meta,
            random_names,
            rng,
            args,
            labels,
        )
        pooled_rows.append(row)
        pooled_rank_details.extend(details)
    add_fdr(pd.DataFrame(pooled_rows)).to_csv(
        out_dir / "aligned_target_active_pooled_by_type.csv", index=False
    )
    pd.concat(pooled_rank_details, ignore_index=True).to_csv(
        out_dir / "aligned_target_active_pooled_random_rank_details.csv", index=False
    )

    config = {
        "analysis_status": "predefined_sensitivity_analysis",
        "activation_definition": "target feature max activation > 0 within sentence tokens of the exact task prompt",
        "aligned_conditions": ALIGNED_CONDITIONS,
        "bootstrap_unit": "paired semantic group, prefixed by construction for pooled analyses",
        "bootstrap_samples": args.bootstrap_samples,
        "random_controls_per_target": args.n_random,
        "primary_all_sample_results_unchanged": True,
        "seed": args.seed,
    }
    pd.Series(config).to_json(out_dir / "analysis_config.json", indent=2)
    print(by_feature.to_string(index=False))


if __name__ == "__main__":
    main()
