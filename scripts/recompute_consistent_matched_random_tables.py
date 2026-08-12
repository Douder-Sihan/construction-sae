#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import socket
from pathlib import Path

import numpy as np
import pandas as pd


MEANING_TYPES = [
    ("constructional_clean", "constructional_clean"),
    ("semantic_paraphrase", "semantic_paraphrase"),
    ("clean_plus_semantic", "clean_plus_semantic"),
]
FORM_TYPES = [
    ("constructional_clean", "constructional_clean"),
    ("form_control", "form_control"),
    ("clean_plus_form", "clean_plus_form"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recompute target and K=10 random table rows using the legacy estimand."
    )
    parser.add_argument(
        "--root", default="/home/s202510009/workspace/sihan/goushi"
    )
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    parser.add_argument("--n-random", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260815)
    parser.add_argument("--allow-non-compute2", action="store_true")
    return parser.parse_args()


def percentile(values: np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def analyze_cell(
    target: pd.DataFrame,
    random: pd.DataFrame,
    metadata: pd.DataFrame,
    random_names: list[str],
    rng: np.random.Generator,
    n_bootstrap: int,
    metric: str,
) -> dict[str, float]:
    baseline_col = f"baseline_{metric}"
    target_values = target[["source_id", metric, baseline_col]].copy()
    target_values["target_delta"] = (
        target_values[metric].astype(float) - target_values[baseline_col].astype(float)
    )
    random_values = random[["source_id", "ablation", metric]].pivot(
        index="source_id", columns="ablation", values=metric
    )
    random_values = random_values.reindex(columns=random_names)
    merged = target_values.merge(
        random_values, left_on="source_id", right_index=True, how="inner"
    ).merge(metadata[["source_id", "group_id"]], on="source_id", how="left")
    if merged[random_names].isna().any().any() or merged["group_id"].isna().any():
        raise ValueError("Missing random predictions or group ids")
    random_delta = (
        merged[random_names].to_numpy(float)
        - merged[baseline_col].to_numpy(float)[:, None]
    )
    target_delta = merged["target_delta"].to_numpy(float)

    group_to_rows = {
        str(group_id): rows.index.to_numpy()
        for group_id, rows in merged.groupby(merged["group_id"].astype(str), sort=False)
    }
    groups = np.asarray(sorted(group_to_rows))
    target_boot = np.empty(n_bootstrap, dtype=float)
    random_boot = np.empty(n_bootstrap, dtype=float)
    contrast_boot = np.empty(n_bootstrap, dtype=float)
    for index in range(n_bootstrap):
        sampled_groups = rng.choice(groups, size=len(groups), replace=True)
        sampled_rows = np.concatenate(
            [group_to_rows[str(group_id)] for group_id in sampled_groups]
        )
        sampled_random = rng.integers(0, len(random_names), size=len(random_names))
        target_boot[index] = target_delta[sampled_rows].mean()
        random_boot[index] = random_delta[np.ix_(sampled_rows, sampled_random)].mean()
        contrast_boot[index] = target_boot[index] - random_boot[index]

    target_ci = percentile(target_boot)
    random_ci = percentile(random_boot)
    contrast_ci = percentile(contrast_boot)
    p_two_sided = min(
        1.0,
        2.0
        * min(
            (float((contrast_boot <= 0).sum()) + 1.0) / (n_bootstrap + 1.0),
            (float((contrast_boot >= 0).sum()) + 1.0) / (n_bootstrap + 1.0),
        ),
    )
    return {
        "n_rows": int(len(merged)),
        "n_groups": int(len(groups)),
        f"target_delta_{metric}": float(target_delta.mean()),
        f"target_delta_{metric}_ci_low": target_ci[0],
        f"target_delta_{metric}_ci_high": target_ci[1],
        f"random_delta_{metric}": float(random_delta.mean()),
        f"random_delta_{metric}_ci_low": random_ci[0],
        f"random_delta_{metric}_ci_high": random_ci[1],
        f"target_minus_random_{metric}": float(
            target_delta.mean() - random_delta.mean()
        ),
        f"target_minus_random_{metric}_ci_low": contrast_ci[0],
        f"target_minus_random_{metric}_ci_high": contrast_ci[1],
        f"target_minus_random_{metric}_p_two_sided": p_two_sided,
    }


def analyze_task(
    task: str,
    target_path: Path,
    metadata: pd.DataFrame,
    single_random_path: Path,
    combined_random_path: Path,
    ablation_types: list[tuple[str, str]],
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> pd.DataFrame:
    target_all = pd.read_csv(target_path)
    single_random = pd.read_csv(single_random_path)
    combined_random = pd.read_csv(combined_random_path)
    id_col = "source_id" if task == "meaning" else "pair_id"
    for frame in (target_all, single_random, combined_random):
        frame["source_id"] = frame[id_col].astype(str)
    metadata = metadata.copy()
    metadata["source_id"] = metadata[id_col].astype(str)

    rows = []
    for construction in ["ba_np_v_le", "lian_x_dou_ye_y", "yue_x_yue_y"]:
        for target_name, label in ablation_types:
            if target_name in {"clean_plus_semantic", "clean_plus_form"}:
                random_all = combined_random
                random_base = f"matched_random_{target_name}"
            else:
                random_all = single_random
                random_base = f"matched_random_{target_name}"
            random_names = [
                f"{random_base}_r{replicate:02d}"
                for replicate in range(1, args.n_random + 1)
            ]
            target = target_all[
                (target_all["construction"] == construction)
                & (target_all["ablation"] == target_name)
            ].copy()
            random = random_all[
                (random_all["construction"] == construction)
                & random_all["ablation"].isin(random_names)
            ].copy()
            row = {
                "task": task,
                "construction": construction,
                "ablation": label,
                "delta_definition": "ablated_minus_baseline",
                "point_estimand": "sentence_or_pair_mean",
                "bootstrap_unit": "paired_semantic_set",
                "n_random": args.n_random,
            }
            for metric in ["accuracy", "logit_gap"]:
                row.update(
                    analyze_cell(
                        target,
                        random,
                        metadata,
                        random_names,
                        rng,
                        args.n_bootstrap,
                        metric,
                    )
                )
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    if not args.allow_non_compute2 and socket.gethostname() != "compute2":
        raise RuntimeError(f"Must run on compute2; current host is {socket.gethostname()}")
    root = Path(args.root)
    outputs = root / "outputs"
    rng = np.random.default_rng(args.seed)

    meaning_meta = pd.read_csv(
        outputs
        / "usable_meaning_ablation_dataset"
        / "meaning_ablation_eval_dataset.csv"
    )[["source_id", "group_id", "construction"]]
    meaning = analyze_task(
        "meaning",
        outputs / "meaning_feature_ablation" / "ablation_predictions.csv",
        meaning_meta,
        outputs
        / "meaning_prompt_matched_random_ablation_batch16"
        / "matched_random_predictions.csv",
        outputs
        / "meaning_matched_random_combined_batch16"
        / "matched_random_pair_predictions.csv",
        MEANING_TYPES,
        args,
        rng,
    )

    form_meta = pd.read_csv(
        outputs / "form_pairwise_feature_ablation" / "form_pairwise_eval_dataset.csv"
    )[["pair_id", "group_id", "construction"]]
    form_random_path = (
        outputs / "form_matched_random_ablation_batch16" / "matched_random_predictions.csv"
    )
    form_result = analyze_task(
        "form",
        outputs / "form_pairwise_feature_ablation" / "ablation_predictions.csv",
        form_meta,
        form_random_path,
        form_random_path,
        FORM_TYPES,
        args,
        rng,
    )

    out_dir = outputs / "consistent_matched_random_table_rows"
    out_dir.mkdir(parents=True, exist_ok=True)
    meaning.to_csv(out_dir / "meaning_rows.csv", index=False)
    form_result.to_csv(out_dir / "form_rows.csv", index=False)
    pd.concat([meaning, form_result], ignore_index=True).to_csv(
        out_dir / "all_rows.csv", index=False
    )
    config = {
        **vars(args),
        "hostname": socket.gethostname(),
        "delta_definition": "ablated - baseline (matches the original paper tables)",
        "point_estimand": "mean across sentences for meaning; mean across pairs for form",
        "bootstrap": "resample paired semantic sets and K random controls with replacement",
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(meaning.to_string(index=False))
    print(form_result.to_string(index=False))
    print(f"Wrote consistent rows to {out_dir}")


if __name__ == "__main__":
    main()
