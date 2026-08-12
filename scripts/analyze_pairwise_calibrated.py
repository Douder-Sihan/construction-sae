#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate pairwise good_first/good_second results to cancel position bias.")
    parser.add_argument("--logit-gap-csv", default="/home/s202510009/workspace/sihan/goushi/outputs/pairwise_baseline_eval/baseline_logit_gap.csv")
    parser.add_argument("--output-dir", default="/home/s202510009/workspace/sihan/goushi/outputs/pairwise_baseline_eval")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.logit_gap_csv)
    required = {"pair_base_id", "order_variant", "logit_gap"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{args.logit_gap_csv} is missing columns: {sorted(missing)}")

    index_cols = [
        "task_id",
        "construction",
        "construction_name",
        "pair_base_id",
        "group_id",
        "pair_type",
        "correct_condition",
        "incorrect_condition",
        "ablation_condition",
    ]
    keep_cols = [col for col in index_cols if col in df.columns]
    pivot = df.pivot_table(
        index=keep_cols,
        columns="order_variant",
        values="logit_gap",
        aggfunc="first",
    ).reset_index()
    if "good_first" not in pivot.columns or "good_second" not in pivot.columns:
        raise ValueError("Need both order_variant=good_first and good_second")
    pivot["order_calibrated_gap"] = (pivot["good_first"] + pivot["good_second"]) / 2.0
    pivot["order_calibrated_accuracy"] = pivot["order_calibrated_gap"] > 0
    pivot = pivot.rename(columns={"good_first": "gap_good_first", "good_second": "gap_good_second"})
    pivot.to_csv(out_dir / "baseline_order_calibrated_pairs.csv", index=False)

    summary_cols = [col for col in ["task_id", "construction", "pair_type", "correct_condition", "incorrect_condition"] if col in pivot.columns]
    summary = (
        pivot.groupby(summary_cols, dropna=False)
        .agg(
            n=("order_calibrated_accuracy", "size"),
            accuracy=("order_calibrated_accuracy", "mean"),
            mean_order_calibrated_gap=("order_calibrated_gap", "mean"),
            median_order_calibrated_gap=("order_calibrated_gap", "median"),
            mean_gap_good_first=("gap_good_first", "mean"),
            mean_gap_good_second=("gap_good_second", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(out_dir / "baseline_order_calibrated_summary.csv", index=False)
    overall = (
        pivot.groupby(["task_id"], dropna=False)
        .agg(
            n=("order_calibrated_accuracy", "size"),
            accuracy=("order_calibrated_accuracy", "mean"),
            mean_order_calibrated_gap=("order_calibrated_gap", "mean"),
        )
        .reset_index()
    )
    overall.to_csv(out_dir / "baseline_order_calibrated_overall.csv", index=False)
    print(overall.to_string(index=False))


if __name__ == "__main__":
    main()
