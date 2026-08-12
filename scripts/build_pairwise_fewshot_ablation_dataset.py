#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from build_pairwise_ablation_dataset import (
    ABLATION_CONDITIONS,
    CONSTRUCTION_DISPLAY,
    PAIR_TYPES,
    feature_specs_for_condition,
    load_feature_manifest,
    read_jsonl,
)


DEMO_SPECS = [
    ("positive_vs_form_control", "positive", "form_control", True),
    ("positive_vs_form_control_reversed", "positive", "form_control", False),
    ("meaning_control_vs_unrelated", "meaning_control", "unrelated", True),
    ("meaning_control_vs_unrelated_reversed", "meaning_control", "unrelated", False),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build few-shot calibrated pairwise ablation dataset.")
    parser.add_argument("--dataset", default="/home/s202510009/workspace/sihan/goushi/dataset/construction_dataset_final.jsonl")
    parser.add_argument("--features-xlsx", default="/home/s202510009/workspace/sihan/goushi/dataset/features.xlsx")
    parser.add_argument("--output-dir", default="/home/s202510009/workspace/sihan/goushi/outputs/pairwise_fewshot_ablation_dataset")
    parser.add_argument("--seed", type=int, default=20260526)
    parser.add_argument("--max-feature-id", type=int, default=16383)
    parser.add_argument("--demo-groups-per-construction", type=int, default=4)
    return parser.parse_args()


def complete_groups(dataset: pd.DataFrame) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    required = {"positive", "form_control", "meaning_control", "unrelated"}
    for construction, cdf in dataset.groupby("construction", sort=False):
        groups = []
        for group_id, group in cdf.groupby("group_id", sort=False):
            if required.issubset(set(group["condition"])):
                groups.append(group_id)
        out[construction] = sorted(groups)
    return out


def row_by_condition(group: pd.DataFrame, condition: str) -> pd.Series:
    rows = group[group["condition"].eq(condition)]
    if rows.empty:
        raise ValueError(f"Missing condition {condition} in group {group['group_id'].iloc[0]}")
    return rows.iloc[0]


def build_demo_block(construction_name: str, demo_groups: list[pd.DataFrame]) -> str:
    blocks = [
        f"请根据示例判断哪一句更表达“{construction_name}”的构式意义。注意答案只可能是 1 或 2。"
    ]
    for demo_idx, (demo_group, spec) in enumerate(zip(demo_groups, DEMO_SPECS), start=1):
        _, good_condition, bad_condition, good_first = spec
        good = row_by_condition(demo_group, good_condition)
        bad = row_by_condition(demo_group, bad_condition)
        sentence_1 = good["sentence"] if good_first else bad["sentence"]
        sentence_2 = bad["sentence"] if good_first else good["sentence"]
        answer = "1" if good_first else "2"
        blocks.append(
            f"示例{demo_idx}：\n"
            f"句子1：{sentence_1}\n"
            f"句子2：{sentence_2}\n"
            f"答案：{answer}"
        )
    return "\n\n".join(blocks)


def make_fewshot_prompt(demo_block: str, construction_name: str, sentence_1: str, sentence_2: str) -> str:
    return (
        f"{demo_block}\n\n"
        f"现在判断下面两句话中，哪一句更表达“{construction_name}”的构式意义？\n"
        f"句子1：{sentence_1}\n"
        f"句子2：{sentence_2}\n"
        "请只回答“1”或“2”。\n"
        "答案："
    )


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_rows(dataset: pd.DataFrame, manifest: pd.DataFrame, demo_group_ids: dict[str, list[str]]) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    demo_manifest: list[dict] = []
    for construction, construction_df in dataset.groupby("construction", sort=False):
        construction_name = CONSTRUCTION_DISPLAY.get(construction, construction)
        demo_ids = demo_group_ids[construction]
        demo_groups = [construction_df[construction_df["group_id"].eq(group_id)] for group_id in demo_ids]
        demo_block = build_demo_block(construction_name, demo_groups)
        for demo_group, spec in zip(demo_groups, DEMO_SPECS):
            demo_manifest.append(
                {
                    "construction": construction,
                    "construction_name": construction_name,
                    "group_id": demo_group["group_id"].iloc[0],
                    "demo_spec": spec[0],
                    "good_condition": spec[1],
                    "bad_condition": spec[2],
                    "good_first": spec[3],
                }
            )

        eval_df = construction_df[~construction_df["group_id"].isin(demo_ids)]
        for group_id, group in eval_df.groupby("group_id", sort=False):
            by_condition = {row["condition"]: row for _, row in group.iterrows()}
            if not all(condition in by_condition for _, good, bad in PAIR_TYPES for condition in [good, bad]):
                continue
            for pair_type, good_condition, bad_condition in PAIR_TYPES:
                good = by_condition[good_condition]
                bad = by_condition[bad_condition]
                pair_base_id = f"{construction}__{group_id}__{pair_type}"
                for order_variant, good_first in [("good_first", True), ("good_second", False)]:
                    sentence_1 = good["sentence"] if good_first else bad["sentence"]
                    sentence_2 = bad["sentence"] if good_first else good["sentence"]
                    answer_text = "1" if good_first else "2"
                    incorrect_text = "2" if good_first else "1"
                    prompt = make_fewshot_prompt(demo_block, construction_name, sentence_1, sentence_2)
                    for ablation_condition, description, roles in ABLATION_CONDITIONS:
                        feature_specs = feature_specs_for_condition(manifest, construction, roles)
                        pair_id = f"{pair_base_id}__{order_variant}"
                        rows.append(
                            {
                                "ablation_id": f"pairwise_fewshot_meaning_judgment__{pair_id}__{ablation_condition}",
                                "task_id": "pairwise_fewshot_meaning_judgment",
                                "task_name": "少样本成对构式义判断任务",
                                "construction": construction,
                                "construction_name": construction_name,
                                "pair_base_id": pair_base_id,
                                "pair_id": pair_id,
                                "order_variant": order_variant,
                                "group_id": group_id,
                                "pair_type": pair_type,
                                "good_condition": good_condition,
                                "bad_condition": bad_condition,
                                "sentence_1": sentence_1,
                                "sentence_2": sentence_2,
                                "sentence_1_source_id": good["id"] if good_first else bad["id"],
                                "sentence_2_source_id": bad["id"] if good_first else good["id"],
                                "sentence_1_condition": good_condition if good_first else bad_condition,
                                "sentence_2_condition": bad_condition if good_first else good_condition,
                                "correct_source_id": good["id"],
                                "incorrect_source_id": bad["id"],
                                "correct_condition": good_condition,
                                "incorrect_condition": bad_condition,
                                "domain": good.get("domain", bad.get("domain", "")),
                                "prompt": prompt,
                                "choices_json": json.dumps({"1": sentence_1, "2": sentence_2}, ensure_ascii=False),
                                "answer_key": answer_text,
                                "answer_text": answer_text,
                                "incorrect_key": incorrect_text,
                                "incorrect_text": incorrect_text,
                                "label_source": f"{good_condition} expresses construction meaning more than {bad_condition}",
                                "logit_gap_definition": "logp(answer_text) - logp(incorrect_text); few-shot examples are balanced across answer positions",
                                "ablation_condition": ablation_condition,
                                "ablation_description": description,
                                "ablated_features_json": json.dumps(feature_specs, ensure_ascii=False),
                                "ablated_feature_keys": ";".join(spec["feature_key"] for spec in feature_specs),
                                "n_ablated_features": len(feature_specs),
                            }
                        )
    return rows, demo_manifest


def write_readme(path: Path) -> None:
    path.write_text(
        """# Few-Shot Pairwise Ablation Dataset

This dataset adds four construction-specific demonstrations before each pairwise meaning-judgment query.

The four demonstrations are balanced:
- two answers are `1`
- two answers are `2`
- examples cover positive/form_control and meaning_control/unrelated contrasts

Demo group_ids are excluded from the evaluation rows.
""",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = read_jsonl(args.dataset)
    manifest = load_feature_manifest(args.features_xlsx, args.seed, args.max_feature_id)
    groups = complete_groups(dataset)
    demo_group_ids = {
        construction: group_ids[: args.demo_groups_per_construction]
        for construction, group_ids in groups.items()
    }
    rows, demo_manifest = build_rows(dataset, manifest, demo_group_ids)
    df = pd.DataFrame(rows)

    write_jsonl(out_dir / "pairwise_fewshot_ablation_dataset.jsonl", rows)
    df.to_csv(out_dir / "pairwise_fewshot_ablation_dataset.csv", index=False)
    baseline_rows = [row for row in rows if row["ablation_condition"] == "baseline"]
    write_jsonl(out_dir / "pairwise_fewshot_baseline_dataset.jsonl", baseline_rows)
    pd.DataFrame(baseline_rows).to_csv(out_dir / "pairwise_fewshot_baseline_dataset.csv", index=False)
    pd.DataFrame(demo_manifest).to_csv(out_dir / "fewshot_demo_groups.csv", index=False)
    manifest.to_csv(out_dir / "selected_ablation_features.csv", index=False)
    summary = (
        df.groupby(["construction", "pair_type", "ablation_condition"], dropna=False)
        .size()
        .reset_index(name="n")
    )
    summary.to_csv(out_dir / "dataset_summary.csv", index=False)
    write_readme(out_dir / "README.md")
    print(f"Wrote {len(rows)} rows to {out_dir}")
    print(summary[summary["ablation_condition"].eq("baseline")].to_string(index=False))


if __name__ == "__main__":
    main()
