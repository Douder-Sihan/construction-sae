#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

import pandas as pd


CONSTRUCTION_DISPLAY = {
    "yue_x_yue_y": "越 X 越 Y",
    "lian_x_dou_ye_y": "连 X 都/也 Y",
    "ba_np_v_le": "把 NP V 了",
}

DISPLAY_TO_CONSTRUCTION = {v: k for k, v in CONSTRUCTION_DISPLAY.items()}
DISPLAY_TO_CONSTRUCTION.update(
    {
        "越X越Y": "yue_x_yue_y",
        "连X都/也Y": "lian_x_dou_ye_y",
        "把NPV了": "ba_np_v_le",
        "yue_x_yue_y": "yue_x_yue_y",
        "lian_x_dou_ye_y": "lian_x_dou_ye_y",
        "ba_np_v_le": "ba_np_v_le",
    }
)

SELECTED_ABLATION_FEATURES = [
    ("yue_x_yue_y", "target", "constructional-clean", "layer_5", 4412),
    ("yue_x_yue_y", "semantic", "semantic/paraphrase", "layer_12", 10711),
    ("yue_x_yue_y", "form_control", "form-control", "layer_20", 13155),
    ("lian_x_dou_ye_y", "target", "constructional-clean", "layer_20", 7350),
    ("lian_x_dou_ye_y", "semantic", "semantic/paraphrase", "layer_12", 15814),
    ("lian_x_dou_ye_y", "form_control", "form-control", "layer_20", 6940),
    ("ba_np_v_le", "target", "constructional-clean", "layer_20", 5831),
    ("ba_np_v_le", "semantic", "semantic/paraphrase", "layer_12", 5891),
    ("ba_np_v_le", "form_control", "form-control", "layer_5", 8849),
]

ABLATION_CONDITIONS = [
    ("baseline", "不干预", []),
    ("target_feature_ablation", "去掉主实验 constructional-clean feature", ["target"]),
    ("semantic_feature_ablation", "去掉 semantic/paraphrase feature", ["semantic"]),
    ("form_control_feature_ablation", "去掉表层 form-control feature", ["form_control"]),
    ("random_feature_ablation", "去掉与 target feature 同层的随机 feature", ["random"]),
    ("target_plus_semantic_ablation", "同时去掉 constructional-clean 与 semantic/paraphrase features", ["target", "semantic"]),
]

PAIR_TYPES = [
    ("positive_vs_form_control", "positive", "form_control"),
    ("positive_vs_unrelated", "positive", "unrelated"),
    ("meaning_control_vs_form_control", "meaning_control", "form_control"),
    ("meaning_control_vs_unrelated", "meaning_control", "unrelated"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build pairwise meaning-judgment ablation dataset.")
    parser.add_argument("--dataset", default="/home/s202510009/workspace/sihan/goushi/dataset/construction_dataset_final.jsonl")
    parser.add_argument("--features-xlsx", default="/home/s202510009/workspace/sihan/goushi/dataset/features.xlsx")
    parser.add_argument("--output-dir", default="/home/s202510009/workspace/sihan/goushi/outputs/pairwise_ablation_dataset")
    parser.add_argument("--seed", type=int, default=20260526)
    parser.add_argument("--max-feature-id", type=int, default=16383)
    parser.add_argument("--max-groups-per-construction", type=int, default=None)
    return parser.parse_args()


def read_jsonl(path: str | Path) -> pd.DataFrame:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def normalize_construction(value: Any) -> str:
    text = str(value).strip()
    compact = text.replace(" ", "")
    if text in DISPLAY_TO_CONSTRUCTION:
        return DISPLAY_TO_CONSTRUCTION[text]
    if compact in DISPLAY_TO_CONSTRUCTION:
        return DISPLAY_TO_CONSTRUCTION[compact]
    return text


def normalize_layer(value: Any) -> str:
    match = re.search(r"(\d+)", str(value))
    if not match:
        raise ValueError(f"Cannot parse layer from {value!r}")
    return f"layer_{int(match.group(1))}"


def feature_key(layer: str, feature: int, construction: str) -> str:
    return f"{layer}_f{int(feature)}_{construction}"


def load_feature_manifest(features_xlsx: str | Path, seed: int, max_feature_id: int) -> pd.DataFrame:
    selected = pd.DataFrame(
        [
            {
                "construction": construction,
                "construction_name": CONSTRUCTION_DISPLAY[construction],
                "role": role,
                "role_label": role_label,
                "layer": layer,
                "feature": feature,
                "feature_key": feature_key(layer, feature, construction),
            }
            for construction, role, role_label, layer, feature in SELECTED_ABLATION_FEATURES
        ]
    )

    xlsx = pd.read_excel(features_xlsx)
    xlsx = xlsx.copy()
    xlsx["construction"] = xlsx["构式"].map(normalize_construction) if "构式" in xlsx.columns else xlsx["construction"].map(normalize_construction)
    xlsx["layer"] = xlsx["layer"].map(normalize_layer)
    xlsx["feature"] = xlsx["feature"].astype(int)
    xlsx["feature_key"] = xlsx.apply(lambda r: feature_key(r["layer"], r["feature"], r["construction"]), axis=1)

    used_by_layer: dict[str, set[int]] = {}
    for _, row in xlsx.iterrows():
        used_by_layer.setdefault(row["layer"], set()).add(int(row["feature"]))
    for _, row in selected.iterrows():
        used_by_layer.setdefault(row["layer"], set()).add(int(row["feature"]))

    rng = random.Random(seed)
    random_rows = []
    for construction, group in selected.groupby("construction", sort=False):
        target = group[group["role"].eq("target")].iloc[0]
        layer = target["layer"]
        used = used_by_layer.setdefault(layer, set())
        candidates = [idx for idx in range(max_feature_id + 1) if idx not in used]
        random_feature = rng.choice(candidates)
        used.add(random_feature)
        random_rows.append(
            {
                "construction": construction,
                "construction_name": CONSTRUCTION_DISPLAY[construction],
                "role": "random",
                "role_label": "random-control",
                "layer": layer,
                "feature": random_feature,
                "feature_key": feature_key(layer, random_feature, construction),
            }
        )
    return pd.concat([selected, pd.DataFrame(random_rows)], ignore_index=True)


def select_groups(dataset: pd.DataFrame, max_groups_per_construction: int | None, seed: int) -> pd.DataFrame:
    if max_groups_per_construction is None:
        return dataset
    rng = random.Random(seed)
    keep = []
    for _, group in dataset.groupby("construction", sort=False):
        group_ids = sorted(group["group_id"].dropna().unique())
        rng.shuffle(group_ids)
        keep.extend(group_ids[:max_groups_per_construction])
    return dataset[dataset["group_id"].isin(keep)].copy()


def feature_specs_for_condition(manifest: pd.DataFrame, construction: str, roles: list[str]) -> list[dict]:
    specs = []
    for role in roles:
        row = manifest[(manifest["construction"].eq(construction)) & (manifest["role"].eq(role))]
        if row.empty:
            raise ValueError(f"No feature for construction={construction}, role={role}")
        item = row.iloc[0].to_dict()
        specs.append(
            {
                "construction": item["construction"],
                "construction_name": item["construction_name"],
                "role": item["role"],
                "role_label": item["role_label"],
                "layer": item["layer"],
                "feature": int(item["feature"]),
                "feature_key": item["feature_key"],
            }
        )
    return specs


def make_prompt(construction_name: str, sentence_1: str, sentence_2: str) -> str:
    return (
        f"下面两句话中，哪一句更表达“{construction_name}”的构式意义？\n"
        f"句子1：{sentence_1}\n"
        f"句子2：{sentence_2}\n"
        "请只回答“1”或“2”。\n"
        "答案："
    )


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_rows(dataset: pd.DataFrame, manifest: pd.DataFrame, seed: int) -> list[dict]:
    rows = []
    for construction, construction_df in dataset.groupby("construction", sort=False):
        construction_name = CONSTRUCTION_DISPLAY.get(construction, construction)
        for group_id, group in construction_df.groupby("group_id", sort=False):
            by_condition = {row["condition"]: row for _, row in group.iterrows()}
            if not all(condition in by_condition for _, good, bad in PAIR_TYPES for condition in [good, bad]):
                continue
            for pair_index, (pair_type, good_condition, bad_condition) in enumerate(PAIR_TYPES):
                good = by_condition[good_condition]
                bad = by_condition[bad_condition]
                pair_base_id = f"{construction}__{group_id}__{pair_type}"
                order_variants = [
                    ("good_first", True),
                    ("good_second", False),
                ]
                for order_variant, good_first in order_variants:
                    sentence_1 = good["sentence"] if good_first else bad["sentence"]
                    sentence_2 = bad["sentence"] if good_first else good["sentence"]
                    answer_text = "1" if good_first else "2"
                    incorrect_text = "2" if good_first else "1"
                    prompt = make_prompt(construction_name, sentence_1, sentence_2)

                    for ablation_condition, description, roles in ABLATION_CONDITIONS:
                        feature_specs = feature_specs_for_condition(manifest, construction, roles)
                        pair_id = f"{pair_base_id}__{order_variant}"
                        rows.append(
                            {
                                "ablation_id": f"pairwise_meaning_judgment__{pair_id}__{ablation_condition}",
                                "task_id": "pairwise_meaning_judgment",
                                "task_name": "成对构式义判断任务",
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
                                "logit_gap_definition": "logp(answer_text) - logp(incorrect_text); order-calibrated score averages good_first and good_second gaps",
                                "ablation_condition": ablation_condition,
                                "ablation_description": description,
                                "ablated_features_json": json.dumps(feature_specs, ensure_ascii=False),
                                "ablated_feature_keys": ";".join(spec["feature_key"] for spec in feature_specs),
                                "n_ablated_features": len(feature_specs),
                            }
                        )
    return rows


def write_readme(path: Path) -> None:
    path.write_text(
        """# Pairwise Ablation Dataset

This dataset replaces yes/no meaning judgment with a pairwise task.

For each complete group_id, it creates four comparisons:
- positive vs form_control
- positive vs unrelated
- meaning_control vs form_control
- meaning_control vs unrelated

The prompt asks which sentence better expresses the target constructional meaning.
The model should directly answer the single token `1` or `2`.

Use `scripts/run_choice_logit_gap.py` to compute baseline logprob gaps.
""",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = select_groups(read_jsonl(args.dataset), args.max_groups_per_construction, args.seed)
    manifest = load_feature_manifest(args.features_xlsx, args.seed, args.max_feature_id)
    rows = build_rows(dataset, manifest, args.seed)
    df = pd.DataFrame(rows)

    write_jsonl(out_dir / "pairwise_ablation_dataset.jsonl", rows)
    df.to_csv(out_dir / "pairwise_ablation_dataset.csv", index=False)
    baseline_rows = [row for row in rows if row["ablation_condition"] == "baseline"]
    write_jsonl(out_dir / "pairwise_baseline_dataset.jsonl", baseline_rows)
    pd.DataFrame(baseline_rows).to_csv(out_dir / "pairwise_baseline_dataset.csv", index=False)
    manifest.to_csv(out_dir / "selected_ablation_features.csv", index=False)
    (out_dir / "selected_ablation_features.json").write_text(
        json.dumps(manifest.to_dict(orient="records"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {"ablation_condition": name, "description": description, "feature_roles": json.dumps(roles, ensure_ascii=False)}
            for name, description, roles in ABLATION_CONDITIONS
        ]
    ).to_csv(out_dir / "ablation_conditions.csv", index=False)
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
