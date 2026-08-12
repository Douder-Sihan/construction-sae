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
    {
        "construction": "yue_x_yue_y",
        "role": "target",
        "role_label": "constructional-clean",
        "layer": "layer_5",
        "feature": 4412,
        "reason": "P/F/M/U 7.54/0.63/0.01/0.14; positive peak mostly on yue_marker.",
    },
    {
        "construction": "yue_x_yue_y",
        "role": "semantic",
        "role_label": "semantic/paraphrase",
        "layer": "layer_12",
        "feature": 10711,
        "reason": "P/M 11.03/8.63; meaning_control active rate high; targets scalar correlation meaning.",
    },
    {
        "construction": "yue_x_yue_y",
        "role": "form_control",
        "role_label": "form-control",
        "layer": "layer_20",
        "feature": 13155,
        "reason": "P/F 16.52/10.13; surface 越 control.",
    },
    {
        "construction": "lian_x_dou_ye_y",
        "role": "target",
        "role_label": "constructional-clean",
        "layer": "layer_20",
        "feature": 7350,
        "reason": "positive active rate 1.0; positive peak is lian_marker.",
    },
    {
        "construction": "lian_x_dou_ye_y",
        "role": "semantic",
        "role_label": "semantic/paraphrase",
        "layer": "layer_12",
        "feature": 15814,
        "reason": "P/M 16.79/10.36; captures extreme-example / scale-emphasis meaning.",
    },
    {
        "construction": "lian_x_dou_ye_y",
        "role": "form_control",
        "role_label": "form-control",
        "layer": "layer_20",
        "feature": 6940,
        "reason": "P/F 53.58/49.76; typical surface 连 feature.",
    },
    {
        "construction": "ba_np_v_le",
        "role": "target",
        "role_label": "constructional-clean",
        "layer": "layer_20",
        "feature": 5831,
        "reason": "P/F/M/U 35.45/3.53/8.51/0.18; strong late-layer 把 construction candidate.",
    },
    {
        "construction": "ba_np_v_le",
        "role": "semantic",
        "role_label": "semantic/paraphrase",
        "layer": "layer_12",
        "feature": 5891,
        "reason": "P/M 8.02/5.79; result-meaning feature with low form/unrelated activation.",
    },
    {
        "construction": "ba_np_v_le",
        "role": "form_control",
        "role_label": "form-control",
        "layer": "layer_5",
        "feature": 8849,
        "reason": "positive peak is ba_marker; surface 把 control.",
    },
]

TASKS = {
    "meaning_judgment": {
        "task_name": "构式义判断任务",
        "question": "请判断下面句子是否表达了“{construction_name}”的构式意义，而不只看表层字形。",
        "label_mode": "meaning",
        "label_source": "has_constructional_meaning: positive/meaning_control 为是，form_control/unrelated 为否",
    },
    "form_recognition": {
        "task_name": "形式模板识别任务",
        "question": "请判断下面句子是否符合“{construction_name}”的完整形式模板。注意：只出现部分构式标记但不构成完整模板时，应判断为否。",
        "label_mode": "form_template",
        "label_source": "完整形式模板: 仅 positive 为是，form_control/meaning_control/unrelated 均为否",
    },
}

ABLATION_CONDITIONS = [
    {
        "condition": "baseline",
        "description": "不干预",
        "feature_roles": [],
    },
    {
        "condition": "target_feature_ablation",
        "description": "去掉主实验 constructional-clean feature",
        "feature_roles": ["target"],
    },
    {
        "condition": "semantic_feature_ablation",
        "description": "去掉 semantic/paraphrase feature",
        "feature_roles": ["semantic"],
    },
    {
        "condition": "form_control_feature_ablation",
        "description": "去掉表层 form-control feature",
        "feature_roles": ["form_control"],
    },
    {
        "condition": "random_feature_ablation",
        "description": "去掉与 target feature 同层的随机 feature",
        "feature_roles": ["random"],
    },
    {
        "condition": "target_plus_semantic_ablation",
        "description": "同时去掉 constructional-clean 与 semantic/paraphrase feature",
        "feature_roles": ["target", "semantic"],
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build datasets for SAE feature ablation experiments.")
    parser.add_argument("--dataset", default="/home/s202510009/workspace/sihan/goushi/dataset/construction_dataset_final.jsonl")
    parser.add_argument("--features-xlsx", default="/home/s202510009/workspace/sihan/goushi/dataset/features.xlsx")
    parser.add_argument("--output-dir", default="/home/s202510009/workspace/sihan/goushi/outputs/ablation_dataset")
    parser.add_argument("--seed", type=int, default=20260526)
    parser.add_argument("--max-feature-id", type=int, default=16383)
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["positive", "form_control", "meaning_control", "unrelated"],
        help="Source dataset conditions to include.",
    )
    parser.add_argument(
        "--max-groups-per-construction",
        type=int,
        default=None,
        help="Optional debug/balancing cap. Uses complete group_id blocks.",
    )
    return parser.parse_args()


def read_jsonl(path: str | Path) -> pd.DataFrame:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"No rows found in {path}")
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
    selected = pd.DataFrame(SELECTED_ABLATION_FEATURES)
    selected["construction_name"] = selected["construction"].map(CONSTRUCTION_DISPLAY)
    selected["feature_key"] = selected.apply(lambda r: feature_key(r["layer"], r["feature"], r["construction"]), axis=1)

    xlsx = pd.read_excel(features_xlsx)
    xlsx = xlsx.copy()
    xlsx["construction"] = xlsx["构式"].map(normalize_construction) if "构式" in xlsx.columns else xlsx["construction"].map(normalize_construction)
    xlsx["layer"] = xlsx["layer"].map(normalize_layer)
    xlsx["feature"] = xlsx["feature"].astype(int)
    xlsx["feature_key"] = xlsx.apply(lambda r: feature_key(r["layer"], r["feature"], r["construction"]), axis=1)
    extra_cols = [c for c in ["推荐用途", "feature type", "P/F/M/U", "四类均值 P/F/M/U", "选择理由"] if c in xlsx.columns]
    selected = selected.merge(xlsx[["feature_key"] + extra_cols], on="feature_key", how="left")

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
                "reason": f"Seeded random feature from {layer}; excludes selected/features.xlsx features.",
                "feature_key": feature_key(layer, random_feature, construction),
                "推荐用途": "random-control",
                "feature type": "random",
                "P/F/M/U": "",
                "四类均值 P/F/M/U": "",
                "选择理由": "随机对照 feature",
            }
        )

    manifest = pd.concat([selected, pd.DataFrame(random_rows)], ignore_index=True)
    return manifest


def make_prompt(task: dict, construction_name: str, sentence: str) -> str:
    return (
        f"{task['question'].format(construction_name=construction_name)}\n"
        f"句子：{sentence}\n"
        "请只回答“是”或“否”。\n"
        "答案："
    )


def task_label(task_id: str, source: pd.Series) -> bool:
    if TASKS[task_id]["label_mode"] == "meaning":
        return bool(source["has_constructional_meaning"])
    if TASKS[task_id]["label_mode"] == "form_template":
        return str(source["condition"]) == "positive"
    raise ValueError(f"Unknown label mode for task {task_id}: {TASKS[task_id]['label_mode']}")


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


def select_groups(dataset: pd.DataFrame, max_groups_per_construction: int | None, seed: int) -> pd.DataFrame:
    if max_groups_per_construction is None:
        return dataset
    rng = random.Random(seed)
    keep = []
    for construction, group in dataset.groupby("construction", sort=False):
        group_ids = sorted(group["group_id"].dropna().unique())
        rng.shuffle(group_ids)
        keep.extend(group_ids[:max_groups_per_construction])
    return dataset[dataset["group_id"].isin(keep)].copy()


def build_rows(dataset: pd.DataFrame, manifest: pd.DataFrame, conditions: list[str]) -> list[dict]:
    rows = []
    dataset = dataset[dataset["condition"].isin(conditions)].copy()
    dataset = dataset.reset_index(drop=True)
    for source_index, source in dataset.iterrows():
        construction = source["construction"]
        construction_name = CONSTRUCTION_DISPLAY.get(construction, construction)
        for task_id, task in TASKS.items():
            yes = task_label(task_id, source)
            answer_text = "是" if yes else "否"
            incorrect_text = "否" if yes else "是"
            answer_key = answer_text
            incorrect_key = incorrect_text
            prompt = make_prompt(task, construction_name, source["sentence"])
            for ablation in ABLATION_CONDITIONS:
                feature_specs = feature_specs_for_condition(manifest, construction, ablation["feature_roles"])
                ablation_id = (
                    f"{task_id}__{source['id']}__{ablation['condition']}"
                )
                rows.append(
                    {
                        "ablation_id": ablation_id,
                        "task_id": task_id,
                        "task_name": task["task_name"],
                        "construction": construction,
                        "construction_name": construction_name,
                        "source_id": source["id"],
                        "group_id": source.get("group_id", ""),
                        "source_condition": source.get("condition", ""),
                        "source_subtype": source.get("subtype", ""),
                        "domain": source.get("domain", ""),
                        "sentence": source["sentence"],
                        "target_span": source.get("target_span", ""),
                        "meaning_label": source.get("meaning_label", ""),
                        "has_surface_marker": bool(source.get("has_surface_marker", False)),
                        "has_constructional_meaning": bool(source.get("has_constructional_meaning", False)),
                        "prompt": prompt,
                        "choices_json": json.dumps({"是": "是", "否": "否"}, ensure_ascii=False),
                        "answer_key": answer_key,
                        "answer_text": answer_text,
                        "incorrect_key": incorrect_key,
                        "incorrect_text": incorrect_text,
                        "label_bool": yes,
                        "label_source": task["label_source"],
                        "logit_gap_definition": "logp(answer_text) - logp(incorrect_text) at the next-token position after prompt; answers are the single tokens 是/否",
                        "ablation_condition": ablation["condition"],
                        "ablation_description": ablation["description"],
                        "ablated_features_json": json.dumps(feature_specs, ensure_ascii=False),
                        "ablated_feature_keys": ";".join(spec["feature_key"] for spec in feature_specs),
                        "n_ablated_features": len(feature_specs),
                    }
                )
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json_array(path: Path, rows: list[dict]) -> None:
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def write_readme(path: Path) -> None:
    path.write_text(
        """# Ablation Dataset

This directory contains prompt datasets for SAE feature ablation experiments.

Tasks:
- `meaning_judgment`: asks whether the sentence expresses the target constructional meaning.
- `form_recognition`: asks whether the sentence contains the target construction's surface marker/form.

Answer format:
- The prompt ends with `答案：`.
- The model should directly answer the single token `是` or `否`.
- `logit_gap_definition` is `logp(answer_text) - logp(incorrect_text)` at the next-token position.

Ablation conditions:
- `baseline`: no intervention.
- `target_feature_ablation`: ablate the constructional-clean feature.
- `semantic_feature_ablation`: ablate the semantic/paraphrase feature.
- `form_control_feature_ablation`: ablate the surface form-control feature.
- `random_feature_ablation`: ablate a seeded random feature from the same layer as the target feature.
- `target_plus_semantic_ablation`: ablate constructional-clean and semantic/paraphrase features together.

Main files:
- `ablation_eval_dataset.jsonl`: all tasks and ablation conditions.
- `meaning_judgment_ablation.jsonl`: task 1 only.
- `form_recognition_ablation.jsonl`: task 2 only.
- `selected_ablation_features.csv/json`: selected target, semantic, form-control, and random features.
- `ablation_conditions.csv`: condition definitions.
- `dataset_summary.csv`: counts by task/construction/source condition/ablation condition.
""",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = read_jsonl(args.dataset)
    dataset = select_groups(dataset, args.max_groups_per_construction, args.seed)
    manifest = load_feature_manifest(args.features_xlsx, args.seed, args.max_feature_id)
    rows = build_rows(dataset, manifest, args.conditions)
    df = pd.DataFrame(rows)

    manifest.to_csv(out_dir / "selected_ablation_features.csv", index=False)
    write_json_array(out_dir / "selected_ablation_features.json", manifest.to_dict(orient="records"))
    pd.DataFrame(ABLATION_CONDITIONS).to_csv(out_dir / "ablation_conditions.csv", index=False)
    df.to_csv(out_dir / "ablation_eval_dataset.csv", index=False)
    write_jsonl(out_dir / "ablation_eval_dataset.jsonl", rows)

    for task_id in TASKS:
        task_rows = [row for row in rows if row["task_id"] == task_id]
        write_jsonl(out_dir / f"{task_id}_ablation.jsonl", task_rows)
        pd.DataFrame(task_rows).to_csv(out_dir / f"{task_id}_ablation.csv", index=False)

    summary = (
        df.groupby(["task_id", "construction", "source_condition", "ablation_condition"], dropna=False)
        .size()
        .reset_index(name="n")
    )
    summary.to_csv(out_dir / "dataset_summary.csv", index=False)
    write_readme(out_dir / "README.md")

    print(f"Wrote {len(rows)} ablation rows to {out_dir}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
