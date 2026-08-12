#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import socket
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from goushi_sae.modeling import load_local_gemma, validate_model_for_sae
from goushi_sae.sae import find_sae_param_files, inspect_sae
from scripts.run_meaning_feature_ablation import (
    DEFAULT_ABLATIONS as MEANING_DEFAULT_ABLATIONS,
    SELECTED_FEATURES,
    HookManager,
    LayerAblator,
    build_feature_plans,
    one_token_id,
    plans_for_batch,
    read_jsonl,
    score_jobs,
    summarize_with_deltas,
)

FORM_ZH_DESCRIPTIONS = {
    "yue_x_yue_y": {
        "yes": "句子使用完整的“越 X 越 Y”成对形式模板。",
        "no": "句子没有使用完整的“越 X 越 Y”成对形式模板。",
    },
    "lian_x_dou_ye_y": {
        "yes": "句子使用完整的“连 X 都/也 Y”形式模板。",
        "no": "句子没有使用完整的“连 X 都/也 Y”形式模板。",
    },
    "ba_np_v_le": {
        "yes": "句子使用完整的“把 NP V 了”处置式形式模板。",
        "no": "句子没有使用完整的“把 NP V 了”处置式形式模板。",
    },
}

FORM_EN_DESCRIPTIONS = {
    "yue_x_yue_y": {
        "yes": "The sentence uses the full paired surface template '越 X 越 Y'.",
        "no": "The sentence does not use the full paired surface template '越 X 越 Y'.",
    },
    "lian_x_dou_ye_y": {
        "yes": "The sentence uses the full surface template '连 X 都/也 Y'.",
        "no": "The sentence does not use the full surface template '连 X 都/也 Y'.",
    },
    "ba_np_v_le": {
        "yes": "The sentence uses the full ba-disposal surface template '把 NP V 了'.",
        "no": "The sentence does not use the full ba-disposal surface template '把 NP V 了'.",
    },
}

FORM_TARGETS = {
    "yue_x_yue_y": "the full paired surface template '越 X 越 Y'",
    "lian_x_dou_ye_y": "the full surface template '连 X 都/也 Y'",
    "ba_np_v_le": "the full ba-disposal surface template '把 NP V 了'",
}

ORDERS = [
    {"order": "yes_A_no_B", "A": "yes", "B": "no"},
    {"order": "no_A_yes_B", "A": "no", "B": "yes"},
]

METHODS = ["zh_ab", "en_ab", "en_yesno"]
DEFAULT_ABLATIONS = MEANING_DEFAULT_ABLATIONS + ["clean_plus_form", "random_same_layer_clean_plus_form"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SAE feature ablation for the form recognition task.")
    parser.add_argument("--full-dataset", default="/home/s202510009/workspace/sihan/goushi/dataset/construction_dataset_final.jsonl")
    parser.add_argument("--model-dir", default="/home/s202510009/workspace/sihan/gemma-2-2b")
    parser.add_argument("--sae-root", default="/home/s202510009/workspace/sihan/gemma-scope-2b-pt-res")
    parser.add_argument("--output-dir", default="/home/s202510009/workspace/sihan/goushi/outputs/form_feature_ablation")
    parser.add_argument("--ablation", nargs="*", default=DEFAULT_ABLATIONS)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--limit-per-construction-condition", type=int, default=None)
    parser.add_argument("--allow-non-compute2", action="store_true")
    return parser.parse_args()


def locate_sentence(prompt: str, sentence: str, marker: str) -> tuple[int, int]:
    needle = marker + sentence
    pos = prompt.rfind(needle)
    if pos < 0:
        pos = prompt.rfind(sentence)
        if pos < 0:
            raise ValueError(f"Could not locate sentence in prompt: {sentence[:80]}")
        start = pos
    else:
        start = pos + len(marker)
    return start, start + len(sentence)


def render_zh_ab(sentence: str, construction: str, order: dict) -> str:
    desc = FORM_ZH_DESCRIPTIONS[construction]
    return (
        f"句子：{sentence}\n"
        "问题：以下哪种描述更符合这句话的形式？只判断完整形式模板，只有部分标记不算。\n"
        f"A. {desc[order['A']]}\n"
        f"B. {desc[order['B']]}\n"
        "答案："
    )


def render_en_ab(sentence: str, construction: str, order: dict) -> str:
    desc = FORM_EN_DESCRIPTIONS[construction]
    return (
        f"Sentence: {sentence}\n"
        "Question: Which description better fits the sentence's surface form? "
        "Judge the complete template only; partial marker overlap does not count.\n"
        f"A. {desc[order['A']]}\n"
        f"B. {desc[order['B']]}\n"
        "Answer:"
    )


def render_en_yesno(sentence: str, construction: str) -> str:
    target = FORM_TARGETS[construction]
    return (
        f"Sentence: {sentence}\n"
        f"Question: Does this sentence instantiate {target}? "
        "Judge the complete surface template only; partial marker overlap does not count.\n"
        "Answer only Yes or No.\n"
        "Answer:"
    )


def build_form_dataset(full_rows: list[dict], limit_per_cell: int | None = None) -> pd.DataFrame:
    rows = []
    for row in full_rows:
        if row.get("condition") not in {"positive", "form_control"}:
            continue
        item = dict(row)
        item["source_id"] = str(row["id"])
        item["source_condition"] = row["condition"]
        item["label"] = row["condition"] == "positive"
        item["task"] = "form_recognition"
        rows.append(item)
    df = pd.DataFrame(rows).sort_values(["construction", "group_id", "condition", "source_id"]).reset_index(drop=True)
    if limit_per_cell is not None:
        df = (
            df.groupby(["construction", "source_condition"], group_keys=False, sort=False)
            .head(limit_per_cell)
            .reset_index(drop=True)
        )
    keep = [
        "source_id",
        "id",
        "group_id",
        "construction",
        "source_condition",
        "condition",
        "label",
        "sentence",
        "target_span",
        "form_markers",
        "subtype",
        "domain",
        "has_surface_marker",
        "has_constructional_meaning",
        "task",
    ]
    return df[[col for col in keep if col in df.columns]]


def build_prompt_jobs(dataset: pd.DataFrame) -> list[dict]:
    jobs = []
    for _, sample in dataset.iterrows():
        row = sample.to_dict()
        row["sentence"] = str(row["sentence"])
        construction = str(row["construction"])
        source_id = str(row["source_id"])
        for order in ORDERS:
            prompt = render_zh_ab(row["sentence"], construction, order)
            start, end = locate_sentence(prompt, row["sentence"], "句子：")
            jobs.append({
                **row,
                "source_id": source_id,
                "method": "zh_ab",
                "prompt_family": "zh_ab",
                "prompt_variant": f"zh_ab_{order['order']}",
                "order": order["order"],
                "option_A_meaning": order["A"],
                "option_B_meaning": order["B"],
                "prompt": prompt,
                "sentence_start_char": start,
                "sentence_end_char": end,
            })
        for order in ORDERS:
            prompt = render_en_ab(row["sentence"], construction, order)
            start, end = locate_sentence(prompt, row["sentence"], "Sentence: ")
            jobs.append({
                **row,
                "source_id": source_id,
                "method": "en_ab",
                "prompt_family": "en_ab",
                "prompt_variant": f"en_ab_{order['order']}",
                "order": order["order"],
                "option_A_meaning": order["A"],
                "option_B_meaning": order["B"],
                "prompt": prompt,
                "sentence_start_char": start,
                "sentence_end_char": end,
            })
        prompt = render_en_yesno(row["sentence"], construction)
        start, end = locate_sentence(prompt, row["sentence"], "Sentence: ")
        jobs.append({
            **row,
            "source_id": source_id,
            "method": "en_yesno",
            "prompt_family": "en_yesno",
            "prompt_variant": "en_yesno",
            "order": "none",
            "option_A_meaning": "",
            "option_B_meaning": "",
            "prompt": prompt,
            "sentence_start_char": start,
            "sentence_end_char": end,
        })
    return jobs


def build_prior_jobs() -> list[dict]:
    jobs = []
    for construction in SELECTED_FEATURES:
        sentence_zh = "[内容省略]"
        sentence_en = "[content omitted]"
        for order in ORDERS:
            prompt = render_zh_ab(sentence_zh, construction, order)
            start, end = locate_sentence(prompt, sentence_zh, "句子：")
            jobs.append({
                "source_id": f"prior::{construction}::zh_ab::{order['order']}",
                "construction": construction,
                "source_condition": "prior",
                "label": True,
                "method": "zh_ab",
                "prompt_variant": f"zh_ab_{order['order']}",
                "order": order["order"],
                "option_A_meaning": order["A"],
                "option_B_meaning": order["B"],
                "prompt": prompt,
                "sentence_start_char": start,
                "sentence_end_char": end,
            })
        for order in ORDERS:
            prompt = render_en_ab(sentence_en, construction, order)
            start, end = locate_sentence(prompt, sentence_en, "Sentence: ")
            jobs.append({
                "source_id": f"prior::{construction}::en_ab::{order['order']}",
                "construction": construction,
                "source_condition": "prior",
                "label": True,
                "method": "en_ab",
                "prompt_variant": f"en_ab_{order['order']}",
                "order": order["order"],
                "option_A_meaning": order["A"],
                "option_B_meaning": order["B"],
                "prompt": prompt,
                "sentence_start_char": start,
                "sentence_end_char": end,
            })
        prompt = render_en_yesno(sentence_en, construction)
        start, end = locate_sentence(prompt, sentence_en, "Sentence: ")
        jobs.append({
            "source_id": f"prior::{construction}::en_yesno",
            "construction": construction,
            "source_condition": "prior",
            "label": True,
            "method": "en_yesno",
            "prompt_variant": "en_yesno",
            "order": "none",
            "option_A_meaning": "",
            "option_B_meaning": "",
            "prompt": prompt,
            "sentence_start_char": start,
            "sentence_end_char": end,
        })
    return jobs


def build_prior_lookup(prior_scores: pd.DataFrame) -> dict[tuple[str, str], float]:
    lookup = {}
    for (construction, method), sub in prior_scores.groupby(["construction", "method"]):
        lookup[(str(construction), str(method))] = float(sub["yes_score"].mean())
    return lookup


def raw_to_feature_table(score_df: pd.DataFrame, prior_lookup: dict[tuple[str, str], float]) -> pd.DataFrame:
    meta_cols = ["source_id", "construction", "source_condition", "label"]
    meta = score_df[meta_cols].drop_duplicates("source_id")
    out = meta.copy()
    for method in METHODS:
        sub = score_df[score_df["method"] == method].groupby("source_id", dropna=False)["yes_score"].mean().reset_index()
        raw_col = f"{method}_raw"
        cal_col = f"{method}_cal"
        sub = sub.rename(columns={"yes_score": raw_col})
        out = out.merge(sub, on="source_id", how="left")
        out[cal_col] = [row[raw_col] - prior_lookup[(str(row["construction"]), method)] for _, row in out.iterrows()]
    score_cols = [f"{method}_cal" for method in METHODS]
    out["ensemble_score"] = out[score_cols].mean(axis=1)
    out["ensemble_prob"] = 1 / (1 + np.exp(-out["ensemble_score"].to_numpy(float)))
    out["ensemble_pred"] = out["ensemble_score"] > 0
    labels = out["label"].astype(bool).to_numpy()
    out["accuracy"] = out["ensemble_pred"].to_numpy(bool) == labels
    scores = out["ensemble_score"].to_numpy(float)
    out["logit_gap"] = np.where(labels, scores, -scores)
    return out


def extend_feature_plans(feature_plans: dict, random_map: dict) -> dict:
    for construction, spec in SELECTED_FEATURES.items():
        feature_plans[construction]["clean_plus_form"] = [spec["constructional_clean"], spec["form_control"]]
        feature_plans[construction]["random_same_layer_clean_plus_form"] = [
            random_map[construction]["clean"],
            random_map[construction]["form"],
        ]
    return feature_plans


def main() -> None:
    args = parse_args()
    if not args.allow_non_compute2 and socket.gethostname() != "compute2":
        raise RuntimeError(f"This script is intended to run on compute2; current host is {socket.gethostname()}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    full_rows = read_jsonl(args.full_dataset)
    dataset = build_form_dataset(full_rows, args.limit_per_construction_condition)
    if args.limit is not None:
        dataset = dataset.head(args.limit).copy()
    dataset.to_csv(out_dir / "form_recognition_eval_dataset.csv", index=False)
    with (out_dir / "form_recognition_eval_dataset.jsonl").open("w", encoding="utf-8") as f:
        for record in dataset.to_dict(orient="records"):
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    jobs = build_prompt_jobs(dataset)
    prior_jobs = build_prior_jobs()

    tokenizer, model = load_local_gemma(args.model_dir, device=args.device, torch_dtype=args.dtype)
    tokenizer.padding_side = "right"
    choice_ids = {choice: one_token_id(tokenizer, choice) for choice in ["A", "B", "Yes", "No"]}

    sae_paths = {inspect_sae(path).layer: path for path in find_sae_param_files(args.sae_root)}
    layers = sorted({spec[k]["layer"] for spec in SELECTED_FEATURES.values() for k in ["constructional_clean", "semantic_paraphrase", "form_control"]})
    dtype = next(model.parameters()).dtype
    device = torch.device(args.device)
    layer_ablators = {}
    for layer in layers:
        info = inspect_sae(sae_paths[layer])
        validate_model_for_sae(model, layer=info.layer, sae_d_in=info.d_in)
        layer_ablators[layer] = LayerAblator(sae_paths[layer], device=device, dtype=dtype)

    feature_plans, random_map = build_feature_plans(layer_ablators, args.seed)
    feature_plans = extend_feature_plans(feature_plans, random_map)
    requested = list(dict.fromkeys(args.ablation))
    for name in requested:
        if name not in DEFAULT_ABLATIONS:
            raise ValueError(f"Unknown ablation {name}. Choices: {DEFAULT_ABLATIONS}")
    if "baseline" not in requested:
        requested = ["baseline"] + requested

    prior_scores = score_jobs(model, tokenizer, prior_jobs, args, choice_ids, None, "prior", feature_plans, layers)
    prior_lookup = build_prior_lookup(prior_scores)
    prior_scores.to_csv(out_dir / "form_recognition_prior_scores.csv", index=False)

    all_predictions = []
    all_method_scores = []
    baseline_pred = None
    for ablation_name in requested:
        if ablation_name == "baseline":
            score_df = score_jobs(model, tokenizer, jobs, args, choice_ids, None, ablation_name, feature_plans, layers)
        else:
            with HookManager(model, layer_ablators) as hooks:
                score_df = score_jobs(model, tokenizer, jobs, args, choice_ids, hooks, ablation_name, feature_plans, layers)
        score_df["ablation"] = ablation_name
        all_method_scores.append(score_df)
        pred = raw_to_feature_table(score_df, prior_lookup)
        pred["ablation"] = ablation_name
        if ablation_name == "baseline":
            baseline_pred = pred[["source_id", "ensemble_score", "ensemble_prob", "ensemble_pred", "accuracy", "logit_gap"]].rename(columns={
                "ensemble_score": "baseline_ensemble_score",
                "ensemble_prob": "baseline_ensemble_prob",
                "ensemble_pred": "baseline_ensemble_pred",
                "accuracy": "baseline_accuracy",
                "logit_gap": "baseline_logit_gap",
            })
        all_predictions.append(pred)

    predictions = pd.concat(all_predictions, ignore_index=True)
    if baseline_pred is None:
        raise RuntimeError("baseline ablation must be included for deltas")
    predictions = predictions.merge(baseline_pred, on="source_id", how="left")
    predictions["delta_accuracy"] = predictions["accuracy"].astype(float) - predictions["baseline_accuracy"].astype(float)
    predictions["delta_logit_gap"] = predictions["logit_gap"] - predictions["baseline_logit_gap"]
    predictions.to_csv(out_dir / "ablation_predictions.csv", index=False)
    pd.concat(all_method_scores, ignore_index=True).to_csv(out_dir / "ablation_method_prompt_scores.csv", index=False)

    non_baseline = predictions[predictions["ablation"] != "baseline"].copy()
    rng = np.random.default_rng(args.seed + 1000)
    summarize_with_deltas(non_baseline, rng, args.bootstrap_samples, ["ablation"]).to_csv(out_dir / "ablation_summary_overall.csv", index=False)
    summarize_with_deltas(non_baseline, rng, args.bootstrap_samples, ["ablation", "construction"]).to_csv(out_dir / "ablation_summary_by_construction.csv", index=False)
    summarize_with_deltas(non_baseline, rng, args.bootstrap_samples, ["ablation", "construction", "source_condition"]).to_csv(out_dir / "ablation_summary_by_construction_condition.csv", index=False)
    summarize_with_deltas(non_baseline, rng, args.bootstrap_samples, ["ablation", "source_condition"]).to_csv(out_dir / "ablation_summary_by_condition.csv", index=False)

    config = {
        "task": "form_recognition",
        "dataset_source": args.full_dataset,
        "model_dir": args.model_dir,
        "sae_root": args.sae_root,
        "label_definition": "positive=True; form_control=False. Partial marker overlap does not count as the target template.",
        "ablation_scope": "final judged sentence tokens only, located by character offsets; prompt questions/options are not ablated",
        "ablation_method": "SAE feature removal: hidden_state -= activation(feature) * W_dec[feature] at the selected SAE layer output",
        "methods": METHODS,
        "requested_ablations": requested,
        "selected_features": SELECTED_FEATURES,
        "random_same_layer_features": random_map,
        "prior_lookup": {f"{k[0]}::{k[1]}": v for k, v in prior_lookup.items()},
        "bootstrap_samples": args.bootstrap_samples,
        "seed": args.seed,
        "num_samples": int(len(dataset)),
        "num_prompt_jobs": int(len(jobs)),
    }
    (out_dir / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Dataset counts")
    print(dataset.groupby(["construction", "source_condition"]).size().to_string())
    print("\nOverall ablation summary")
    print(pd.read_csv(out_dir / "ablation_summary_overall.csv").to_string(index=False))
    print(f"\nWrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
