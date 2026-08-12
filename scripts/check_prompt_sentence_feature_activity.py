#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import socket
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from goushi_sae.modeling import load_local_gemma, validate_model_for_sae
from goushi_sae.sae import JumpReLUSAE, find_sae_param_files, inspect_sae


SELECTED_FEATURES = [
    {"construction": "yue_x_yue_y", "construction_name": "越 X 越 Y", "feature_key": "layer_5_f4412_yue_x_yue_y", "layer": 5, "feature": 4412, "feature_type": "constructional-clean"},
    {"construction": "yue_x_yue_y", "construction_name": "越 X 越 Y", "feature_key": "layer_12_f10711_yue_x_yue_y", "layer": 12, "feature": 10711, "feature_type": "semantic/paraphrase"},
    {"construction": "yue_x_yue_y", "construction_name": "越 X 越 Y", "feature_key": "layer_20_f13155_yue_x_yue_y", "layer": 20, "feature": 13155, "feature_type": "form-control"},
    {"construction": "lian_x_dou_ye_y", "construction_name": "连 X 都/也 Y", "feature_key": "layer_20_f7350_lian_x_dou_ye_y", "layer": 20, "feature": 7350, "feature_type": "constructional-clean"},
    {"construction": "lian_x_dou_ye_y", "construction_name": "连 X 都/也 Y", "feature_key": "layer_12_f15814_lian_x_dou_ye_y", "layer": 12, "feature": 15814, "feature_type": "semantic/paraphrase"},
    {"construction": "lian_x_dou_ye_y", "construction_name": "连 X 都/也 Y", "feature_key": "layer_20_f6940_lian_x_dou_ye_y", "layer": 20, "feature": 6940, "feature_type": "form-control"},
    {"construction": "ba_np_v_le", "construction_name": "把 NP V 了", "feature_key": "layer_20_f5831_ba_np_v_le", "layer": 20, "feature": 5831, "feature_type": "constructional-clean"},
    {"construction": "ba_np_v_le", "construction_name": "把 NP V 了", "feature_key": "layer_12_f5891_ba_np_v_le", "layer": 12, "feature": 5891, "feature_type": "semantic/paraphrase"},
    {"construction": "ba_np_v_le", "construction_name": "把 NP V 了", "feature_key": "layer_5_f8849_ba_np_v_le", "layer": 5, "feature": 8849, "feature_type": "form-control"},
]

ZH_DESCRIPTIONS = {
    "yue_x_yue_y": {
        "yes": "句子表达两个变量之间的相关变化。",
        "no": "句子不表达两个变量之间的相关变化。",
    },
    "lian_x_dou_ye_y": {
        "yes": "句子表达极端例示、标尺强调或反预期意义。",
        "no": "句子只是普通陈述，不表达极端例示或强调意义。",
    },
    "ba_np_v_le": {
        "yes": "句子表达对某个对象的处置，并且该对象产生了结果状态。",
        "no": "句子不表达对象被处置后产生结果状态。",
    },
}

EN_DESCRIPTIONS = {
    "yue_x_yue_y": {
        "yes": "The sentence expresses a correlated change between two variables.",
        "no": "The sentence does not express a correlated change between two variables.",
    },
    "lian_x_dou_ye_y": {
        "yes": "The sentence expresses an extreme example, scalar emphasis, or counter-expectation meaning.",
        "no": "The sentence is only an ordinary statement and does not express an extreme example or emphasis.",
    },
    "ba_np_v_le": {
        "yes": "The sentence expresses the handling or disposal of an object, and the object enters a resulting state.",
        "no": "The sentence does not express an object entering a resulting state after being handled or disposed of.",
    },
}

FEWSHOT_CRITERIA = {
    "yue_x_yue_y": "a correlated change between two variables, where a change in one aspect corresponds to a change in another aspect",
    "lian_x_dou_ye_y": "an extreme example, scalar emphasis, or counter-expectation meaning",
    "ba_np_v_le": "the handling or disposal of an object, with the object entering a resulting state",
}

ORDERS = [
    {"order": "yes_A_no_B", "A": "yes", "B": "no"},
    {"order": "no_A_yes_B", "A": "no", "B": "yes"},
]
DEMO_CONDITIONS = ["positive", "meaning_control", "form_control", "unrelated"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check selected SAE feature activity on sentence tokens inside task prompts.")
    parser.add_argument("--dataset", default="/home/s202510009/workspace/sihan/goushi/outputs/usable_meaning_ablation_dataset/meaning_ablation_eval_dataset.csv")
    parser.add_argument("--full-dataset", default="/home/s202510009/workspace/sihan/goushi/dataset/construction_dataset_final.jsonl")
    parser.add_argument("--model-dir", default="/home/s202510009/workspace/sihan/gemma-2-2b")
    parser.add_argument("--sae-root", default="/home/s202510009/workspace/sihan/gemma-scope-2b-pt-res")
    parser.add_argument("--output-dir", default="/home/s202510009/workspace/sihan/goushi/outputs/prompt_sentence_feature_activity")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--activation-threshold", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--allow-non-compute2", action="store_true")
    return parser.parse_args()


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def row_answer(row: dict) -> str:
    label = bool(row.get("has_constructional_meaning", row.get("label", False)))
    return "Yes" if label else "No"


def choose_demos(rows: list[dict]) -> dict[str, list[dict]]:
    demos = {}
    for construction in FEWSHOT_CRITERIA:
        selected = []
        construction_rows = [r for r in rows if r["construction"] == construction]
        for condition in DEMO_CONDITIONS:
            matches = [r for r in construction_rows if r["condition"] == condition]
            if not matches:
                raise ValueError(f"No demo for {construction}/{condition}")
            selected.append(sorted(matches, key=lambda r: str(r["id"]))[0])
        demos[construction] = selected
    return demos


def render_zh_ab(sentence: str, construction: str, order: dict) -> str:
    desc = ZH_DESCRIPTIONS[construction]
    return (
        f"句子：{sentence}\n"
        "问题：以下哪种描述更符合这句话？\n"
        f"A. {desc[order['A']]}\n"
        f"B. {desc[order['B']]}\n"
        "答案："
    )


def render_en_ab(sentence: str, construction: str, order: dict) -> str:
    desc = EN_DESCRIPTIONS[construction]
    return (
        f"Sentence: {sentence}\n"
        "Question: Which description better fits this sentence?\n"
        f"A. {desc[order['A']]}\n"
        f"B. {desc[order['B']]}\n"
        "Answer:"
    )


def render_fewshot(row: dict, demos: list[dict]) -> str:
    construction = row["construction"]
    parts = [
        "Task: Decide whether a Chinese sentence expresses the target meaning.",
        f"Target meaning: {FEWSHOT_CRITERIA[construction]}.",
        "Answer only Yes or No.",
        "",
        "Examples:",
    ]
    for demo in demos:
        parts.extend([f"Sentence: {demo['sentence']}", f"Answer: {row_answer(demo)}", ""])
    parts.extend(["Now judge this sentence:", f"Sentence: {row['sentence']}", "Answer:"])
    return "\n".join(parts)


def locate_sentence(prompt: str, sentence: str, prompt_variant: str) -> tuple[int, int]:
    if prompt_variant.startswith("zh_ab"):
        marker = "句子："
        needle = marker + sentence
    else:
        marker = "Sentence: "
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


def build_prompt_jobs(dataset: pd.DataFrame, full_rows: list[dict]) -> list[dict]:
    demos = choose_demos(full_rows)
    jobs = []
    for _, sample in dataset.iterrows():
        row = sample.to_dict()
        row["sentence"] = str(row["sentence"])
        construction = str(row["construction"])
        for order in ORDERS:
            prompt = render_zh_ab(row["sentence"], construction, order)
            start, end = locate_sentence(prompt, row["sentence"], "zh_ab")
            jobs.append({**row, "prompt_family": "zh_ab", "prompt_variant": f"zh_ab_{order['order']}", "order": order["order"], "prompt": prompt, "sentence_start_char": start, "sentence_end_char": end})
        for order in ORDERS:
            prompt = render_en_ab(row["sentence"], construction, order)
            start, end = locate_sentence(prompt, row["sentence"], "en_ab")
            jobs.append({**row, "prompt_family": "en_ab", "prompt_variant": f"en_ab_{order['order']}", "order": order["order"], "prompt": prompt, "sentence_start_char": start, "sentence_end_char": end})
        prompt = render_fewshot(row, demos[construction])
        start, end = locate_sentence(prompt, row["sentence"], "en_fewshot_yesno")
        jobs.append({**row, "prompt_family": "en_fewshot_yesno", "prompt_variant": "en_fewshot_yesno", "order": "none", "prompt": prompt, "sentence_start_char": start, "sentence_end_char": end})
    return jobs


def batch_iter(items: list[dict], batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def sentence_token_indices(offsets, valid_len: int, start_char: int, end_char: int) -> list[int]:
    indices = []
    for token_idx, pair in enumerate(offsets[:valid_len]):
        start = int(pair[0])
        end = int(pair[1])
        if end <= start:
            continue
        if end > start_char and start < end_char:
            indices.append(token_idx)
    return indices


def display_token(tokenizer, token_id: int) -> str:
    text = tokenizer.decode([int(token_id)], clean_up_tokenization_spaces=False)
    return text.replace("\n", "\\n")


def encode_selected_features(sae: JumpReLUSAE, hidden: torch.Tensor, feature_ids: list[int]) -> torch.Tensor:
    idx = torch.tensor(feature_ids, device=hidden.device, dtype=torch.long)
    pre = (hidden - sae.b_dec) @ sae.W_enc[:, idx] + sae.b_enc[idx]
    if sae.threshold is not None:
        threshold = sae.threshold[idx]
        return torch.where(pre > threshold, pre, torch.zeros_like(pre))
    return torch.relu(pre)


def summarize_activity(activity_df: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    activity_df = activity_df.copy()
    activity_df["sample_active"] = activity_df["max_sentence_activation"] > threshold
    group_cols = ["feature_key", "construction", "construction_name", "feature_type", "layer", "feature", "prompt_family", "prompt_variant", "source_condition"]
    by_condition = (
        activity_df.groupby(group_cols, dropna=False)
        .agg(
            n=("source_id", "size"),
            active_rate=("sample_active", "mean"),
            mean_max_activation=("max_sentence_activation", "mean"),
            median_max_activation=("max_sentence_activation", "median"),
            mean_sum_activation=("sum_sentence_activation", "mean"),
            mean_active_token_rate=("active_token_rate", "mean"),
        )
        .reset_index()
    )
    overall_cols = ["feature_key", "construction", "construction_name", "feature_type", "layer", "feature", "prompt_family", "prompt_variant"]
    by_prompt = (
        activity_df.groupby(overall_cols, dropna=False)
        .agg(
            n=("source_id", "size"),
            active_rate=("sample_active", "mean"),
            mean_max_activation=("max_sentence_activation", "mean"),
            median_max_activation=("max_sentence_activation", "median"),
            mean_sum_activation=("sum_sentence_activation", "mean"),
            mean_active_token_rate=("active_token_rate", "mean"),
        )
        .reset_index()
    )
    feature_cols = ["feature_key", "construction", "construction_name", "feature_type", "layer", "feature"]
    by_feature = (
        activity_df.groupby(feature_cols, dropna=False)
        .agg(
            n=("source_id", "size"),
            active_rate=("sample_active", "mean"),
            mean_max_activation=("max_sentence_activation", "mean"),
            median_max_activation=("max_sentence_activation", "median"),
            mean_sum_activation=("sum_sentence_activation", "mean"),
            mean_active_token_rate=("active_token_rate", "mean"),
        )
        .reset_index()
    )
    return by_condition, by_prompt, by_feature


def main() -> None:
    args = parse_args()
    if not args.allow_non_compute2 and socket.gethostname() != "compute2":
        raise RuntimeError(f"This script is intended to run on compute2; current host is {socket.gethostname()}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = pd.read_csv(args.dataset)
    if args.limit is not None:
        dataset = dataset.head(args.limit).copy()
    full_rows = read_jsonl(args.full_dataset)
    jobs = build_prompt_jobs(dataset, full_rows)

    features_df = pd.DataFrame(SELECTED_FEATURES)
    feature_by_layer = defaultdict(list)
    for feat in SELECTED_FEATURES:
        feature_by_layer[int(feat["layer"])].append(feat)

    device = torch.device(args.device)
    tokenizer, model = load_local_gemma(args.model_dir, device=args.device, torch_dtype=args.dtype)
    tokenizer.padding_side = "right"

    sae_paths = {inspect_sae(path).layer: path for path in find_sae_param_files(args.sae_root)}
    saes = {}
    layer_feature_ids = {}
    dtype = next(model.parameters()).dtype
    for layer, feats in feature_by_layer.items():
        sae_path = sae_paths.get(layer)
        if sae_path is None:
            raise FileNotFoundError(f"No SAE params found for layer_{layer}")
        info = inspect_sae(sae_path)
        validate_model_for_sae(model, layer=info.layer, sae_d_in=info.d_in)
        saes[layer] = JumpReLUSAE(sae_path, device=device, dtype=dtype)
        layer_feature_ids[layer] = [int(f["feature"]) for f in feats]

    token_rows = []
    activity_rows = []
    warnings = []

    for batch in tqdm(list(batch_iter(jobs, args.batch_size)), desc="prompt_sentence_feature_activity"):
        prompts = [job["prompt"] for job in batch]
        encoded_cpu = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_offsets_mapping=True,
        )
        offsets = encoded_cpu.pop("offset_mapping").cpu().numpy()
        input_ids_cpu = encoded_cpu["input_ids"].cpu().numpy()
        attention_cpu = encoded_cpu["attention_mask"].cpu().numpy()
        encoded = encoded_cpu.to(device)

        sentence_indices = []
        for batch_pos, job in enumerate(batch):
            valid_len = int(attention_cpu[batch_pos].sum())
            indices = sentence_token_indices(offsets[batch_pos], valid_len, int(job["sentence_start_char"]), int(job["sentence_end_char"]))
            if not indices:
                warnings.append({"source_id": job.get("source_id", ""), "prompt_variant": job["prompt_variant"], "warning": "no sentence tokens found; possible truncation"})
            sentence_indices.append(indices)

        with torch.no_grad():
            outputs = model(**encoded, output_hidden_states=True, use_cache=False)
            for layer, sae in saes.items():
                feats = feature_by_layer[layer]
                feature_ids = layer_feature_ids[layer]
                hidden = outputs.hidden_states[layer + 1]
                acts = encode_selected_features(sae, hidden, feature_ids).float().cpu().numpy()

                for batch_pos, job in enumerate(batch):
                    sample_construction = str(job["construction"])
                    indices = sentence_indices[batch_pos]
                    if not indices:
                        continue
                    for local_idx, feat in enumerate(feats):
                        if feat["construction"] != sample_construction:
                            continue
                        vals = acts[batch_pos, indices, local_idx]
                        token_count = int(len(indices))
                        active_mask = vals > args.activation_threshold
                        peak_local = int(np.argmax(vals)) if token_count else -1
                        peak_token_index = int(indices[peak_local]) if peak_local >= 0 else -1
                        peak_token_id = int(input_ids_cpu[batch_pos, peak_token_index]) if peak_token_index >= 0 else -1
                        peak_activation = float(vals[peak_local]) if peak_local >= 0 else float("nan")
                        activity_rows.append({
                            "source_id": job.get("source_id", ""),
                            "construction": sample_construction,
                            "construction_name": job.get("construction_name", feat["construction_name"]),
                            "source_condition": job.get("source_condition", ""),
                            "group_id": job.get("group_id", ""),
                            "source_subtype": job.get("source_subtype", ""),
                            "domain": job.get("domain", ""),
                            "sentence": job.get("sentence", ""),
                            "target_span": job.get("target_span", ""),
                            "prompt_family": job["prompt_family"],
                            "prompt_variant": job["prompt_variant"],
                            "order": job["order"],
                            "feature_key": feat["feature_key"],
                            "feature_type": feat["feature_type"],
                            "layer": int(layer),
                            "feature": int(feat["feature"]),
                            "sentence_start_char": int(job["sentence_start_char"]),
                            "sentence_end_char": int(job["sentence_end_char"]),
                            "sentence_token_count": token_count,
                            "active_token_count": int(active_mask.sum()),
                            "active_token_rate": float(active_mask.mean()) if token_count else 0.0,
                            "max_sentence_activation": peak_activation,
                            "mean_sentence_activation": float(vals.mean()) if token_count else 0.0,
                            "sum_sentence_activation": float(vals.sum()) if token_count else 0.0,
                            "peak_sentence_token_rank": peak_local,
                            "peak_token_index_in_prompt": peak_token_index,
                            "peak_token_id": peak_token_id,
                            "peak_token_text": display_token(tokenizer, peak_token_id) if peak_token_id >= 0 else "",
                        })
                        for sent_rank, token_index in enumerate(indices):
                            token_id = int(input_ids_cpu[batch_pos, token_index])
                            token_rows.append({
                                "source_id": job.get("source_id", ""),
                                "construction": sample_construction,
                                "source_condition": job.get("source_condition", ""),
                                "prompt_family": job["prompt_family"],
                                "prompt_variant": job["prompt_variant"],
                                "order": job["order"],
                                "feature_key": feat["feature_key"],
                                "feature_type": feat["feature_type"],
                                "layer": int(layer),
                                "feature": int(feat["feature"]),
                                "sentence_token_rank": int(sent_rank),
                                "token_index_in_prompt": int(token_index),
                                "token_id": token_id,
                                "token_text": display_token(tokenizer, token_id),
                                "activation": float(vals[sent_rank]),
                            })
        del outputs

    token_df = pd.DataFrame(token_rows)
    activity_df = pd.DataFrame(activity_rows)
    token_df.to_csv(out_dir / "selected_feature_prompt_sentence_token_activations.csv", index=False)
    activity_df.to_csv(out_dir / "selected_feature_prompt_sentence_activity.csv", index=False)
    features_df.to_csv(out_dir / "selected_features_checked.csv", index=False)

    by_condition, by_prompt, by_feature = summarize_activity(activity_df, args.activation_threshold)
    by_condition.to_csv(out_dir / "selected_feature_prompt_sentence_activity_by_condition.csv", index=False)
    by_prompt.to_csv(out_dir / "selected_feature_prompt_sentence_activity_by_prompt.csv", index=False)
    by_feature.to_csv(out_dir / "selected_feature_prompt_sentence_activity_overall.csv", index=False)

    top_tokens = (
        token_df.sort_values("activation", ascending=False)
        .groupby(["feature_key", "prompt_family"], dropna=False)
        .head(20)
        .reset_index(drop=True)
    )
    top_tokens.to_csv(out_dir / "selected_feature_prompt_sentence_top_tokens.csv", index=False)

    if warnings:
        pd.DataFrame(warnings).to_csv(out_dir / "warnings.csv", index=False)

    config = {
        "dataset": args.dataset,
        "full_dataset": args.full_dataset,
        "model_dir": args.model_dir,
        "sae_root": args.sae_root,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "activation_threshold": args.activation_threshold,
        "num_samples": int(len(dataset)),
        "num_prompt_jobs": int(len(jobs)),
        "selected_features": SELECTED_FEATURES,
        "sentence_span_policy": "character-offset overlap with the final judged sentence substring only; prompt question/options/few-shot examples are excluded from aggregation",
    }
    (out_dir / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Overall selected-feature activity on sentence tokens only")
    print(by_feature.sort_values(["construction", "layer", "feature"]).to_string(index=False))
    print(f"\nWrote outputs to {out_dir}")
    if warnings:
        print(f"Warnings: {len(warnings)} rows; see warnings.csv")


if __name__ == "__main__":
    main()
