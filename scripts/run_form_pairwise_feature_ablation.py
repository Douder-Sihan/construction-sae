#!/usr/bin/env python
from __future__ import annotations

import argparse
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
from goushi_sae.sae import find_sae_param_files, inspect_sae
from scripts.run_form_feature_ablation import FORM_TARGETS
from scripts.run_meaning_feature_ablation import (
    DEFAULT_ABLATIONS as MEANING_DEFAULT_ABLATIONS,
    SELECTED_FEATURES,
    HookManager,
    LayerAblator,
    batch_iter,
    build_feature_plans,
    one_token_id,
    read_jsonl,
    sentence_token_indices,
    summarize_with_deltas,
)

CONSTRUCTION_NAMES = {k: v["construction_name"] for k, v in SELECTED_FEATURES.items()}
ORDERS = [
    {"order": "positive_A_form_B", "A": "positive", "B": "form_control", "correct": "A"},
    {"order": "form_A_positive_B", "A": "form_control", "B": "positive", "correct": "B"},
]
METHODS = ["zh_pairwise", "en_pairwise"]
DEFAULT_ABLATIONS = MEANING_DEFAULT_ABLATIONS + ["clean_plus_form", "random_same_layer_clean_plus_form"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run pairwise form-recognition SAE feature ablation.")
    parser.add_argument("--full-dataset", default="/home/s202510009/workspace/sihan/goushi/dataset/construction_dataset_final.jsonl")
    parser.add_argument("--model-dir", default="/home/s202510009/workspace/sihan/gemma-2-2b")
    parser.add_argument("--sae-root", default="/home/s202510009/workspace/sihan/gemma-scope-2b-pt-res")
    parser.add_argument("--output-dir", default="/home/s202510009/workspace/sihan/goushi/outputs/form_pairwise_feature_ablation")
    parser.add_argument("--ablation", nargs="*", default=DEFAULT_ABLATIONS)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--limit-per-construction", type=int, default=None)
    parser.add_argument("--ablate-side", default="both", choices=["both", "positive", "form_control"])
    parser.add_argument("--allow-non-compute2", action="store_true")
    return parser.parse_args()


def build_pair_dataset(full_rows: list[dict], limit_per_construction: int | None = None) -> pd.DataFrame:
    df = pd.DataFrame(full_rows)
    df = df[df["condition"].isin(["positive", "form_control"])].copy()
    rows = []
    for (construction, group_id), sub in df.groupby(["construction", "group_id"]):
        pos = sub[sub["condition"] == "positive"]
        form = sub[sub["condition"] == "form_control"]
        if pos.empty or form.empty:
            continue
        pos = pos.sort_values("id").iloc[0]
        form = form.sort_values("id").iloc[0]
        rows.append({
            "pair_id": f"{construction}::{group_id}",
            "construction": construction,
            "construction_name": CONSTRUCTION_NAMES[construction],
            "group_id": group_id,
            "positive_id": pos["id"],
            "form_control_id": form["id"],
            "positive_sentence": pos["sentence"],
            "form_control_sentence": form["sentence"],
            "positive_target_span": pos.get("target_span", ""),
            "form_control_target_span": form.get("target_span", ""),
            "positive_subtype": pos.get("subtype", ""),
            "form_control_subtype": form.get("subtype", ""),
            "domain": pos.get("domain", form.get("domain", "")),
            "source_condition": "positive_vs_form_control",
            "label": "positive",
        })
    out = pd.DataFrame(rows).sort_values(["construction", "group_id"]).reset_index(drop=True)
    if limit_per_construction is not None:
        out = out.groupby("construction", group_keys=False, sort=False).head(limit_per_construction).reset_index(drop=True)
    return out


def locate_labeled_sentence(prompt: str, label: str, sentence: str) -> tuple[int, int]:
    needle = f"{label}. {sentence}"
    pos = prompt.find(needle)
    if pos < 0:
        raise ValueError(f"Could not locate {label} sentence: {sentence[:80]}")
    start = pos + len(f"{label}. ")
    return start, start + len(sentence)


def render_zh_pair(row: dict, order: dict) -> tuple[str, list[dict]]:
    sentences = {
        "positive": row["positive_sentence"],
        "form_control": row["form_control_sentence"],
    }
    prompt = (
        f"目标形式模板：{row['construction_name']}\n"
        "问题：下面哪一句使用了这个完整形式模板？只出现部分构式标记但不构成完整模板时，不算符合。\n"
        f"A. {sentences[order['A']]}\n"
        f"B. {sentences[order['B']]}\n"
        "答案："
    )
    spans = []
    for label in ["A", "B"]:
        condition = order[label]
        start, end = locate_labeled_sentence(prompt, label, sentences[condition])
        spans.append({"condition": condition, "start": start, "end": end})
    return prompt, spans


def render_en_pair(row: dict, order: dict) -> tuple[str, list[dict]]:
    sentences = {
        "positive": row["positive_sentence"],
        "form_control": row["form_control_sentence"],
    }
    target = FORM_TARGETS[row["construction"]]
    prompt = (
        f"Target form template: {target}\n"
        "Question: Which sentence uses the complete target surface template? "
        "Partial marker overlap does not count.\n"
        f"A. {sentences[order['A']]}\n"
        f"B. {sentences[order['B']]}\n"
        "Answer:"
    )
    spans = []
    for label in ["A", "B"]:
        condition = order[label]
        start, end = locate_labeled_sentence(prompt, label, sentences[condition])
        spans.append({"condition": condition, "start": start, "end": end})
    return prompt, spans


def build_prompt_jobs(dataset: pd.DataFrame) -> list[dict]:
    jobs = []
    for _, sample in dataset.iterrows():
        row = sample.to_dict()
        for order in ORDERS:
            prompt, spans = render_zh_pair(row, order)
            jobs.append({
                **row,
                "method": "zh_pairwise",
                "prompt_variant": f"zh_pairwise_{order['order']}",
                "order": order["order"],
                "correct_key": order["correct"],
                "wrong_key": "B" if order["correct"] == "A" else "A",
                "prompt": prompt,
                "sentence_spans": spans,
            })
        for order in ORDERS:
            prompt, spans = render_en_pair(row, order)
            jobs.append({
                **row,
                "method": "en_pairwise",
                "prompt_variant": f"en_pairwise_{order['order']}",
                "order": order["order"],
                "correct_key": order["correct"],
                "wrong_key": "B" if order["correct"] == "A" else "A",
                "prompt": prompt,
                "sentence_spans": spans,
            })
    return jobs


def selected_token_indices(offsets, valid_len: int, spans: list[dict], ablate_side: str) -> list[int]:
    token_set = set()
    for span in spans:
        if ablate_side != "both" and span["condition"] != ablate_side:
            continue
        for idx in sentence_token_indices(offsets, valid_len, int(span["start"]), int(span["end"])):
            token_set.add(idx)
    return sorted(token_set)


def plans_for_pair_batch(batch: list[dict], token_indices: list[list[int]], ablation_name: str, feature_plans: dict, layers: list[int]) -> dict[int, list[dict]]:
    by_layer = {layer: [] for layer in layers}
    for job, tok_idx in zip(batch, token_indices):
        construction = str(job["construction"])
        specs = feature_plans[construction][ablation_name]
        layer_to_features = defaultdict(list)
        for spec in specs:
            layer_to_features[int(spec["layer"])].append(int(spec["feature"]))
        for layer in layers:
            by_layer[layer].append({"token_indices": tok_idx, "features": layer_to_features.get(layer, [])})
    return by_layer


@torch.no_grad()
def score_jobs(model, tokenizer, jobs: list[dict], args, choice_ids: dict[str, int], hook_manager: HookManager | None, ablation_name: str, feature_plans: dict, layers: list[int]) -> pd.DataFrame:
    rows = []
    for batch in tqdm(list(batch_iter(jobs, args.batch_size)), desc=ablation_name):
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
        attention_cpu = encoded_cpu["attention_mask"].cpu().numpy()
        batch_token_indices = []
        for batch_pos, job in enumerate(batch):
            valid_len = int(attention_cpu[batch_pos].sum())
            batch_token_indices.append(selected_token_indices(offsets[batch_pos], valid_len, job["sentence_spans"], args.ablate_side))
        encoded = encoded_cpu.to(args.device)
        if hook_manager is not None:
            hook_manager.current_plans = plans_for_pair_batch(batch, batch_token_indices, ablation_name, feature_plans, layers)
        outputs = model(**encoded, use_cache=False)
        valid_lengths = encoded["attention_mask"].sum(dim=1) - 1
        batch_idx = torch.arange(encoded["input_ids"].shape[0], device=encoded["input_ids"].device)
        logits = outputs.logits[batch_idx, valid_lengths]
        log_probs = torch.log_softmax(logits, dim=-1).float().cpu().numpy()
        for batch_pos, job in enumerate(batch):
            logp_a = float(log_probs[batch_pos, choice_ids["A"]])
            logp_b = float(log_probs[batch_pos, choice_ids["B"]])
            logp_correct = logp_a if job["correct_key"] == "A" else logp_b
            logp_wrong = logp_b if job["correct_key"] == "A" else logp_a
            rows.append({
                "pair_id": job["pair_id"],
                "construction": job["construction"],
                "construction_name": job["construction_name"],
                "group_id": job["group_id"],
                "positive_id": job["positive_id"],
                "form_control_id": job["form_control_id"],
                "source_condition": job["source_condition"],
                "method": job["method"],
                "prompt_variant": job["prompt_variant"],
                "order": job["order"],
                "correct_key": job["correct_key"],
                "logp_A": logp_a,
                "logp_B": logp_b,
                "logp_correct": logp_correct,
                "logp_wrong": logp_wrong,
                "prompt_logit_gap": logp_correct - logp_wrong,
                "num_ablated_tokens": len(batch_token_indices[batch_pos]),
            })
        del outputs
    if hook_manager is not None:
        hook_manager.current_plans = {}
    return pd.DataFrame(rows)


def scores_to_predictions(score_df: pd.DataFrame) -> pd.DataFrame:
    meta_cols = [
        "pair_id",
        "construction",
        "construction_name",
        "group_id",
        "positive_id",
        "form_control_id",
        "source_condition",
    ]
    meta = score_df[meta_cols].drop_duplicates("pair_id")
    out = meta.copy()
    for method in METHODS:
        sub = score_df[score_df["method"] == method].groupby("pair_id", dropna=False)["prompt_logit_gap"].mean().reset_index()
        sub = sub.rename(columns={"prompt_logit_gap": f"{method}_logit_gap"})
        out = out.merge(sub, on="pair_id", how="left")
    gap_cols = [f"{method}_logit_gap" for method in METHODS]
    out["ensemble_score"] = out[gap_cols].mean(axis=1)
    out["ensemble_prob"] = 1 / (1 + np.exp(-out["ensemble_score"].to_numpy(float)))
    out["ensemble_pred"] = np.where(out["ensemble_score"] > 0, "positive", "form_control")
    out["accuracy"] = out["ensemble_score"] > 0
    out["logit_gap"] = out["ensemble_score"]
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
    dataset = build_pair_dataset(full_rows, args.limit_per_construction)
    if args.limit is not None:
        dataset = dataset.head(args.limit).copy()
    dataset.to_csv(out_dir / "form_pairwise_eval_dataset.csv", index=False)
    with (out_dir / "form_pairwise_eval_dataset.jsonl").open("w", encoding="utf-8") as f:
        for record in dataset.to_dict(orient="records"):
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    jobs = build_prompt_jobs(dataset)

    tokenizer, model = load_local_gemma(args.model_dir, device=args.device, torch_dtype=args.dtype)
    tokenizer.padding_side = "right"
    choice_ids = {choice: one_token_id(tokenizer, choice) for choice in ["A", "B"]}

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
        pred = scores_to_predictions(score_df)
        pred["ablation"] = ablation_name
        if ablation_name == "baseline":
            baseline_pred = pred[["pair_id", "ensemble_score", "ensemble_prob", "ensemble_pred", "accuracy", "logit_gap"]].rename(columns={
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
    predictions = predictions.merge(baseline_pred, on="pair_id", how="left")
    predictions["delta_accuracy"] = predictions["accuracy"].astype(float) - predictions["baseline_accuracy"].astype(float)
    predictions["delta_logit_gap"] = predictions["logit_gap"] - predictions["baseline_logit_gap"]
    predictions.to_csv(out_dir / "ablation_predictions.csv", index=False)
    pd.concat(all_method_scores, ignore_index=True).to_csv(out_dir / "ablation_method_prompt_scores.csv", index=False)

    non_baseline = predictions[predictions["ablation"] != "baseline"].copy()
    rng = np.random.default_rng(args.seed + 1000)
    summarize_with_deltas(non_baseline, rng, args.bootstrap_samples, ["ablation"]).to_csv(out_dir / "ablation_summary_overall.csv", index=False)
    summarize_with_deltas(non_baseline, rng, args.bootstrap_samples, ["ablation", "construction"]).to_csv(out_dir / "ablation_summary_by_construction.csv", index=False)

    config = {
        "task": "form_recognition_pairwise",
        "dataset_source": args.full_dataset,
        "model_dir": args.model_dir,
        "sae_root": args.sae_root,
        "label_definition": "For each group, choose the positive sentence over its form_control counterpart. Form_control has partial markers but is not the target template.",
        "ablation_scope": f"{args.ablate_side} candidate sentence tokens only, located by character offsets; prompt questions/options are not ablated",
        "ablation_method": "SAE feature removal: hidden_state -= activation(feature) * W_dec[feature] at the selected SAE layer output",
        "methods": METHODS,
        "requested_ablations": requested,
        "selected_features": SELECTED_FEATURES,
        "random_same_layer_features": random_map,
        "bootstrap_samples": args.bootstrap_samples,
        "seed": args.seed,
        "ablate_side": args.ablate_side,
        "num_pairs": int(len(dataset)),
        "num_prompt_jobs": int(len(jobs)),
    }
    (out_dir / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Dataset counts")
    print(dataset.groupby("construction").size().to_string())
    print("\nBaseline")
    print(predictions[predictions["ablation"] == "baseline"].groupby("construction").agg(n=("pair_id", "size"), accuracy=("accuracy", "mean"), mean_logit_gap=("logit_gap", "mean")).to_string())
    print("\nOverall ablation summary")
    print(pd.read_csv(out_dir / "ablation_summary_overall.csv").to_string(index=False))
    print(f"\nWrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
