#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import socket
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


CONSTRUCTION_DISPLAY = {
    "yue_x_yue_y": "越 X 越 Y",
    "lian_x_dou_ye_y": "连 X 都/也 Y",
    "ba_np_v_le": "把 NP V 了",
}

MEANING_DESCRIPTIONS = {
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

ORDERS = [
    {"order": "yes_A_no_B", "A": "yes", "B": "no"},
    {"order": "no_A_yes_B", "A": "no", "B": "yes"},
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run order-swapped, prior-calibrated single-sample meaning baseline.")
    parser.add_argument("--dataset", default="/home/s202510009/workspace/sihan/goushi/dataset/construction_dataset_final.jsonl")
    parser.add_argument("--model-dir", default="/home/s202510009/workspace/sihan/gemma-2-2b")
    parser.add_argument("--output-dir", default="/home/s202510009/workspace/sihan/goushi/outputs/meaning_order_calibrated_baseline_en_prompt")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--prior-sentence", default="[content omitted]")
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


def load_model(model_dir: str, device: str, dtype_name: str):
    dtype = getattr(torch, dtype_name)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {"local_files_only": True, "device_map": {"": device} if device != "cpu" else None}
    try:
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dtype, **kwargs)
    model.eval()
    return tokenizer, model


def one_token_id(tokenizer, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"{text!r} is not one token: {ids}")
    return int(ids[0])


def render_prompt(sentence: str, construction: str, order: dict) -> str:
    desc = MEANING_DESCRIPTIONS[construction]
    return (
        f"Sentence: {sentence}\n"
        "Question: Which description better fits this sentence?\n"
        f"A. {desc[order['A']]}\n"
        f"B. {desc[order['B']]}\n"
        "Answer:"
    )


def correct_option(row: dict, order: dict) -> str:
    target = "yes" if bool(row["has_constructional_meaning"]) else "no"
    if order["A"] == target:
        return "A"
    if order["B"] == target:
        return "B"
    raise ValueError(f"Order does not contain target {target}: {order}")


@torch.no_grad()
def score_batch(model, tokenizer, prompts: list[str], choice_ids: list[int], device: str, max_length: int):
    encoded = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    ).to(device)
    outputs = model(**encoded, use_cache=False)
    lengths = encoded["attention_mask"].sum(dim=1) - 1
    batch_idx = torch.arange(encoded["input_ids"].shape[0], device=encoded["input_ids"].device)
    next_logits = outputs.logits[batch_idx, lengths]
    log_probs = torch.log_softmax(next_logits, dim=-1)
    return log_probs[:, choice_ids].float().cpu().numpy()


def build_prior_cache(rows: list[dict], tokenizer, model, choice_ids: list[int], args: argparse.Namespace) -> dict[tuple[str, str], dict]:
    constructions = sorted({row["construction"] for row in rows})
    jobs = []
    for construction in constructions:
        for order in ORDERS:
            prompt = render_prompt(args.prior_sentence, construction, order)
            jobs.append((construction, order["order"], prompt))
    logp_matrix = score_batch(model, tokenizer, [job[2] for job in jobs], choice_ids, args.device, args.max_length)
    cache = {}
    for (construction, order_name, prompt), logps in zip(jobs, logp_matrix):
        cache[(construction, order_name)] = {
            "prior_prompt": prompt,
            "prior_logp_A": float(logps[0]),
            "prior_logp_B": float(logps[1]),
        }
    return cache


def evaluate(rows: list[dict], tokenizer, model, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    choices = ["A", "B"]
    choice_ids = [one_token_id(tokenizer, choice) for choice in choices]
    prior_cache = build_prior_cache(rows, tokenizer, model, choice_ids, args)

    jobs = []
    for row in rows:
        for order in ORDERS:
            prompt = render_prompt(row["sentence"], row["construction"], order)
            answer = correct_option(row, order)
            wrong = "B" if answer == "A" else "A"
            jobs.append((row, order, prompt, answer, wrong))

    order_rows = []
    for start in tqdm(range(0, len(jobs), args.batch_size), desc="order_swapped_meaning_baseline"):
        batch = jobs[start : start + args.batch_size]
        logp_matrix = score_batch(model, tokenizer, [item[2] for item in batch], choice_ids, args.device, args.max_length)
        for (row, order, prompt, answer, wrong), logps in zip(batch, logp_matrix):
            logp_by_choice = {"A": float(logps[0]), "B": float(logps[1])}
            prior = prior_cache[(row["construction"], order["order"])]
            logp_correct = logp_by_choice[answer]
            logp_wrong = logp_by_choice[wrong]
            prior_logp_correct = prior[f"prior_logp_{answer}"]
            prior_logp_wrong = prior[f"prior_logp_{wrong}"]
            raw_gap = logp_correct - logp_wrong
            prior_gap = prior_logp_correct - prior_logp_wrong
            calibrated_gap = raw_gap - prior_gap
            order_rows.append(
                {
                    "source_id": row["id"],
                    "construction": row["construction"],
                    "construction_name": CONSTRUCTION_DISPLAY[row["construction"]],
                    "group_id": row.get("group_id", ""),
                    "source_condition": row["condition"],
                    "source_subtype": row.get("subtype", ""),
                    "domain": row.get("domain", ""),
                    "sentence": row["sentence"],
                    "target_span": row.get("target_span", ""),
                    "has_constructional_meaning": bool(row["has_constructional_meaning"]),
                    "order": order["order"],
                    "option_A_meaning": order["A"],
                    "option_B_meaning": order["B"],
                    "correct_option": answer,
                    "wrong_option": wrong,
                    "logp_A": logp_by_choice["A"],
                    "logp_B": logp_by_choice["B"],
                    "prior_logp_A": prior["prior_logp_A"],
                    "prior_logp_B": prior["prior_logp_B"],
                    "logp_correct": logp_correct,
                    "logp_wrong": logp_wrong,
                    "prior_logp_correct": prior_logp_correct,
                    "prior_logp_wrong": prior_logp_wrong,
                    "raw_logit_gap": raw_gap,
                    "prior_logit_gap": prior_gap,
                    "calibrated_logit_gap": calibrated_gap,
                    "raw_accuracy": raw_gap > 0,
                    "calibrated_accuracy": calibrated_gap > 0,
                    "prompt": prompt,
                    "prior_prompt": prior["prior_prompt"],
                }
            )
    order_df = pd.DataFrame(order_rows)

    group_cols = [
        "source_id",
        "construction",
        "construction_name",
        "group_id",
        "source_condition",
        "source_subtype",
        "domain",
        "sentence",
        "target_span",
        "has_constructional_meaning",
    ]
    sample_df = (
        order_df.groupby(group_cols, dropna=False)
        .agg(
            n_orders=("order", "size"),
            raw_logit_gap=("raw_logit_gap", "mean"),
            prior_logit_gap=("prior_logit_gap", "mean"),
            calibrated_logit_gap=("calibrated_logit_gap", "mean"),
            mean_logp_correct=("logp_correct", "mean"),
            mean_logp_wrong=("logp_wrong", "mean"),
            mean_prior_logp_correct=("prior_logp_correct", "mean"),
            mean_prior_logp_wrong=("prior_logp_wrong", "mean"),
        )
        .reset_index()
    )
    sample_df["raw_accuracy"] = sample_df["raw_logit_gap"] > 0
    sample_df["calibrated_accuracy"] = sample_df["calibrated_logit_gap"] > 0

    summary = summarize(sample_df)
    return order_df, sample_df, summary


def summarize(sample_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    condition_order = ["positive", "meaning_control", "form_control", "unrelated"]
    for condition in condition_order:
        sub = sample_df[sample_df["source_condition"] == condition]
        rows.append(summarize_subset(sub, condition))
    rows.append(summarize_subset(sample_df, "overall"))
    return pd.DataFrame(rows)


def summarize_subset(df: pd.DataFrame, label: str) -> dict:
    return {
        "source_condition": label,
        "n": int(len(df)),
        "raw_accuracy": float(df["raw_accuracy"].mean()) if len(df) else float("nan"),
        "calibrated_accuracy": float(df["calibrated_accuracy"].mean()) if len(df) else float("nan"),
        "raw_mean_logit_gap": float(df["raw_logit_gap"].mean()) if len(df) else float("nan"),
        "prior_mean_logit_gap": float(df["prior_logit_gap"].mean()) if len(df) else float("nan"),
        "calibrated_mean_logit_gap": float(df["calibrated_logit_gap"].mean()) if len(df) else float("nan"),
        "calibrated_median_logit_gap": float(df["calibrated_logit_gap"].median()) if len(df) else float("nan"),
    }


def main() -> None:
    args = parse_args()
    if not args.allow_non_compute2 and socket.gethostname() != "compute2":
        raise RuntimeError(f"This script is intended to run on compute2; current host is {socket.gethostname()}")
    rows = read_jsonl(args.dataset)
    if args.limit is not None:
        rows = rows[: args.limit]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, model = load_model(args.model_dir, args.device, args.dtype)
    order_df, sample_df, summary = evaluate(rows, tokenizer, model, args)

    order_df.to_csv(output_dir / "meaning_order_calibrated_order_level.csv", index=False)
    sample_df.to_csv(output_dir / "meaning_order_calibrated_sample_level.csv", index=False)
    summary.to_csv(output_dir / "meaning_order_calibrated_summary.csv", index=False)

    by_construction_condition = (
        sample_df.groupby(["construction", "source_condition"], dropna=False)
        .agg(
            n=("source_id", "size"),
            raw_accuracy=("raw_accuracy", "mean"),
            calibrated_accuracy=("calibrated_accuracy", "mean"),
            raw_mean_logit_gap=("raw_logit_gap", "mean"),
            prior_mean_logit_gap=("prior_logit_gap", "mean"),
            calibrated_mean_logit_gap=("calibrated_logit_gap", "mean"),
            calibrated_median_logit_gap=("calibrated_logit_gap", "median"),
        )
        .reset_index()
    )
    by_construction_condition.to_csv(output_dir / "meaning_order_calibrated_by_construction_condition.csv", index=False)

    config = {
        "dataset": args.dataset,
        "model_dir": args.model_dir,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "device": args.device,
        "dtype": args.dtype,
        "prior_sentence": args.prior_sentence,
        "orders": ORDERS,
        "prompt_language": "en",
        "meaning_descriptions": MEANING_DESCRIPTIONS,
    }
    (output_dir / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
