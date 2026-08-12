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

SEMANTIC_DESCRIPTIONS = {
    "yue_x_yue_y": "两个程度、数量或状态沿同一方向联动变化，前一方面的变化会对应后一方面的变化",
    "lian_x_dou_ye_y": "用一个极端或最低可能的例子来强调某个判断同样成立",
    "ba_np_v_le": "某个对象受到动作处置，并由此产生结果、完成或状态变化",
}

PROMPT_VARIANTS = [
    {
        "prompt_variant": "ab_with_construction_name",
        "answer_mode": "ab",
        "uses_construction_name": True,
        "description": "A/B choice, explicitly names the construction.",
    },
    {
        "prompt_variant": "yesno_with_construction_name",
        "answer_mode": "yesno",
        "uses_construction_name": True,
        "description": "Direct yes/no answer, explicitly names the construction.",
    },
    {
        "prompt_variant": "ab_semantic_description_no_form",
        "answer_mode": "ab",
        "uses_construction_name": False,
        "description": "A/B choice, avoids construction name and describes meaning only.",
    },
    {
        "prompt_variant": "yesno_semantic_description_no_form",
        "answer_mode": "yesno",
        "uses_construction_name": False,
        "description": "Direct yes/no answer, avoids construction name and describes meaning only.",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate label-prior calibrated meaning-judgment baselines.")
    parser.add_argument("--dataset", default="/home/s202510009/workspace/sihan/goushi/dataset/construction_dataset_final.jsonl")
    parser.add_argument("--model-dir", default="/home/s202510009/workspace/sihan/gemma-2-2b")
    parser.add_argument("--output-dir", default="/home/s202510009/workspace/sihan/goushi/outputs/meaning_prompt_calibrated")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--prior-text", default="N/A")
    parser.add_argument("--prior-mode", default="label_only", choices=["label_only", "content_free"])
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


def label_for_row(row: dict) -> bool:
    return bool(row["has_constructional_meaning"])


def criterion_for(row_or_construction: dict | str, variant: dict) -> str:
    construction = row_or_construction if isinstance(row_or_construction, str) else row_or_construction["construction"]
    if variant["uses_construction_name"]:
        return f"表达了“{CONSTRUCTION_DISPLAY[construction]}”的构式意义"
    return f"表达了以下语义关系：{SEMANTIC_DESCRIPTIONS[construction]}"


def render_prompt(sentence: str, criterion: str, answer_mode: str) -> str:
    if answer_mode == "ab":
        return (
            f"请判断下面句子是否{criterion}。\n"
            f"句子：{sentence}\n"
            "A. 是\n"
            "B. 否\n"
            "答案："
        )
    if answer_mode == "yesno":
        return (
            f"请判断下面句子是否{criterion}。\n"
            f"句子：{sentence}\n"
            "请只回答“是”或“否”。\n"
            "答案："
        )
    raise ValueError(f"Unknown answer mode: {answer_mode}")


def answer_pair(row: dict, variant: dict) -> tuple[str, str]:
    yes = label_for_row(row)
    if variant["answer_mode"] == "ab":
        return ("A", "B") if yes else ("B", "A")
    if variant["answer_mode"] == "yesno":
        return ("是", "否") if yes else ("否", "是")
    raise ValueError(f"Unknown answer mode: {variant['answer_mode']}")


def make_prompt(row: dict, variant: dict) -> tuple[str, str, str]:
    prompt = render_prompt(row["sentence"], criterion_for(row, variant), variant["answer_mode"])
    answer, wrong = answer_pair(row, variant)
    return prompt, answer, wrong


def make_label_only_prior_prompt(variant: dict) -> str:
    if variant["answer_mode"] == "ab":
        return "A. 是\nB. 否\n答案："
    if variant["answer_mode"] == "yesno":
        return "请只回答“是”或“否”。\n答案："
    raise ValueError(f"Unknown answer mode: {variant['answer_mode']}")


def make_prior_prompt(construction: str, variant: dict, prior_text: str, prior_mode: str) -> str:
    if prior_mode == "label_only":
        return make_label_only_prior_prompt(variant)
    if prior_mode == "content_free":
        return render_prompt(prior_text, criterion_for(construction, variant), variant["answer_mode"])
    raise ValueError(f"Unknown prior mode: {prior_mode}")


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


def build_prior_cache(rows: list[dict], variant: dict, tokenizer, model, args: argparse.Namespace) -> dict[tuple[str, str], dict[str, float]]:
    choices = ["A", "B"] if variant["answer_mode"] == "ab" else ["是", "否"]
    choice_ids = [one_token_id(tokenizer, choice) for choice in choices]
    constructions = sorted({row["construction"] for row in rows})
    prompts = [make_prior_prompt(construction, variant, args.prior_text, args.prior_mode) for construction in constructions]
    logp_matrix = score_batch(model, tokenizer, prompts, choice_ids, args.device, args.max_length)
    cache = {}
    for construction, prompt, logps in zip(constructions, prompts, logp_matrix):
        cache[(variant["prompt_variant"], construction)] = {
            "prior_prompt": prompt,
            **{f"prior_logp_{choice}": float(logps[idx]) for idx, choice in enumerate(choices)},
        }
    return cache


def evaluate_variant(rows: list[dict], variant: dict, tokenizer, model, args: argparse.Namespace) -> pd.DataFrame:
    choices = ["A", "B"] if variant["answer_mode"] == "ab" else ["是", "否"]
    choice_ids = [one_token_id(tokenizer, choice) for choice in choices]
    prior_cache = build_prior_cache(rows, variant, tokenizer, model, args)
    examples = []
    for row in rows:
        prompt, answer, wrong = make_prompt(row, variant)
        examples.append((row, prompt, answer, wrong))

    results = []
    for start in tqdm(range(0, len(examples), args.batch_size), desc=variant["prompt_variant"]):
        batch = examples[start : start + args.batch_size]
        logp_matrix = score_batch(model, tokenizer, [item[1] for item in batch], choice_ids, args.device, args.max_length)
        for (row, prompt, answer, wrong), logps in zip(batch, logp_matrix):
            logp_by_choice = {choice: float(logps[idx]) for idx, choice in enumerate(choices)}
            prior = prior_cache[(variant["prompt_variant"], row["construction"])]

            logp_correct = logp_by_choice[answer]
            logp_wrong = logp_by_choice[wrong]
            prior_logp_correct = prior[f"prior_logp_{answer}"]
            prior_logp_wrong = prior[f"prior_logp_{wrong}"]
            logit_gap = logp_correct - logp_wrong
            prior_logit_gap = prior_logp_correct - prior_logp_wrong
            calibrated_logit_gap = logit_gap - prior_logit_gap

            result = {
                "prompt_variant": variant["prompt_variant"],
                "answer_mode": variant["answer_mode"],
                "uses_construction_name": variant["uses_construction_name"],
                "task_id": "meaning_judgment",
                "construction": row["construction"],
                "construction_name": CONSTRUCTION_DISPLAY[row["construction"]],
                "source_id": row["id"],
                "group_id": row.get("group_id", ""),
                "source_condition": row["condition"],
                "source_subtype": row.get("subtype", ""),
                "domain": row.get("domain", ""),
                "sentence": row["sentence"],
                "target_span": row.get("target_span", ""),
                "has_constructional_meaning": bool(row["has_constructional_meaning"]),
                "answer_text": answer,
                "incorrect_text": wrong,
                "logp_correct": logp_correct,
                "logp_wrong": logp_wrong,
                "prior_logp_correct": prior_logp_correct,
                "prior_logp_wrong": prior_logp_wrong,
                "logit_gap": logit_gap,
                "prior_logit_gap": prior_logit_gap,
                "calibrated_logit_gap": calibrated_logit_gap,
                "accuracy": logit_gap > 0,
                "calibrated_accuracy": calibrated_logit_gap > 0,
                "prompt": prompt,
                "prior_prompt": prior["prior_prompt"],
            }
            for choice in choices:
                result[f"logp_{choice}"] = logp_by_choice[choice]
                result[f"prior_logp_{choice}"] = prior[f"prior_logp_{choice}"]
            results.append(result)
    return pd.DataFrame(results)


def summarize(results: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    return (
        results.groupby(group_cols, dropna=False)
        .agg(
            n=("calibrated_accuracy", "size"),
            raw_accuracy=("accuracy", "mean"),
            calibrated_accuracy=("calibrated_accuracy", "mean"),
            raw_mean_logit_gap=("logit_gap", "mean"),
            prior_mean_logit_gap=("prior_logit_gap", "mean"),
            calibrated_mean_logit_gap=("calibrated_logit_gap", "mean"),
            calibrated_median_logit_gap=("calibrated_logit_gap", "median"),
        )
        .reset_index()
    )


def main() -> None:
    args = parse_args()
    if not args.allow_non_compute2 and socket.gethostname() != "compute2":
        raise RuntimeError(f"This script is intended to run on compute2; current host is {socket.gethostname()}")
    rows = read_jsonl(args.dataset)
    if args.limit is not None:
        rows = rows[: args.limit]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, model = load_model(args.model_dir, args.device, args.dtype)
    frames = []
    for variant in PROMPT_VARIANTS:
        frames.append(evaluate_variant(rows, variant, tokenizer, model, args))
    results = pd.concat(frames, ignore_index=True)
    results.to_csv(out_dir / "meaning_prompt_calibrated_results.csv", index=False)

    summary = summarize(results, ["prompt_variant", "answer_mode", "uses_construction_name"])
    summary = summary.sort_values(["calibrated_accuracy", "calibrated_mean_logit_gap"], ascending=False)
    summary.to_csv(out_dir / "meaning_prompt_calibrated_summary.csv", index=False)

    by_condition = summarize(results, ["prompt_variant", "construction", "source_condition"])
    by_condition.to_csv(out_dir / "meaning_prompt_calibrated_by_condition.csv", index=False)

    by_answer = summarize(results, ["prompt_variant", "answer_text"])
    by_answer.to_csv(out_dir / "meaning_prompt_calibrated_by_answer.csv", index=False)

    config = {
        "dataset": args.dataset,
        "model_dir": args.model_dir,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "device": args.device,
        "dtype": args.dtype,
        "prior_text": args.prior_text,
        "prior_mode": args.prior_mode,
        "variants": PROMPT_VARIANTS,
    }
    (out_dir / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
