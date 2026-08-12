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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute baseline logprob gaps for single-token choices.")
    parser.add_argument("--dataset", default="/home/s202510009/workspace/sihan/goushi/outputs/pairwise_ablation_dataset/pairwise_ablation_dataset.jsonl")
    parser.add_argument("--model-dir", default="/home/s202510009/workspace/sihan/gemma-2-2b")
    parser.add_argument("--output-dir", default="/home/s202510009/workspace/sihan/goushi/outputs/pairwise_baseline_eval")
    parser.add_argument("--ablation-condition", default="baseline")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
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


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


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
        raise ValueError(f"Choice {text!r} is not one token: {ids}")
    return int(ids[0])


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


def main() -> None:
    args = parse_args()
    if not args.allow_non_compute2 and socket.gethostname() != "compute2":
        raise RuntimeError(f"This script is intended to run on compute2; current host is {socket.gethostname()}")

    rows = [row for row in read_jsonl(args.dataset) if row.get("ablation_condition") == args.ablation_condition]
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError(f"No rows found for ablation_condition={args.ablation_condition}")

    choices = sorted({str(row["answer_text"]) for row in rows} | {str(row["incorrect_text"]) for row in rows})
    tokenizer, model = load_model(args.model_dir, args.device, args.dtype)
    choice_to_id = {choice: one_token_id(tokenizer, choice) for choice in choices}
    choice_ids = [choice_to_id[choice] for choice in choices]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for start in tqdm(range(0, len(rows), args.batch_size), desc=args.ablation_condition):
        batch = rows[start : start + args.batch_size]
        logp_matrix = score_batch(model, tokenizer, [row["prompt"] for row in batch], choice_ids, args.device, args.max_length)
        for row, logps in zip(batch, logp_matrix):
            logp_by_choice = {choice: float(logps[idx]) for idx, choice in enumerate(choices)}
            correct = str(row["answer_text"])
            wrong = str(row["incorrect_text"])
            logp_correct = logp_by_choice[correct]
            logp_wrong = logp_by_choice[wrong]
            result = dict(row)
            result.update(
                {
                    **{f"logp_{choice}": logp_by_choice[choice] for choice in choices},
                    "logp_correct": logp_correct,
                    "logp_wrong": logp_wrong,
                    "logit_gap": logp_correct - logp_wrong,
                    "accuracy": logp_correct > logp_wrong,
                }
            )
            results.append(result)

    df = pd.DataFrame(results)
    df.to_csv(out_dir / f"{args.ablation_condition}_logit_gap.csv", index=False)
    write_jsonl(out_dir / f"{args.ablation_condition}_logit_gap.jsonl", results)

    group_cols = [col for col in ["task_id", "construction", "pair_type", "correct_condition", "incorrect_condition"] if col in df.columns]
    summary = (
        df.groupby(group_cols, dropna=False)
        .agg(
            n=("accuracy", "size"),
            accuracy=("accuracy", "mean"),
            mean_logit_gap=("logit_gap", "mean"),
            median_logit_gap=("logit_gap", "median"),
            mean_logp_correct=("logp_correct", "mean"),
            mean_logp_wrong=("logp_wrong", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(out_dir / f"{args.ablation_condition}_summary.csv", index=False)
    overall = (
        df.groupby(["task_id"], dropna=False)
        .agg(n=("accuracy", "size"), accuracy=("accuracy", "mean"), mean_logit_gap=("logit_gap", "mean"))
        .reset_index()
    )
    overall.to_csv(out_dir / f"{args.ablation_condition}_overall.csv", index=False)
    config = {
        "dataset": args.dataset,
        "model_dir": args.model_dir,
        "ablation_condition": args.ablation_condition,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "device": args.device,
        "dtype": args.dtype,
        "choices": choices,
        "choice_token_ids": choice_to_id,
        "n_rows": len(results),
    }
    (out_dir / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(results)} rows to {out_dir}")
    print(overall.to_string(index=False))


if __name__ == "__main__":
    main()
