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
    parser = argparse.ArgumentParser(description="Compute baseline 是/否 logprob gaps for ablation prompts.")
    parser.add_argument("--dataset", default="/home/s202510009/workspace/sihan/goushi/outputs/ablation_dataset/ablation_eval_dataset.jsonl")
    parser.add_argument("--model-dir", default="/home/s202510009/workspace/sihan/gemma-2-2b")
    parser.add_argument("--output-dir", default="/home/s202510009/workspace/sihan/goushi/outputs/baseline_eval")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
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

    model_kwargs = {
        "local_files_only": True,
        "device_map": {"": device} if device != "cpu" else None,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, **model_kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dtype, **model_kwargs)
    model.eval()
    return tokenizer, model


def token_id(tokenizer, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"Expected {text!r} to be one token, got ids={ids}")
    return int(ids[0])


@torch.no_grad()
def score_batch(model, tokenizer, prompts: list[str], yes_id: int, no_id: int, device: str, max_length: int):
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
    return log_probs[:, yes_id].float().cpu().tolist(), log_probs[:, no_id].float().cpu().tolist()


def main() -> None:
    args = parse_args()
    if not args.allow_non_compute2 and socket.gethostname() != "compute2":
        raise RuntimeError(f"This script is intended to run on compute2; current host is {socket.gethostname()}")

    rows = [row for row in read_jsonl(args.dataset) if row.get("ablation_condition") == "baseline"]
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError("No baseline rows found.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, model = load_model(args.model_dir, args.device, args.dtype)
    yes_id = token_id(tokenizer, "是")
    no_id = token_id(tokenizer, "否")

    results = []
    for start in tqdm(range(0, len(rows), args.batch_size), desc="baseline"):
        batch = rows[start : start + args.batch_size]
        prompts = [row["prompt"] for row in batch]
        logp_yes, logp_no = score_batch(model, tokenizer, prompts, yes_id, no_id, args.device, args.max_length)
        for row, lp_yes, lp_no in zip(batch, logp_yes, logp_no):
            correct_key = row.get("answer_text", row["answer_key"])
            wrong_key = row.get("incorrect_text", row["incorrect_key"])
            logp_by_key = {"是": float(lp_yes), "否": float(lp_no)}
            logp_correct = logp_by_key[correct_key]
            logp_wrong = logp_by_key[wrong_key]
            logit_gap = logp_correct - logp_wrong
            results.append(
                {
                    "ablation_id": row["ablation_id"],
                    "task_id": row["task_id"],
                    "task_name": row["task_name"],
                    "construction": row["construction"],
                    "construction_name": row["construction_name"],
                    "source_id": row["source_id"],
                    "group_id": row.get("group_id", ""),
                    "source_condition": row["source_condition"],
                    "source_subtype": row.get("source_subtype", ""),
                    "domain": row.get("domain", ""),
                    "sentence": row["sentence"],
                    "target_span": row.get("target_span", ""),
                    "answer_key": correct_key,
                    "incorrect_key": wrong_key,
                    "answer_text": row["answer_text"],
                    "incorrect_text": row["incorrect_text"],
                    "logp_yes": float(lp_yes),
                    "logp_no": float(lp_no),
                    "logp_correct": float(logp_correct),
                    "logp_wrong": float(logp_wrong),
                    "logit_gap": float(logit_gap),
                    "accuracy": bool(logp_correct > logp_wrong),
                    "prompt": row["prompt"],
                }
            )

    result_df = pd.DataFrame(results)
    result_df.to_csv(out_dir / "baseline_logit_gap.csv", index=False)
    write_jsonl(out_dir / "baseline_logit_gap.jsonl", results)

    summary = (
        result_df.groupby(["task_id", "construction", "source_condition"], dropna=False)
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
    summary.to_csv(out_dir / "baseline_summary.csv", index=False)

    overall = (
        result_df.groupby(["task_id"], dropna=False)
        .agg(n=("accuracy", "size"), accuracy=("accuracy", "mean"), mean_logit_gap=("logit_gap", "mean"))
        .reset_index()
    )
    overall.to_csv(out_dir / "baseline_overall.csv", index=False)

    config = {
        "dataset": args.dataset,
        "model_dir": args.model_dir,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "device": args.device,
        "dtype": args.dtype,
        "choice_token_ids": {"是": yes_id, "否": no_id},
        "n_rows": len(results),
    }
    (out_dir / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote {len(results)} rows to {out_dir / 'baseline_logit_gap.csv'}")
    print(overall.to_string(index=False))


if __name__ == "__main__":
    main()
