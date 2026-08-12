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


CRITERIA = {
    "yue_x_yue_y": "a correlated change between two variables, where a change in one aspect corresponds to a change in another aspect",
    "lian_x_dou_ye_y": "an extreme example, scalar emphasis, or counter-expectation meaning",
    "ba_np_v_le": "the handling or disposal of an object, with the object entering a resulting state",
}

CONSTRUCTION_DISPLAY = {
    "yue_x_yue_y": "越 X 越 Y",
    "lian_x_dou_ye_y": "连 X 都/也 Y",
    "ba_np_v_le": "把 NP V 了",
}

DEMO_CONDITIONS = ["positive", "meaning_control", "form_control", "unrelated"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run English few-shot Yes/No meaning baseline for Chinese sentences.")
    parser.add_argument("--dataset", default="/home/s202510009/workspace/sihan/goushi/dataset/construction_dataset_final.jsonl")
    parser.add_argument("--model-dir", default="/home/s202510009/workspace/sihan/gemma-2-2b")
    parser.add_argument("--output-dir", default="/home/s202510009/workspace/sihan/goushi/outputs/meaning_fewshot_yesno_baseline")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=768)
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


def label(row: dict) -> bool:
    return bool(row["has_constructional_meaning"])


def answer(row: dict) -> str:
    return "Yes" if label(row) else "No"


def choose_demos(rows: list[dict]) -> dict[str, list[dict]]:
    demos = {}
    for construction in sorted(CRITERIA):
        selected = []
        construction_rows = [r for r in rows if r["construction"] == construction]
        for condition in DEMO_CONDITIONS:
            matches = [r for r in construction_rows if r["condition"] == condition]
            if not matches:
                raise ValueError(f"No demo for {construction} {condition}")
            selected.append(sorted(matches, key=lambda r: str(r["id"]))[0])
        demos[construction] = selected
    return demos


def render_prompt(row: dict, demos: list[dict]) -> str:
    construction = row["construction"]
    parts = [
        "Task: Decide whether a Chinese sentence expresses the target meaning.",
        f"Target meaning: {CRITERIA[construction]}.",
        "Answer only Yes or No.",
        "",
        "Examples:",
    ]
    for demo in demos:
        parts.extend([
            f"Sentence: {demo['sentence']}",
            f"Answer: {answer(demo)}",
            "",
        ])
    parts.extend([
        "Now judge this sentence:",
        f"Sentence: {row['sentence']}",
        "Answer:",
    ])
    return "\n".join(parts)


def render_prior_prompt(construction: str, demos: list[dict], prior_sentence: str) -> str:
    row = {"construction": construction, "sentence": prior_sentence, "has_constructional_meaning": False}
    return render_prompt(row, demos)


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


def summarize(df: pd.DataFrame, score_col: str, pred_col: str) -> pd.DataFrame:
    rows = []
    for condition in ["positive", "meaning_control", "form_control", "unrelated"]:
        sub = df[df["source_condition"] == condition]
        rows.append(summary_row(sub, condition, score_col, pred_col))
    rows.append(summary_row(df, "overall", score_col, pred_col))
    return pd.DataFrame(rows)


def summary_row(df: pd.DataFrame, condition: str, score_col: str, pred_col: str) -> dict:
    oriented = df[score_col].where(df["label"], -df[score_col])
    return {
        "source_condition": condition,
        "n": int(len(df)),
        "accuracy": float((df[pred_col] == df["label"]).mean()) if len(df) else float("nan"),
        "mean_yes_score": float(df[score_col].mean()) if len(df) else float("nan"),
        "mean_oriented_gap": float(oriented.mean()) if len(df) else float("nan"),
        "median_oriented_gap": float(oriented.median()) if len(df) else float("nan"),
    }


def main() -> None:
    args = parse_args()
    if not args.allow_non_compute2 and socket.gethostname() != "compute2":
        raise RuntimeError(f"This script is intended to run on compute2; current host is {socket.gethostname()}")
    all_rows = read_jsonl(args.dataset)
    rows = all_rows
    if args.limit is not None:
        rows = rows[: args.limit]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, model = load_model(args.model_dir, args.device, args.dtype)
    choices = ["Yes", "No"]
    choice_ids = [one_token_id(tokenizer, choice) for choice in choices]
    demos_by_construction = choose_demos(all_rows)
    demo_ids = {demo["id"] for demos in demos_by_construction.values() for demo in demos}

    prior_cache = {}
    prior_jobs = []
    for construction, demos in demos_by_construction.items():
        prior_jobs.append((construction, render_prior_prompt(construction, demos, args.prior_sentence)))
    prior_logps = score_batch(model, tokenizer, [p for _, p in prior_jobs], choice_ids, args.device, args.max_length)
    for (construction, prior_prompt), logps in zip(prior_jobs, prior_logps):
        prior_cache[construction] = {
            "prior_prompt": prior_prompt,
            "prior_logp_yes": float(logps[0]),
            "prior_logp_no": float(logps[1]),
        }

    jobs = []
    for row in rows:
        jobs.append((row, render_prompt(row, demos_by_construction[row["construction"]])))

    result_rows = []
    for start in tqdm(range(0, len(jobs), args.batch_size), desc="fewshot_yesno"):
        batch = jobs[start : start + args.batch_size]
        logps = score_batch(model, tokenizer, [p for _, p in batch], choice_ids, args.device, args.max_length)
        for (row, prompt), scores in zip(batch, logps):
            prior = prior_cache[row["construction"]]
            logp_yes = float(scores[0])
            logp_no = float(scores[1])
            raw_score = logp_yes - logp_no
            prior_score = prior["prior_logp_yes"] - prior["prior_logp_no"]
            calibrated_score = raw_score - prior_score
            y = label(row)
            result_rows.append({
                "source_id": row["id"],
                "construction": row["construction"],
                "construction_name": CONSTRUCTION_DISPLAY[row["construction"]],
                "group_id": row.get("group_id", ""),
                "source_condition": row["condition"],
                "source_subtype": row.get("subtype", ""),
                "domain": row.get("domain", ""),
                "sentence": row["sentence"],
                "target_span": row.get("target_span", ""),
                "label": y,
                "answer_text": answer(row),
                "is_demo": row["id"] in demo_ids,
                "logp_yes": logp_yes,
                "logp_no": logp_no,
                "prior_logp_yes": prior["prior_logp_yes"],
                "prior_logp_no": prior["prior_logp_no"],
                "raw_score": raw_score,
                "prior_score": prior_score,
                "calibrated_score": calibrated_score,
                "raw_pred": raw_score > 0,
                "calibrated_pred": calibrated_score > 0,
                "raw_accuracy": (raw_score > 0) == y,
                "calibrated_accuracy": (calibrated_score > 0) == y,
                "prompt": prompt,
                "prior_prompt": prior["prior_prompt"],
            })
    results = pd.DataFrame(result_rows)
    results.to_csv(out_dir / "meaning_fewshot_yesno_results.csv", index=False)

    raw_summary = summarize(results, "raw_score", "raw_pred")
    raw_summary.to_csv(out_dir / "meaning_fewshot_yesno_raw_summary.csv", index=False)
    calibrated_summary = summarize(results, "calibrated_score", "calibrated_pred")
    calibrated_summary.to_csv(out_dir / "meaning_fewshot_yesno_calibrated_summary.csv", index=False)

    by_construction = (
        results.groupby(["construction", "source_condition"], dropna=False)
        .agg(
            n=("source_id", "size"),
            raw_accuracy=("raw_accuracy", "mean"),
            calibrated_accuracy=("calibrated_accuracy", "mean"),
            raw_mean_score=("raw_score", "mean"),
            calibrated_mean_score=("calibrated_score", "mean"),
        )
        .reset_index()
    )
    by_construction.to_csv(out_dir / "meaning_fewshot_yesno_by_construction_condition.csv", index=False)

    config = {
        "dataset": args.dataset,
        "model_dir": args.model_dir,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "device": args.device,
        "dtype": args.dtype,
        "prior_sentence": args.prior_sentence,
        "criteria": CRITERIA,
        "demos": {k: [d["id"] for d in v] for k, v in demos_by_construction.items()},
    }
    (out_dir / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print("RAW")
    print(raw_summary.to_string(index=False))
    print("\nCALIBRATED")
    print(calibrated_summary.to_string(index=False))


if __name__ == "__main__":
    main()
