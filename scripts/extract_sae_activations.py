#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from goushi_sae.data import read_jsonl, rows_to_metadata
from goushi_sae.modeling import load_local_gemma, validate_model_for_sae
from goushi_sae.sae import JumpReLUSAE, find_sae_param_files, inspect_sae


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract pooled SAE feature activations.")
    parser.add_argument("--dataset", default="/home/s202510009/workspace/sihan/goushi/dataset/construction_dataset_final.jsonl")
    parser.add_argument("--model-dir", default="/home/s202510009/workspace/sihan/gemma-2b")
    parser.add_argument("--sae-root", default="/home/s202510009/workspace/sihan/gemma-scope-2b-pt-res")
    parser.add_argument("--output-dir", default="/home/s202510009/workspace/sihan/goushi/outputs/sae_activations")
    parser.add_argument("--layers", type=int, nargs="*", default=None, help="SAE layers to run. Default: all found.")
    parser.add_argument("--text-field", default="sentence")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--pool", choices=["max", "mean", "last"], default="max")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--torch-dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--limit", type=int, default=None, help="Debug limit.")
    return parser.parse_args()


def pool_activations(acts: torch.Tensor, attention_mask: torch.Tensor, mode: str) -> torch.Tensor:
    mask = attention_mask.bool()
    if mode == "last":
        last_idx = attention_mask.sum(dim=1).clamp_min(1) - 1
        return acts[torch.arange(acts.shape[0], device=acts.device), last_idx]
    if mode == "mean":
        masked = acts * mask.unsqueeze(-1)
        return masked.sum(dim=1) / mask.sum(dim=1).clamp_min(1).unsqueeze(-1)
    masked = acts.masked_fill(~mask.unsqueeze(-1), 0)
    return masked.max(dim=1).values


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.dataset)
    if args.limit:
        rows = rows[: args.limit]
    texts = [str(row.get(args.text_field, "")) for row in rows]

    sae_paths = find_sae_param_files(args.sae_root)
    if args.layers is not None:
        wanted = set(args.layers)
        sae_paths = [p for p in sae_paths if inspect_sae(p).layer in wanted]
    if not sae_paths:
        raise ValueError(f"No SAE params matched layers={args.layers}")

    tokenizer, model = load_local_gemma(args.model_dir, device=args.device, torch_dtype=args.torch_dtype)
    dtype = next(model.parameters()).dtype
    device = torch.device(args.device)
    sae_infos = [(sae_path, inspect_sae(sae_path)) for sae_path in sae_paths]
    for _, info in sae_infos:
        validate_model_for_sae(model, layer=info.layer, sae_d_in=info.d_in)

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    metadata = rows_to_metadata(rows)
    metadata.to_csv(out_root / "metadata.csv", index=False)

    run_config = vars(args).copy()
    run_config["num_examples"] = len(rows)
    (out_root / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8")

    for sae_path, info in sae_infos:
        sae = JumpReLUSAE(sae_path, device=device, dtype=dtype)
        layer_out = out_root / f"layer_{info.layer}"
        layer_out.mkdir(parents=True, exist_ok=True)

        matrices = []
        token_counts = []
        for start in tqdm(range(0, len(texts), args.batch_size), desc=f"layer_{info.layer}"):
            batch_texts = texts[start : start + args.batch_size]
            encoded = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_length,
            ).to(device)
            with torch.no_grad():
                outputs = model(**encoded, output_hidden_states=True, use_cache=False)
                hidden = outputs.hidden_states[info.layer + 1]
                acts = sae.encode(hidden)
                pooled = pool_activations(acts, encoded["attention_mask"], args.pool)
            matrices.append(pooled.float().cpu().numpy())
            token_counts.extend(encoded["attention_mask"].sum(dim=1).cpu().tolist())

        feature_matrix = np.concatenate(matrices, axis=0).astype("float32")
        np.savez_compressed(
            layer_out / "feature_matrix.npz",
            features=feature_matrix,
            ids=metadata["id"].astype(str).to_numpy(),
            token_counts=np.asarray(token_counts, dtype=np.int32),
        )
        summary = {
            "layer": info.layer,
            "sae_path": str(sae_path),
            "shape": list(feature_matrix.shape),
            "pool": args.pool,
            "nonzero_rate": float((feature_matrix > 0).mean()),
            "mean_activation": float(feature_matrix.mean()),
            "max_activation": float(feature_matrix.max()),
        }
        (layer_out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        del sae
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
