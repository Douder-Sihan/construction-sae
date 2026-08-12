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
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (PROJECT_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import run_meaning_feature_ablation as base
from goushi_sae.modeling import load_local_gemma, validate_model_for_sae
from goushi_sae.sae import JumpReLUSAE, find_sae_param_files, inspect_sae


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract sentence-token SAE maxima in the exact meaning-task prompts."
    )
    parser.add_argument(
        "--dataset",
        default="/home/s202510009/workspace/sihan/goushi/outputs/usable_meaning_ablation_dataset/meaning_ablation_eval_dataset.csv",
    )
    parser.add_argument(
        "--full-dataset",
        default="/home/s202510009/workspace/sihan/goushi/dataset/construction_dataset_final.jsonl",
    )
    parser.add_argument("--model-dir", default="/home/s202510009/workspace/sihan/gemma-2-2b")
    parser.add_argument(
        "--sae-root", default="/home/s202510009/workspace/sihan/gemma-scope-2b-pt-res"
    )
    parser.add_argument(
        "--output-dir",
        default="/home/s202510009/workspace/sihan/goushi/outputs/prompt_sentence_sae_activations",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--allow-non-compute2", action="store_true")
    return parser.parse_args()


class LayerCapture:
    def __init__(self, model, layers: list[int]):
        self.model = model
        self.layers = layers
        self.values: dict[int, torch.Tensor] = {}
        self.handles = []

    def __enter__(self):
        for layer in self.layers:
            self.handles.append(
                self.model.model.layers[layer].register_forward_hook(self._hook(layer))
            )
        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def _hook(self, layer: int):
        def hook(module, inputs, output):
            self.values[layer] = output[0] if isinstance(output, tuple) else output

        return hook


def pool_sentence_tokens(
    hidden: torch.Tensor, sentence_indices: list[list[int]], sae: JumpReLUSAE
) -> torch.Tensor:
    chunks = []
    lengths = []
    for batch_pos, token_indices in enumerate(sentence_indices):
        if not token_indices:
            raise ValueError(f"No sentence tokens for batch position {batch_pos}")
        idx = torch.tensor(token_indices, device=hidden.device, dtype=torch.long)
        chunks.append(hidden[batch_pos, idx])
        lengths.append(len(token_indices))
    activations = sae.encode(torch.cat(chunks, dim=0))
    pooled = []
    start = 0
    for length in lengths:
        pooled.append(activations[start : start + length].max(dim=0).values)
        start += length
    return torch.stack(pooled)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    if not args.allow_non_compute2 and socket.gethostname() != "compute2":
        raise RuntimeError(
            f"This extraction must run on compute2; current host is {socket.gethostname()}"
        )

    dataset = pd.read_csv(args.dataset)
    dataset["source_id"] = dataset["source_id"].astype(str)
    source_ids = dataset["source_id"].tolist()
    source_index = {source_id: i for i, source_id in enumerate(source_ids)}
    full_rows = base.read_jsonl(args.full_dataset)
    jobs = base.build_prompt_jobs(dataset, full_rows)

    layers = sorted(
        {
            int(spec[feature_type]["layer"])
            for spec in base.SELECTED_FEATURES.values()
            for feature_type in [
                "constructional_clean",
                "semantic_paraphrase",
                "form_control",
            ]
        }
    )
    sae_paths = {
        inspect_sae(path).layer: Path(path) for path in find_sae_param_files(args.sae_root)
    }
    tokenizer, model = load_local_gemma(
        args.model_dir, device=args.device, torch_dtype=args.dtype
    )
    tokenizer.padding_side = "right"
    device = torch.device(args.device)
    dtype = next(model.parameters()).dtype
    saes = {}
    sums = {}
    counts = np.zeros(len(source_ids), dtype=np.int32)
    for layer in layers:
        info = inspect_sae(sae_paths[layer])
        validate_model_for_sae(model, layer=layer, sae_d_in=info.d_in)
        saes[layer] = JumpReLUSAE(sae_paths[layer], device=device, dtype=dtype)
        sums[layer] = np.zeros((len(source_ids), info.d_sae), dtype=np.float32)

    batches = list(base.batch_iter(jobs, args.batch_size))
    with LayerCapture(model, layers) as capture:
        for batch in tqdm(batches, desc="prompt sentence activations"):
            encoded_cpu = tokenizer(
                [job["prompt"] for job in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_offsets_mapping=True,
            )
            offsets = encoded_cpu.pop("offset_mapping").cpu().numpy()
            attention = encoded_cpu["attention_mask"].cpu().numpy()
            sentence_indices = []
            for batch_pos, job in enumerate(batch):
                valid_len = int(attention[batch_pos].sum())
                sentence_indices.append(
                    base.sentence_token_indices(
                        offsets[batch_pos],
                        valid_len,
                        int(job["sentence_start_char"]),
                        int(job["sentence_end_char"]),
                    )
                )

            capture.values = {}
            model.model(**encoded_cpu.to(device), use_cache=False, return_dict=True)
            row_indices = np.asarray(
                [source_index[str(job["source_id"])] for job in batch], dtype=np.int64
            )
            np.add.at(counts, row_indices, 1)
            for layer in layers:
                pooled = pool_sentence_tokens(
                    capture.values[layer], sentence_indices, saes[layer]
                )
                np.add.at(sums[layer], row_indices, pooled.float().cpu().numpy())
            capture.values = {}

    expected = len(jobs) // len(source_ids)
    if not np.all(counts == expected):
        raise RuntimeError(
            f"Expected {expected} prompt variants per source; observed {np.unique(counts)}"
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(out_dir / "metadata.csv", index=False)
    for layer in layers:
        layer_dir = out_dir / f"layer_{layer}"
        layer_dir.mkdir(parents=True, exist_ok=True)
        feature_matrix = sums[layer] / counts[:, None]
        np.savez_compressed(
            layer_dir / "feature_matrix.npz",
            features=feature_matrix.astype(np.float32),
            ids=np.asarray(source_ids, dtype=object),
            prompt_counts=counts,
        )

    config = {
        **vars(args),
        "hostname": socket.gethostname(),
        "layers": layers,
        "num_samples": len(source_ids),
        "num_prompt_jobs": len(jobs),
        "prompt_variants_per_sample": expected,
        "pooling": "maximum over sentence tokens for each prompt, then mean across the five prompt variants",
        "scope": "final judged sentence span only; questions, answer options, and few-shot demonstrations excluded",
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Wrote prompt-sentence activations to {out_dir}")


if __name__ == "__main__":
    main()
