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

import run_form_pairwise_feature_ablation as form
import run_meaning_feature_ablation as base
from goushi_sae.modeling import load_local_gemma, validate_model_for_sae
from goushi_sae.sae import JumpReLUSAE, find_sae_param_files, inspect_sae


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract per-sentence SAE maxima from the exact form-pair prompts."
    )
    parser.add_argument(
        "--dataset",
        default="/home/s202510009/workspace/sihan/goushi/outputs/form_pairwise_feature_ablation/form_pairwise_eval_dataset.csv",
    )
    parser.add_argument("--model-dir", default="/home/s202510009/workspace/sihan/gemma-2-2b")
    parser.add_argument(
        "--sae-root", default="/home/s202510009/workspace/sihan/gemma-scope-2b-pt-res"
    )
    parser.add_argument(
        "--output-dir",
        default="/home/s202510009/workspace/sihan/goushi/outputs/form_pair_prompt_sae_activations_batch16",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=768)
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


def source_metadata(dataset: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for record in dataset.to_dict(orient="records"):
        for condition in ["positive", "form_control"]:
            rows.append(
                {
                    "source_id": str(record[f"{condition}_id"]),
                    "pair_id": str(record["pair_id"]),
                    "group_id": str(record["group_id"]),
                    "construction": str(record["construction"]),
                    "source_condition": condition,
                }
            )
    meta = pd.DataFrame(rows)
    if meta["source_id"].duplicated().any():
        raise ValueError("Expected each sentence id to occur in exactly one form pair")
    return meta


def batch_chunks(
    batch: list[dict], offsets: np.ndarray, attention: np.ndarray
) -> tuple[list[tuple[int, list[int]]], list[str]]:
    chunks = []
    source_ids = []
    for batch_pos, job in enumerate(batch):
        valid_len = int(attention[batch_pos].sum())
        for span in job["sentence_spans"]:
            condition = str(span["condition"])
            token_indices = base.sentence_token_indices(
                offsets[batch_pos],
                valid_len,
                int(span["start"]),
                int(span["end"]),
            )
            if not token_indices:
                raise ValueError(
                    f"No tokens for {job['pair_id']} / {condition} / {job['prompt_variant']}"
                )
            chunks.append((batch_pos, token_indices))
            source_ids.append(str(job[f"{condition}_id"]))
    return chunks, source_ids


def encode_chunk_maxima(
    hidden: torch.Tensor,
    chunks: list[tuple[int, list[int]]],
    sae: JumpReLUSAE,
) -> torch.Tensor:
    hidden_chunks = []
    lengths = []
    for batch_pos, token_indices in chunks:
        idx = torch.tensor(token_indices, device=hidden.device, dtype=torch.long)
        hidden_chunks.append(hidden[batch_pos, idx])
        lengths.append(len(token_indices))
    activations = sae.encode(torch.cat(hidden_chunks, dim=0))
    maxima = []
    start = 0
    for length in lengths:
        maxima.append(activations[start : start + length].max(dim=0).values)
        start += length
    return torch.stack(maxima)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    if not args.allow_non_compute2 and socket.gethostname() != "compute2":
        raise RuntimeError(f"Must run on compute2; current host is {socket.gethostname()}")

    dataset = pd.read_csv(args.dataset)
    metadata = source_metadata(dataset)
    source_ids = metadata["source_id"].tolist()
    source_index = {source_id: index for index, source_id in enumerate(source_ids)}
    jobs = form.build_prompt_jobs(dataset)

    layers = sorted(
        {
            int(spec[feature_type]["layer"])
            for spec in base.SELECTED_FEATURES.values()
            for feature_type in ["constructional_clean", "form_control"]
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

    with LayerCapture(model, layers) as capture:
        for batch in tqdm(
            list(base.batch_iter(jobs, args.batch_size)),
            desc="form-pair sentence activations",
        ):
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
            chunks, chunk_source_ids = batch_chunks(batch, offsets, attention)
            row_indices = np.asarray(
                [source_index[source_id] for source_id in chunk_source_ids], dtype=np.int64
            )

            capture.values = {}
            model.model(**encoded_cpu.to(device), use_cache=False, return_dict=True)
            np.add.at(counts, row_indices, 1)
            for layer in layers:
                maxima = encode_chunk_maxima(capture.values[layer], chunks, saes[layer])
                np.add.at(sums[layer], row_indices, maxima.float().cpu().numpy())
            capture.values = {}

    expected = len(jobs) // len(dataset)
    if not np.all(counts == expected):
        raise RuntimeError(f"Expected {expected} variants; observed counts {np.unique(counts)}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(out_dir / "metadata.csv", index=False)
    for layer in layers:
        layer_dir = out_dir / f"layer_{layer}"
        layer_dir.mkdir(parents=True, exist_ok=True)
        matrix = sums[layer] / counts[:, None]
        np.savez_compressed(
            layer_dir / "feature_matrix.npz",
            features=matrix.astype(np.float32),
            ids=np.asarray(source_ids, dtype=object),
            prompt_counts=counts,
        )

    config = {
        **vars(args),
        "hostname": socket.gethostname(),
        "layers": layers,
        "num_pairs": len(dataset),
        "num_sentences": len(metadata),
        "num_prompt_jobs": len(jobs),
        "prompt_variants_per_sentence": expected,
        "pooling": "max over each candidate sentence span, then mean over four prompt variants",
        "scope": "candidate sentence tokens only; prompt instructions and answer tokens excluded",
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Wrote form-prompt activations to {out_dir}")


if __name__ == "__main__":
    main()
