#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from goushi_sae.modeling import load_local_gemma, validate_model_for_sae
from goushi_sae.sae import JumpReLUSAE, find_sae_param_files, inspect_sae


CONSTRUCTION_NAME_MAP = {
    "越 X 越 Y": "yue_x_yue_y",
    "越X越Y": "yue_x_yue_y",
    "yue_x_yue_y": "yue_x_yue_y",
    "连 X 都/也 Y": "lian_x_dou_ye_y",
    "连X都/也Y": "lian_x_dou_ye_y",
    "lian_x_dou_ye_y": "lian_x_dou_ye_y",
    "把 NP V 了": "ba_np_v_le",
    "把NPV了": "ba_np_v_le",
    "ba_np_v_le": "ba_np_v_le",
}


FEATURE_META_COLUMNS = [
    "构式",
    "推荐用途",
    "feature type",
    "P/F/M/U",
    "四类均值 P/F/M/U",
    "选择理由",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract token-level activations for selected SAE features over the full dataset."
    )

    parser.add_argument(
        "--features-xlsx",
        default="/home/s202510009/workspace/sihan/goushi/dataset/features.xlsx",
        help="Excel file containing selected features.",
    )
    parser.add_argument(
        "--dataset",
        default="/home/s202510009/workspace/sihan/goushi/dataset/construction_dataset_final.jsonl",
        help="Full construction dataset in JSONL format.",
    )
    parser.add_argument(
        "--model-dir",
        default="/home/s202510009/workspace/sihan/gemma-2-2b",
    )
    parser.add_argument(
        "--sae-root",
        default="/home/s202510009/workspace/sihan/gemma-scope-2b-pt-res",
    )
    parser.add_argument(
        "--output-dir",
        default="/home/s202510009/workspace/sihan/goushi/outputs/full_token_activations",
    )
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--torch-dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])

    parser.add_argument(
        "--scope",
        choices=["global", "within"],
        default="global",
        help=(
            "global: apply each selected feature to all dataset samples. "
            "within: apply each feature only to samples from its target construction."
        ),
    )

    parser.add_argument("--drop-special-tokens", action="store_true", default=True)
    parser.add_argument("--keep-special-tokens", dest="drop_special_tokens", action="store_false")

    return parser.parse_args()


def normalize_layer(value) -> int:
    match = re.search(r"(\d+)", str(value))
    if not match:
        raise ValueError(f"Cannot parse layer from {value!r}")
    return int(match.group(1))


def normalize_construction(value) -> str:
    text = str(value).strip()
    compact = text.replace(" ", "")
    if text in CONSTRUCTION_NAME_MAP:
        return CONSTRUCTION_NAME_MAP[text]
    if compact in CONSTRUCTION_NAME_MAP:
        return CONSTRUCTION_NAME_MAP[compact]
    return text


def read_selected_features(path: str | Path) -> pd.DataFrame:
    df = pd.read_excel(path)

    construction_col = "target_construction" if "target_construction" in df.columns else "构式"
    required = {"layer", "feature", construction_col}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    out = df.copy()
    out["layer_num"] = out["layer"].map(normalize_layer)
    out["layer_name"] = out["layer_num"].map(lambda x: f"layer_{x}")
    out["feature"] = out["feature"].astype(int)
    out["target_construction"] = out[construction_col].map(normalize_construction)

    out["feature_key"] = out.apply(
        lambda r: f"{r.layer_name}_f{int(r.feature)}_{r.target_construction}",
        axis=1,
    )

    return out


def read_jsonl(path: str | Path) -> pd.DataFrame:
    records = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    df = pd.DataFrame(records)

    if "construction" not in df.columns:
        raise ValueError("Dataset must contain a 'construction' column.")
    if "id" not in df.columns:
        raise ValueError("Dataset must contain an 'id' column.")
    if "sentence" not in df.columns:
        raise ValueError("Dataset must contain a 'sentence' column.")

    df["construction"] = df["construction"].map(normalize_construction)
    df = df.reset_index(drop=True)
    df["row_index"] = df.index

    return df


def display_token(token: str) -> str:
    token = token.replace("▁", " ")
    if token == "\n":
        return "\\n"
    if token == "\t":
        return "\\t"
    return token if token else " "


def get_torch_dtype(name: str):
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float32":
        return torch.float32
    raise ValueError(name)


def batched(iterable, batch_size: int):
    for start in range(0, len(iterable), batch_size):
        yield iterable.iloc[start : start + batch_size]


def get_feature_meta(feature_row: pd.Series) -> dict:
    meta = {}
    for col in FEATURE_META_COLUMNS:
        if col in feature_row.index:
            meta[col] = "" if pd.isna(feature_row[col]) else str(feature_row[col])
    return meta


def write_layer_token_activations(
    *,
    layer_num: int,
    layer_features: pd.DataFrame,
    dataset: pd.DataFrame,
    tokenizer,
    model,
    sae_path: Path,
    out_csv: Path,
    device: torch.device,
    max_length: int,
    batch_size: int,
    drop_special_tokens: bool,
    scope: str,
) -> None:
    info = inspect_sae(sae_path)
    validate_model_for_sae(model, layer=info.layer, sae_d_in=info.d_in)

    dtype = next(model.parameters()).dtype
    sae = JumpReLUSAE(sae_path, device=device, dtype=dtype)

    feature_indices = layer_features["feature"].astype(int).tolist()

    selected_feature_rows = {
        int(r["feature"]): r
        for _, r in layer_features.iterrows()
    }

    fieldnames = [
        "feature_key",
        "layer",
        "layer_num",
        "target_construction",
        "sample_construction",
        "within_target_construction",
        "feature",
        "feature_use",
        "feature_type",
        "pfmu",
        "feature_reason",
        "id",
        "row_index",
        "group_id",
        "condition",
        "subtype",
        "domain",
        "sentence",
        "target_span",
        "token_index",
        "token_id",
        "token_text",
        "activation",
    ]

    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for batch_df in tqdm(
            list(batched(dataset, batch_size)),
            desc=f"layer_{layer_num}",
            leave=False,
        ):
            sentences = batch_df["sentence"].astype(str).tolist()

            encoded = tokenizer(
                sentences,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(device)

            with torch.no_grad():
                outputs = model(**encoded, output_hidden_states=True, use_cache=False)
                hidden = outputs.hidden_states[layer_num + 1]

                # shape: [batch, seq_len, n_features]
                all_acts = sae.encode(hidden)

                # 只取候选 features，避免保存所有 SAE features
                selected_acts = all_acts[:, :, feature_indices].float().cpu()

            input_ids = encoded["input_ids"].detach().cpu()
            attention_mask = encoded.get("attention_mask", None)
            if attention_mask is not None:
                attention_mask = attention_mask.detach().cpu()

            for batch_pos, (_, sample) in enumerate(batch_df.iterrows()):
                ids = input_ids[batch_pos].tolist()
                tokens = tokenizer.convert_ids_to_tokens(ids)

                if attention_mask is not None:
                    valid_len = int(attention_mask[batch_pos].sum().item())
                else:
                    valid_len = len(ids)

                for local_feature_pos, feature_id in enumerate(feature_indices):
                    feature_row = selected_feature_rows[int(feature_id)]
                    target_construction = str(feature_row["target_construction"])
                    sample_construction = str(sample["construction"])

                    if scope == "within" and target_construction != sample_construction:
                        continue

                    feature_meta = get_feature_meta(feature_row)

                    for token_index in range(valid_len):
                        token_id = int(ids[token_index])
                        if drop_special_tokens and token_id in set(tokenizer.all_special_ids):
                            continue

                        activation = float(selected_acts[batch_pos, token_index, local_feature_pos].item())

                        writer.writerow(
                            {
                                "feature_key": feature_row["feature_key"],
                                "layer": feature_row["layer_name"],
                                "layer_num": layer_num,
                                "target_construction": target_construction,
                                "sample_construction": sample_construction,
                                "within_target_construction": target_construction == sample_construction,
                                "feature": int(feature_id),
                                "feature_use": feature_meta.get("推荐用途", ""),
                                "feature_type": feature_meta.get("feature type", ""),
                                "pfmu": feature_meta.get("P/F/M/U", ""),
                                "feature_reason": feature_meta.get("选择理由", ""),
                                "id": sample.get("id", ""),
                                "row_index": int(sample.get("row_index", -1)),
                                "group_id": sample.get("group_id", ""),
                                "condition": sample.get("condition", ""),
                                "subtype": sample.get("subtype", ""),
                                "domain": sample.get("domain", ""),
                                "sentence": sample.get("sentence", ""),
                                "target_span": sample.get("target_span", ""),
                                "token_index": token_index,
                                "token_id": token_id,
                                "token_text": display_token(str(tokens[token_index])),
                                "activation": activation,
                            }
                        )

    del sae
    torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = read_selected_features(args.features_xlsx)
    dataset = read_jsonl(args.dataset)

    selected.to_csv(out_dir / "selected_features_normalized.csv", index=False, encoding="utf-8-sig")

    sae_paths = {inspect_sae(path).layer: path for path in find_sae_param_files(args.sae_root)}

    tokenizer, model = load_local_gemma(
        args.model_dir,
        device=args.device,
        torch_dtype=args.torch_dtype,
    )

    device = torch.device(args.device)

    print(f"Loaded dataset: {len(dataset)} rows")
    print(f"Loaded selected features: {len(selected)}")
    print(f"Scope: {args.scope}")

    for layer_num, layer_features in tqdm(
        list(selected.groupby("layer_num")),
        desc="layers",
    ):
        sae_path = sae_paths.get(int(layer_num))
        if sae_path is None:
            raise FileNotFoundError(f"No SAE params found for layer_{layer_num}")

        out_csv = out_dir / f"full_token_activations_layer_{layer_num}.csv"

        print(f"\nRunning layer_{layer_num}")
        print(f"Selected features: {layer_features['feature'].astype(int).tolist()}")
        print(f"Output: {out_csv}")

        write_layer_token_activations(
            layer_num=int(layer_num),
            layer_features=layer_features,
            dataset=dataset,
            tokenizer=tokenizer,
            model=model,
            sae_path=sae_path,
            out_csv=out_csv,
            device=device,
            max_length=args.max_length,
            batch_size=args.batch_size,
            drop_special_tokens=args.drop_special_tokens,
            scope=args.scope,
        )

    print(f"\nDone. Results saved to: {out_dir}")


if __name__ == "__main__":
    main()