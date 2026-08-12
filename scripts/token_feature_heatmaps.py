#!/usr/bin/env python
from __future__ import annotations

import argparse
import html
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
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

DISPLAY_COLUMNS = [
    "target_construction",
    "sample_construction",
    "feature",
    "rank",
    "activation",
    "id",
    "condition",
    "subtype",
    "domain",
    "sentence",
    "target_span",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create token-level heatmaps for selected SAE features.")
    parser.add_argument("--features-xlsx", default="/home/s202510009/workspace/sihan/goushi/dataset/features.xlsx")
    parser.add_argument("--model-dir", default="/home/s202510009/workspace/sihan/gemma-2-2b")
    parser.add_argument("--sae-root", default="/home/s202510009/workspace/sihan/gemma-scope-2b-pt-res")
    parser.add_argument("--discovery-dir", default="/home/s202510009/workspace/sihan/goushi/outputs/feature_discovery")
    parser.add_argument("--dataset", default="/home/s202510009/workspace/sihan/goushi/dataset/construction_dataset_final.jsonl")
    parser.add_argument("--output-dir", default="/home/s202510009/workspace/sihan/goushi/outputs/token_heatmaps")
    parser.add_argument("--examples-per-feature", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--torch-dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--drop-special-tokens", action="store_true", default=True)
    parser.add_argument("--keep-special-tokens", dest="drop_special_tokens", action="store_false")
    return parser.parse_args()


def normalize_layer(value) -> int:
    text = str(value).strip()
    match = re.search(r"(\d+)", text)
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
    required = {"layer", "feature"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    if "构式" not in df.columns and "target_construction" not in df.columns:
        raise ValueError(f"{path} must contain either 构式 or target_construction")

    construction_col = "target_construction" if "target_construction" in df.columns else "构式"
    out = df.copy()
    out["layer_num"] = out["layer"].map(normalize_layer)
    out["layer_name"] = out["layer_num"].map(lambda x: f"layer_{x}")
    out["feature"] = out["feature"].astype(int)
    out["target_construction"] = out[construction_col].map(normalize_construction)
    out["feature_key"] = out.apply(lambda r: f"{r.layer_name}_f{int(r.feature)}_{r.target_construction}", axis=1)
    return out


def read_jsonl(path: str | Path) -> pd.DataFrame:
    records = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return pd.DataFrame(records)


def load_examples_for_feature(
    row: pd.Series,
    discovery_dir: Path,
    dataset: pd.DataFrame,
    examples_per_feature: int,
) -> pd.DataFrame:
    layer = row["layer_name"]
    feature = int(row["feature"])
    target = row["target_construction"]

    candidates = []
    within_path = discovery_dir / f"{layer}_top_examples_within_target.csv"
    if within_path.exists():
        top = pd.read_csv(within_path)
        candidates = top[(top["feature"] == feature) & (top["target_construction"] == target)].head(examples_per_feature)

    if len(candidates) == 0:
        subset = dataset[
            (dataset["construction"] == target)
            & (dataset["condition"].isin(["positive", "form_control", "meaning_control", "unrelated"]))
        ].head(examples_per_feature)
        candidates = pd.DataFrame(
            {
                "target_construction": target,
                "sample_construction": subset["construction"],
                "feature": feature,
                "rank": range(1, len(subset) + 1),
                "activation": np.nan,
                "id": subset["id"],
                "condition": subset["condition"],
                "subtype": subset.get("subtype", ""),
                "domain": subset.get("domain", ""),
                "sentence": subset["sentence"],
                "target_span": subset.get("target_span", ""),
            }
        )

    for col in DISPLAY_COLUMNS:
        if col not in candidates.columns:
            candidates[col] = ""
    return candidates[DISPLAY_COLUMNS].copy()


def display_token(token: str) -> str:
    token = token.replace("▁", " ")
    if token == "\n":
        return "\\n"
    if token == "\t":
        return "\\t"
    return token if token else " "


def rgba(value: float) -> str:
    value = max(0.0, min(1.0, float(value)))
    alpha = 0.08 + 0.82 * value
    return f"rgba(204, 36, 29, {alpha:.3f})"


def page_shell(title: str, body: str) -> str:
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 28px; color: #222; }}
h1 {{ font-size: 24px; margin-bottom: 8px; }}
h2 {{ font-size: 18px; margin: 28px 0 8px; }}
section {{ border-top: 1px solid #ddd; padding-top: 12px; }}
.meta {{ color: #555; line-height: 1.6; }}
.example {{ margin: 14px 0 18px; }}
.exmeta {{ color: #666; font-size: 13px; margin-bottom: 6px; }}
.sentence {{ font-size: 20px; line-height: 2.1; word-break: break-word; }}
.tok {{ display: inline-block; padding: 2px 4px; margin: 1px; border-radius: 4px; }}
.raw {{ color: #777; font-size: 13px; margin-top: 5px; }}
.nav {{ margin: 12px 0 22px; }}
.nav a {{ display: inline-block; margin: 0 10px 8px 0; color: #0645ad; }}
</style>
</head>
<body>
{body}
</body>
</html>
"""


def feature_section(feature_info: dict, rows: pd.DataFrame) -> str:
    title = (
        f"{feature_info['layer_name']} | {feature_info['target_construction']} | "
        f"feature {feature_info['feature']}"
    )
    meta_bits = []
    for col in ["构式", "推荐用途", "feature type", "P/F/M/U", "四类均值 P/F/M/U", "选择理由"]:
        if col in feature_info and pd.notna(feature_info[col]):
            meta_bits.append(f"<b>{html.escape(col)}</b>: {html.escape(str(feature_info[col]))}")
    examples_html = []
    for _, ex_rows in rows.groupby("example_id", sort=False):
        first = ex_rows.iloc[0]
        spans = []
        for _, tok in ex_rows.iterrows():
            text = html.escape(str(tok["token_text"]))
            bg = rgba(tok["activation_norm"])
            title_attr = html.escape(f"token={tok['token_index']} activation={tok['activation']:.6g}")
            spans.append(f'<span class="tok" title="{title_attr}" style="background:{bg}">{text}</span>')
        examples_html.append(
            "<div class='example'>"
            f"<div class='exmeta'>rank {int(first['rank'])} | {html.escape(str(first['id']))} | "
            f"{html.escape(str(first['condition']))} | {html.escape(str(first['subtype']))}</div>"
            f"<div class='sentence'>{''.join(spans)}</div>"
            f"<div class='raw'>{html.escape(str(first['sentence']))}</div>"
            "</div>"
        )
    return (
        "<section>"
        f"<h2>{html.escape(title)}</h2>"
        f"<p class='meta'>{' &nbsp; '.join(meta_bits)}</p>"
        f"{''.join(examples_html)}"
        "</section>"
    )


def safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def render_html(feature_rows: list[dict], token_rows: pd.DataFrame, out_path: Path) -> None:
    per_feature_dir = out_path.parent / "per_feature_html"
    per_feature_dir.mkdir(parents=True, exist_ok=True)
    sections = []
    links = []
    for feature_info in feature_rows:
        key = feature_info["feature_key"]
        rows = token_rows[token_rows["feature_key"] == key]
        section = feature_section(feature_info, rows)
        sections.append(section)
        filename = safe_filename(f"{feature_info['layer_name']}_feature_{feature_info['feature']}_{feature_info['target_construction']}.html")
        page_path = per_feature_dir / filename
        page_path.write_text(
            page_shell(
                f"{feature_info['layer_name']} feature {feature_info['feature']}",
                "<h1>Token-Level SAE Feature Heatmap</h1>"
                "<p><a href='../selected_feature_token_heatmaps.html'>Back to combined heatmaps</a></p>"
                "<p>Color intensity is normalized within each example for the selected feature.</p>"
                + section,
            ),
            encoding="utf-8",
        )
        label = f"{feature_info['layer_name']} f{feature_info['feature']} {feature_info['target_construction']}"
        links.append(f"<a href='per_feature_html/{html.escape(filename)}'>{html.escape(label)}</a>")

    body = (
        "<h1>Token-Level SAE Feature Heatmaps</h1>"
        "<p>Color intensity is normalized within each example for the selected feature.</p>"
        f"<div class='nav'>{''.join(links)}</div>"
        f"{''.join(sections)}"
    )
    out_path.write_text(page_shell("Token-Level SAE Feature Heatmaps", body), encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = read_selected_features(args.features_xlsx)
    dataset = read_jsonl(args.dataset)
    discovery_dir = Path(args.discovery_dir)
    sae_paths = {inspect_sae(path).layer: path for path in find_sae_param_files(args.sae_root)}

    examples_by_key = {
        row["feature_key"]: load_examples_for_feature(row, discovery_dir, dataset, args.examples_per_feature)
        for _, row in selected.iterrows()
    }

    tokenizer, model = load_local_gemma(args.model_dir, device=args.device, torch_dtype=args.torch_dtype)
    dtype = next(model.parameters()).dtype
    device = torch.device(args.device)

    token_rows: list[dict] = []
    feature_rows = selected.to_dict(orient="records")
    for layer_num, layer_features in tqdm(list(selected.groupby("layer_num")), desc="layers"):
        sae_path = sae_paths.get(int(layer_num))
        if sae_path is None:
            raise FileNotFoundError(f"No SAE params found for layer_{layer_num}")
        info = inspect_sae(sae_path)
        validate_model_for_sae(model, layer=info.layer, sae_d_in=info.d_in)
        sae = JumpReLUSAE(sae_path, device=device, dtype=dtype)

        for _, feature_row in tqdm(layer_features.iterrows(), total=len(layer_features), desc=f"layer_{layer_num}", leave=False):
            feature = int(feature_row["feature"])
            key = feature_row["feature_key"]
            examples = examples_by_key[key].reset_index(drop=True)
            for example_idx, example in examples.iterrows():
                encoded = tokenizer(
                    str(example["sentence"]),
                    return_tensors="pt",
                    truncation=True,
                    max_length=args.max_length,
                ).to(device)
                with torch.no_grad():
                    outputs = model(**encoded, output_hidden_states=True, use_cache=False)
                    hidden = outputs.hidden_states[int(layer_num) + 1]
                    acts = sae.encode(hidden)[0, :, feature].float().cpu().numpy()

                input_ids = encoded["input_ids"][0].detach().cpu().tolist()
                tokens = tokenizer.convert_ids_to_tokens(input_ids)
                max_act = float(np.max(acts)) if len(acts) else 0.0
                denom = max_act if max_act > 0 else 1.0
                for token_index, (token_id, token, activation) in enumerate(zip(input_ids, tokens, acts)):
                    if args.drop_special_tokens and token_id in set(tokenizer.all_special_ids):
                        continue
                    token_rows.append(
                        {
                            "feature_key": key,
                            "layer": feature_row["layer_name"],
                            "target_construction": feature_row["target_construction"],
                            "sample_construction": example["sample_construction"],
                            "feature": feature,
                            "example_id": f"{key}_ex{example_idx + 1}",
                            "rank": int(example["rank"]),
                            "id": example["id"],
                            "condition": example["condition"],
                            "subtype": example["subtype"],
                            "domain": example["domain"],
                            "sentence": example["sentence"],
                            "target_span": example["target_span"],
                            "token_index": token_index,
                            "token_id": int(token_id),
                            "token_text": display_token(str(token)),
                            "activation": float(activation),
                            "activation_norm": float(max(0.0, activation) / denom),
                        }
                    )
        del sae
        torch.cuda.empty_cache()

    token_df = pd.DataFrame(token_rows)
    token_df.to_csv(out_dir / "selected_feature_token_activations.csv", index=False)
    selected.to_csv(out_dir / "selected_features_normalized.csv", index=False)
    render_html(feature_rows, token_df, out_dir / "selected_feature_token_heatmaps.html")
    print(f"Wrote {out_dir / 'selected_feature_token_activations.csv'}")
    print(f"Wrote {out_dir / 'selected_feature_token_heatmaps.html'}")


if __name__ == "__main__":
    main()
