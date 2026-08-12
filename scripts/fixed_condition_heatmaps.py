#!/usr/bin/env python
from __future__ import annotations

import argparse
import html
import json
import re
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

FEATURE_META_COLUMNS = ["构式", "推荐用途", "feature type", "P/F/M/U", "四类均值 P/F/M/U", "选择理由"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Token-level heatmaps for fixed four-condition groups.")
    parser.add_argument("--features-xlsx", default="/home/s202510009/workspace/sihan/goushi/dataset/features.xlsx")
    parser.add_argument("--dataset", default="/home/s202510009/workspace/sihan/goushi/dataset/construction_dataset_final.jsonl")
    parser.add_argument("--activation-dir", default="/home/s202510009/workspace/sihan/goushi/outputs/sae_activations")
    parser.add_argument("--model-dir", default="/home/s202510009/workspace/sihan/gemma-2-2b")
    parser.add_argument("--sae-root", default="/home/s202510009/workspace/sihan/gemma-scope-2b-pt-res")
    parser.add_argument("--output-dir", default="/home/s202510009/workspace/sihan/goushi/outputs/fixed_condition_heatmaps")
    parser.add_argument("--condition-order", nargs="+", default=["positive", "form_control", "meaning_control", "unrelated"])
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--torch-dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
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


def safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def choose_fixed_group(
    feature_row: pd.Series,
    metadata: pd.DataFrame,
    feature_matrix: np.ndarray,
    condition_order: list[str],
) -> pd.DataFrame:
    target = feature_row["target_construction"]
    feature = int(feature_row["feature"])
    subset = metadata[metadata["construction"].eq(target)].copy()
    if subset.empty:
        raise ValueError(f"No dataset rows found for construction {target}")

    complete_group_ids = []
    required = set(condition_order)
    for group_id, group in subset.groupby("group_id", sort=False):
        if required.issubset(set(group["condition"])):
            complete_group_ids.append(group_id)
    if not complete_group_ids:
        raise ValueError(f"No complete four-condition group found for construction {target}")

    best_group_id = None
    best_score = -np.inf
    for group_id in complete_group_ids:
        group = subset[subset["group_id"].eq(group_id)]
        positive_rows = group[group["condition"].eq("positive")]
        if positive_rows.empty:
            continue
        row_index = int(positive_rows.iloc[0]["row_index"])
        score = float(feature_matrix[row_index, feature])
        if score > best_score:
            best_score = score
            best_group_id = group_id
    if best_group_id is None:
        best_group_id = complete_group_ids[0]
        best_score = float("nan")

    chosen = subset[subset["group_id"].eq(best_group_id)].copy()
    order_map = {condition: idx for idx, condition in enumerate(condition_order)}
    chosen = chosen[chosen["condition"].isin(order_map)].copy()
    chosen["condition_order"] = chosen["condition"].map(order_map)
    chosen = chosen.sort_values("condition_order")
    chosen["selected_group_id"] = best_group_id
    chosen["group_selection_score"] = best_score
    chosen["pooled_feature_activation"] = chosen["row_index"].map(lambda idx: float(feature_matrix[int(idx), feature]))
    return chosen


def token_activations_for_examples(
    feature_row: pd.Series,
    examples: pd.DataFrame,
    tokenizer,
    model,
    sae: JumpReLUSAE,
    device: torch.device,
    max_length: int,
    drop_special_tokens: bool,
) -> list[dict]:
    feature = int(feature_row["feature"])
    raw_example_rows = []
    max_activation = 0.0

    for example_idx, (_, example) in enumerate(examples.iterrows(), start=1):
        encoded = tokenizer(
            str(example["sentence"]),
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        ).to(device)
        with torch.no_grad():
            outputs = model(**encoded, output_hidden_states=True, use_cache=False)
            hidden = outputs.hidden_states[int(feature_row["layer_num"]) + 1]
            acts = sae.encode(hidden)[0, :, feature].float().cpu().numpy()

        input_ids = encoded["input_ids"][0].detach().cpu().tolist()
        tokens = tokenizer.convert_ids_to_tokens(input_ids)
        rows = []
        for token_index, (token_id, token, activation) in enumerate(zip(input_ids, tokens, acts)):
            if drop_special_tokens and token_id in set(tokenizer.all_special_ids):
                continue
            activation = float(activation)
            max_activation = max(max_activation, activation)
            rows.append(
                {
                    "feature_key": feature_row["feature_key"],
                    "layer": feature_row["layer_name"],
                    "target_construction": feature_row["target_construction"],
                    "sample_construction": example["construction"],
                    "feature": feature,
                    "selected_group_id": example["selected_group_id"],
                    "group_selection_score": example["group_selection_score"],
                    "example_id": f"{feature_row['feature_key']}_{example['condition']}",
                    "condition_order": int(example["condition_order"]),
                    "id": example["id"],
                    "group_id": example["group_id"],
                    "condition": example["condition"],
                    "subtype": example.get("subtype", ""),
                    "domain": example.get("domain", ""),
                    "sentence": example["sentence"],
                    "target_span": example.get("target_span", ""),
                    "pooled_feature_activation": float(example["pooled_feature_activation"]),
                    "token_index": token_index,
                    "token_id": int(token_id),
                    "token_text": display_token(str(token)),
                    "activation": activation,
                }
            )
        raw_example_rows.extend(rows)

    denom = max_activation if max_activation > 0 else 1.0
    for row in raw_example_rows:
        row["activation_norm_fixed_group"] = max(0.0, row["activation"]) / denom
    return raw_example_rows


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
    for col in FEATURE_META_COLUMNS:
        if col in feature_info and pd.notna(feature_info[col]):
            meta_bits.append(f"<b>{html.escape(col)}</b>: {html.escape(str(feature_info[col]))}")
    if not rows.empty:
        first = rows.iloc[0]
        meta_bits.append(f"<b>fixed group</b>: {html.escape(str(first['selected_group_id']))}")
        meta_bits.append(f"<b>positive pooled score</b>: {float(first['group_selection_score']):.6g}")

    examples_html = []
    for _, ex_rows in rows.sort_values(["condition_order", "token_index"]).groupby("example_id", sort=False):
        first = ex_rows.iloc[0]
        spans = []
        for _, tok in ex_rows.iterrows():
            text = html.escape(str(tok["token_text"]))
            bg = rgba(tok["activation_norm_fixed_group"])
            title_attr = html.escape(f"token={tok['token_index']} activation={tok['activation']:.6g}")
            spans.append(f'<span class="tok" title="{title_attr}" style="background:{bg}">{text}</span>')
        examples_html.append(
            "<div class='example'>"
            f"<div class='exmeta'>{html.escape(str(first['condition']))} | {html.escape(str(first['id']))} | "
            f"pooled={float(first['pooled_feature_activation']):.6g} | {html.escape(str(first['subtype']))}</div>"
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


def render_html(feature_rows: list[dict], token_rows: pd.DataFrame, out_path: Path) -> None:
    per_feature_dir = out_path.parent / "per_feature_html"
    per_feature_dir.mkdir(parents=True, exist_ok=True)
    sections = []
    links = []
    for feature_info in feature_rows:
        key = feature_info["feature_key"]
        rows = token_rows[token_rows["feature_key"].eq(key)]
        section = feature_section(feature_info, rows)
        sections.append(section)

        filename = safe_filename(f"{feature_info['layer_name']}_feature_{feature_info['feature']}_{feature_info['target_construction']}.html")
        (per_feature_dir / filename).write_text(
            page_shell(
                f"{feature_info['layer_name']} feature {feature_info['feature']} fixed conditions",
                "<h1>Fixed Four-Condition Token Heatmap</h1>"
                "<p><a href='../fixed_condition_token_heatmaps.html'>Back to combined heatmaps</a></p>"
                "<p>Color intensity is normalized across the four examples for the selected feature.</p>"
                + section,
            ),
            encoding="utf-8",
        )
        label = f"{feature_info['layer_name']} f{feature_info['feature']} {feature_info['target_construction']}"
        links.append(f"<a href='per_feature_html/{html.escape(filename)}'>{html.escape(label)}</a>")

    body = (
        "<h1>Fixed Four-Condition Token Heatmaps</h1>"
        "<p>For each feature, one complete group_id is selected. The four rows are positive, form_control, "
        "meaning_control, and unrelated. Color intensity is normalized across the four examples for that feature.</p>"
        f"<div class='nav'>{''.join(links)}</div>"
        f"{''.join(sections)}"
    )
    out_path.write_text(page_shell("Fixed Four-Condition Token Heatmaps", body), encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = read_selected_features(args.features_xlsx)
    dataset = read_jsonl(args.dataset)
    metadata = pd.read_csv(Path(args.activation_dir) / "metadata.csv")
    sae_paths = {inspect_sae(path).layer: path for path in find_sae_param_files(args.sae_root)}

    tokenizer, model = load_local_gemma(args.model_dir, device=args.device, torch_dtype=args.torch_dtype)
    dtype = next(model.parameters()).dtype
    device = torch.device(args.device)

    token_rows: list[dict] = []
    fixed_examples: list[dict] = []
    feature_rows = selected.to_dict(orient="records")

    for layer_num, layer_features in tqdm(list(selected.groupby("layer_num")), desc="layers"):
        layer_name = f"layer_{layer_num}"
        matrix_path = Path(args.activation_dir) / layer_name / "feature_matrix.npz"
        if not matrix_path.exists():
            raise FileNotFoundError(f"Missing feature matrix: {matrix_path}")
        feature_matrix = np.load(matrix_path)["features"]

        sae_path = sae_paths.get(int(layer_num))
        if sae_path is None:
            raise FileNotFoundError(f"No SAE params found for {layer_name}")
        info = inspect_sae(sae_path)
        validate_model_for_sae(model, layer=info.layer, sae_d_in=info.d_in)
        sae = JumpReLUSAE(sae_path, device=device, dtype=dtype)

        for _, feature_row in tqdm(layer_features.iterrows(), total=len(layer_features), desc=layer_name, leave=False):
            examples = choose_fixed_group(feature_row, metadata, feature_matrix, args.condition_order)
            for _, example in examples.iterrows():
                fixed_examples.append(
                    {
                        "feature_key": feature_row["feature_key"],
                        "layer": feature_row["layer_name"],
                        "target_construction": feature_row["target_construction"],
                        "feature": int(feature_row["feature"]),
                        "selected_group_id": example["selected_group_id"],
                        "group_selection_score": float(example["group_selection_score"]),
                        "sample_construction": example["construction"],
                        "id": example["id"],
                        "group_id": example["group_id"],
                        "condition": example["condition"],
                        "subtype": example.get("subtype", ""),
                        "domain": example.get("domain", ""),
                        "sentence": example["sentence"],
                        "target_span": example.get("target_span", ""),
                        "pooled_feature_activation": float(example["pooled_feature_activation"]),
                    }
                )
            token_rows.extend(
                token_activations_for_examples(
                    feature_row,
                    examples,
                    tokenizer,
                    model,
                    sae,
                    device,
                    args.max_length,
                    args.drop_special_tokens,
                )
            )

        del sae
        torch.cuda.empty_cache()

    token_df = pd.DataFrame(token_rows)
    examples_df = pd.DataFrame(fixed_examples)
    selected.to_csv(out_dir / "selected_features_normalized.csv", index=False)
    examples_df.to_csv(out_dir / "fixed_condition_examples.csv", index=False)
    token_df.to_csv(out_dir / "fixed_condition_token_activations.csv", index=False)
    render_html(feature_rows, token_df, out_dir / "fixed_condition_token_heatmaps.html")
    print(f"Wrote {out_dir / 'fixed_condition_examples.csv'}")
    print(f"Wrote {out_dir / 'fixed_condition_token_activations.csv'}")
    print(f"Wrote {out_dir / 'fixed_condition_token_heatmaps.html'}")


if __name__ == "__main__":
    main()
