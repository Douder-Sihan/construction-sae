#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import socket
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from goushi_sae.modeling import load_local_gemma, validate_model_for_sae
from goushi_sae.sae import find_sae_param_files, inspect_sae


SELECTED_FEATURES = {
    "yue_x_yue_y": {
        "construction_name": "越 X 越 Y",
        "constructional_clean": {"layer": 5, "feature": 4412, "feature_key": "layer_5_f4412_yue_x_yue_y"},
        "semantic_paraphrase": {"layer": 12, "feature": 10711, "feature_key": "layer_12_f10711_yue_x_yue_y"},
        "form_control": {"layer": 20, "feature": 13155, "feature_key": "layer_20_f13155_yue_x_yue_y"},
    },
    "lian_x_dou_ye_y": {
        "construction_name": "连 X 都/也 Y",
        "constructional_clean": {"layer": 20, "feature": 7350, "feature_key": "layer_20_f7350_lian_x_dou_ye_y"},
        "semantic_paraphrase": {"layer": 12, "feature": 15814, "feature_key": "layer_12_f15814_lian_x_dou_ye_y"},
        "form_control": {"layer": 20, "feature": 6940, "feature_key": "layer_20_f6940_lian_x_dou_ye_y"},
    },
    "ba_np_v_le": {
        "construction_name": "把 NP V 了",
        "constructional_clean": {"layer": 20, "feature": 5831, "feature_key": "layer_20_f5831_ba_np_v_le"},
        "semantic_paraphrase": {"layer": 12, "feature": 5891, "feature_key": "layer_12_f5891_ba_np_v_le"},
        "form_control": {"layer": 5, "feature": 8849, "feature_key": "layer_5_f8849_ba_np_v_le"},
    },
}

ZH_DESCRIPTIONS = {
    "yue_x_yue_y": {"yes": "句子表达两个变量之间的相关变化。", "no": "句子不表达两个变量之间的相关变化。"},
    "lian_x_dou_ye_y": {"yes": "句子表达极端例示、标尺强调或反预期意义。", "no": "句子只是普通陈述，不表达极端例示或强调意义。"},
    "ba_np_v_le": {"yes": "句子表达对某个对象的处置，并且该对象产生了结果状态。", "no": "句子不表达对象被处置后产生结果状态。"},
}

EN_DESCRIPTIONS = {
    "yue_x_yue_y": {"yes": "The sentence expresses a correlated change between two variables.", "no": "The sentence does not express a correlated change between two variables."},
    "lian_x_dou_ye_y": {"yes": "The sentence expresses an extreme example, scalar emphasis, or counter-expectation meaning.", "no": "The sentence is only an ordinary statement and does not express an extreme example or emphasis."},
    "ba_np_v_le": {"yes": "The sentence expresses the handling or disposal of an object, and the object enters a resulting state.", "no": "The sentence does not express an object entering a resulting state after being handled or disposed of."},
}

FEWSHOT_CRITERIA = {
    "yue_x_yue_y": "a correlated change between two variables, where a change in one aspect corresponds to a change in another aspect",
    "lian_x_dou_ye_y": "an extreme example, scalar emphasis, or counter-expectation meaning",
    "ba_np_v_le": "the handling or disposal of an object, with the object entering a resulting state",
}

ORDERS = [
    {"order": "yes_A_no_B", "A": "yes", "B": "no"},
    {"order": "no_A_yes_B", "A": "no", "B": "yes"},
]
DEMO_CONDITIONS = ["positive", "meaning_control", "form_control", "unrelated"]
DEFAULT_ABLATIONS = [
    "baseline",
    "constructional_clean",
    "semantic_paraphrase",
    "form_control",
    "random_same_layer_clean",
    "random_same_layer_semantic",
    "random_same_layer_form",
    "clean_plus_semantic",
    "random_same_layer_clean_plus_semantic",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SAE feature ablation on the usable meaning judgment dataset.")
    parser.add_argument("--dataset", default="/home/s202510009/workspace/sihan/goushi/outputs/usable_meaning_ablation_dataset/meaning_ablation_eval_dataset.csv")
    parser.add_argument("--full-dataset", default="/home/s202510009/workspace/sihan/goushi/dataset/construction_dataset_final.jsonl")
    parser.add_argument("--feature-table", default="/home/s202510009/workspace/sihan/goushi/outputs/meaning_method_search/ensemble_feature_table.csv")
    parser.add_argument("--calibrator-models", default="/home/s202510009/workspace/sihan/goushi/outputs/usable_meaning_ablation_dataset/full_calibrator_models.json")
    parser.add_argument("--model-dir", default="/home/s202510009/workspace/sihan/gemma-2-2b")
    parser.add_argument("--sae-root", default="/home/s202510009/workspace/sihan/gemma-scope-2b-pt-res")
    parser.add_argument("--output-dir", default="/home/s202510009/workspace/sihan/goushi/outputs/meaning_feature_ablation")
    parser.add_argument("--ablation", nargs="*", default=DEFAULT_ABLATIONS)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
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


def to_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "yes", "是"}


def row_answer(row: dict) -> str:
    return "Yes" if to_bool(row.get("has_constructional_meaning", row.get("label", False))) else "No"


def choose_demos(rows: list[dict]) -> dict[str, list[dict]]:
    demos = {}
    for construction in FEWSHOT_CRITERIA:
        selected = []
        construction_rows = [r for r in rows if r["construction"] == construction]
        for condition in DEMO_CONDITIONS:
            matches = [r for r in construction_rows if r["condition"] == condition]
            if not matches:
                raise ValueError(f"No demo for {construction}/{condition}")
            selected.append(sorted(matches, key=lambda r: str(r["id"]))[0])
        demos[construction] = selected
    return demos


def render_zh_ab(sentence: str, construction: str, order: dict) -> str:
    desc = ZH_DESCRIPTIONS[construction]
    return f"句子：{sentence}\n问题：以下哪种描述更符合这句话？\nA. {desc[order['A']]}\nB. {desc[order['B']]}\n答案："


def render_en_ab(sentence: str, construction: str, order: dict) -> str:
    desc = EN_DESCRIPTIONS[construction]
    return f"Sentence: {sentence}\nQuestion: Which description better fits this sentence?\nA. {desc[order['A']]}\nB. {desc[order['B']]}\nAnswer:"


def render_fewshot(row: dict, demos: list[dict]) -> str:
    construction = row["construction"]
    parts = [
        "Task: Decide whether a Chinese sentence expresses the target meaning.",
        f"Target meaning: {FEWSHOT_CRITERIA[construction]}.",
        "Answer only Yes or No.",
        "",
        "Examples:",
    ]
    for demo in demos:
        parts.extend([f"Sentence: {demo['sentence']}", f"Answer: {row_answer(demo)}", ""])
    parts.extend(["Now judge this sentence:", f"Sentence: {row['sentence']}", "Answer:"])
    return "\n".join(parts)


def locate_sentence(prompt: str, sentence: str, is_zh: bool) -> tuple[int, int]:
    marker = "句子：" if is_zh else "Sentence: "
    needle = marker + sentence
    pos = prompt.rfind(needle)
    if pos < 0:
        pos = prompt.rfind(sentence)
        if pos < 0:
            raise ValueError(f"Could not locate sentence in prompt: {sentence[:80]}")
        start = pos
    else:
        start = pos + len(marker)
    return start, start + len(sentence)


def build_prompt_jobs(dataset: pd.DataFrame, full_rows: list[dict]) -> list[dict]:
    demos = choose_demos(full_rows)
    jobs = []
    for _, sample in dataset.iterrows():
        row = sample.to_dict()
        row["sentence"] = str(row["sentence"])
        construction = str(row["construction"])
        source_id = str(row["source_id"])
        for order in ORDERS:
            prompt = render_zh_ab(row["sentence"], construction, order)
            start, end = locate_sentence(prompt, row["sentence"], is_zh=True)
            jobs.append({**row, "source_id": source_id, "method": "zh_ab", "prompt_family": "zh_ab", "prompt_variant": f"zh_ab_{order['order']}", "order": order["order"], "option_A_meaning": order["A"], "option_B_meaning": order["B"], "prompt": prompt, "sentence_start_char": start, "sentence_end_char": end})
        for order in ORDERS:
            prompt = render_en_ab(row["sentence"], construction, order)
            start, end = locate_sentence(prompt, row["sentence"], is_zh=False)
            jobs.append({**row, "source_id": source_id, "method": "en_ab", "prompt_family": "en_ab", "prompt_variant": f"en_ab_{order['order']}", "order": order["order"], "option_A_meaning": order["A"], "option_B_meaning": order["B"], "prompt": prompt, "sentence_start_char": start, "sentence_end_char": end})
        prompt = render_fewshot(row, demos[construction])
        start, end = locate_sentence(prompt, row["sentence"], is_zh=False)
        jobs.append({**row, "source_id": source_id, "method": "en_fewshot_yesno", "prompt_family": "en_fewshot_yesno", "prompt_variant": "en_fewshot_yesno", "order": "none", "option_A_meaning": "", "option_B_meaning": "", "prompt": prompt, "sentence_start_char": start, "sentence_end_char": end})
    return jobs


def one_token_id(tokenizer, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"{text!r} is not one token: {ids}")
    return int(ids[0])


def sentence_token_indices(offsets, valid_len: int, start_char: int, end_char: int) -> list[int]:
    out = []
    for i, pair in enumerate(offsets[:valid_len]):
        start = int(pair[0])
        end = int(pair[1])
        if end <= start:
            continue
        if end > start_char and start < end_char:
            out.append(i)
    return out


def batch_iter(items: list[dict], batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


class LayerAblator:
    def __init__(self, params_path: str | Path, device: torch.device, dtype: torch.dtype):
        arrays = np.load(params_path)
        self.W_enc = torch.from_numpy(arrays["W_enc"]).to(device=device, dtype=dtype)
        self.W_dec = torch.from_numpy(arrays["W_dec"]).to(device=device, dtype=dtype)
        self.b_enc = torch.from_numpy(arrays["b_enc"]).to(device=device, dtype=dtype)
        self.b_dec = torch.from_numpy(arrays["b_dec"]).to(device=device, dtype=dtype)
        self.threshold = torch.from_numpy(arrays["threshold"]).to(device=device, dtype=dtype) if "threshold" in arrays else None
        self.d_sae = int(self.W_enc.shape[1])

    def apply(self, hidden: torch.Tensor, plans: list[dict]) -> torch.Tensor:
        used = sorted({int(f) for plan in plans for f in plan.get("features", [])})
        if not used:
            return hidden
        out = hidden.clone()
        idx = torch.tensor(used, device=hidden.device, dtype=torch.long)
        pre = (hidden - self.b_dec) @ self.W_enc[:, idx] + self.b_enc[idx]
        if self.threshold is not None:
            pre = torch.where(pre > self.threshold[idx], pre, torch.zeros_like(pre))
        else:
            pre = torch.relu(pre)
        local = {feature: pos for pos, feature in enumerate(used)}
        for batch_pos, plan in enumerate(plans):
            token_indices = plan.get("token_indices", [])
            features = [int(f) for f in plan.get("features", [])]
            if not token_indices or not features:
                continue
            tok = torch.tensor(token_indices, device=hidden.device, dtype=torch.long)
            for feature in features:
                loc = local[feature]
                acts = pre[batch_pos, tok, loc].unsqueeze(-1)
                out[batch_pos, tok, :] -= acts * self.W_dec[feature]
        return out


class HookManager:
    def __init__(self, model, layer_ablators: dict[int, LayerAblator]):
        self.model = model
        self.layer_ablators = layer_ablators
        self.current_plans: dict[int, list[dict]] = {}
        self.handles = []

    def __enter__(self):
        for layer, ablator in self.layer_ablators.items():
            module = self.model.model.layers[layer]
            self.handles.append(module.register_forward_hook(self._make_hook(layer, ablator)))
        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def _make_hook(self, layer: int, ablator: LayerAblator):
        def hook(module, inputs, output):
            plans = self.current_plans.get(layer)
            if not plans:
                return output
            if isinstance(output, tuple):
                edited = ablator.apply(output[0], plans)
                return (edited, *output[1:])
            return ablator.apply(output, plans)
        return hook


def choose_random_feature(selected_feature: int, d_sae: int, forbidden: set[int], rng: np.random.Generator) -> int:
    while True:
        candidate = int(rng.integers(0, d_sae))
        if candidate != selected_feature and candidate not in forbidden:
            return candidate


def build_feature_plans(layer_ablators: dict[int, LayerAblator], seed: int):
    forbidden = {int(spec[k]["feature"]) for spec in SELECTED_FEATURES.values() for k in ["constructional_clean", "semantic_paraphrase", "form_control"]}
    rng = np.random.default_rng(seed)
    random_map = {}
    for construction, spec in SELECTED_FEATURES.items():
        random_map[construction] = {}
        for key, alias in [("constructional_clean", "clean"), ("semantic_paraphrase", "semantic"), ("form_control", "form")]:
            layer = int(spec[key]["layer"])
            feature = int(spec[key]["feature"])
            d_sae = layer_ablators[layer].d_sae
            rand = choose_random_feature(feature, d_sae, forbidden, rng)
            random_map[construction][alias] = {"layer": layer, "feature": rand, "feature_key": f"layer_{layer}_f{rand}_random_same_layer_for_{key}"}
            forbidden.add(rand)

    plans = {}
    for construction, spec in SELECTED_FEATURES.items():
        plans[construction] = {
            "baseline": [],
            "constructional_clean": [spec["constructional_clean"]],
            "semantic_paraphrase": [spec["semantic_paraphrase"]],
            "form_control": [spec["form_control"]],
            "random_same_layer_clean": [random_map[construction]["clean"]],
            "random_same_layer_semantic": [random_map[construction]["semantic"]],
            "random_same_layer_form": [random_map[construction]["form"]],
            "clean_plus_semantic": [spec["constructional_clean"], spec["semantic_paraphrase"]],
            "random_same_layer_clean_plus_semantic": [random_map[construction]["clean"], random_map[construction]["semantic"]],
        }
    return plans, random_map


def plans_for_batch(batch: list[dict], sentence_indices: list[list[int]], ablation_name: str, feature_plans: dict, layers: list[int]) -> dict[int, list[dict]]:
    by_layer = {layer: [] for layer in layers}
    for job, tok_idx in zip(batch, sentence_indices):
        construction = str(job["construction"])
        specs = feature_plans[construction][ablation_name]
        layer_to_features = defaultdict(list)
        for spec in specs:
            layer_to_features[int(spec["layer"])].append(int(spec["feature"]))
        for layer in layers:
            by_layer[layer].append({"token_indices": tok_idx, "features": layer_to_features.get(layer, [])})
    return by_layer


@torch.no_grad()
def score_jobs(model, tokenizer, jobs: list[dict], args, choice_ids: dict[str, int], hook_manager: HookManager | None, ablation_name: str, feature_plans: dict, layers: list[int]) -> pd.DataFrame:
    rows = []
    for batch in tqdm(list(batch_iter(jobs, args.batch_size)), desc=ablation_name):
        prompts = [job["prompt"] for job in batch]
        encoded_cpu = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_offsets_mapping=True,
        )
        offsets = encoded_cpu.pop("offset_mapping").cpu().numpy()
        attention_cpu = encoded_cpu["attention_mask"].cpu().numpy()
        sentence_indices = []
        for batch_pos, job in enumerate(batch):
            valid_len = int(attention_cpu[batch_pos].sum())
            token_indices = sentence_token_indices(offsets[batch_pos], valid_len, int(job["sentence_start_char"]), int(job["sentence_end_char"]))
            sentence_indices.append(token_indices)
        encoded = encoded_cpu.to(args.device)
        if hook_manager is not None:
            hook_manager.current_plans = plans_for_batch(batch, sentence_indices, ablation_name, feature_plans, layers)
        outputs = model(**encoded, use_cache=False)
        valid_lengths = encoded["attention_mask"].sum(dim=1) - 1
        batch_idx = torch.arange(encoded["input_ids"].shape[0], device=encoded["input_ids"].device)
        logits = outputs.logits[batch_idx, valid_lengths]
        log_probs = torch.log_softmax(logits, dim=-1).float().cpu().numpy()
        for batch_pos, job in enumerate(batch):
            method = job["method"]
            if method in {"zh_ab", "en_ab"}:
                logp_a = float(log_probs[batch_pos, choice_ids["A"]])
                logp_b = float(log_probs[batch_pos, choice_ids["B"]])
                yes_score = logp_a - logp_b if job["option_A_meaning"] == "yes" else logp_b - logp_a
                rows.append({"source_id": job["source_id"], "construction": job["construction"], "source_condition": job["source_condition"], "label": to_bool(job["label"]), "method": method, "prompt_variant": job["prompt_variant"], "yes_score": yes_score, "logp_A": logp_a, "logp_B": logp_b})
            else:
                logp_yes = float(log_probs[batch_pos, choice_ids["Yes"]])
                logp_no = float(log_probs[batch_pos, choice_ids["No"]])
                rows.append({"source_id": job["source_id"], "construction": job["construction"], "source_condition": job["source_condition"], "label": to_bool(job["label"]), "method": method, "prompt_variant": job["prompt_variant"], "yes_score": logp_yes - logp_no, "logp_Yes": logp_yes, "logp_No": logp_no})
        del outputs
    if hook_manager is not None:
        hook_manager.current_plans = {}
    return pd.DataFrame(rows)


def raw_to_feature_table(score_df: pd.DataFrame, prior_lookup: dict[tuple[str, str], float]) -> pd.DataFrame:
    meta_cols = ["source_id", "construction", "source_condition", "label"]
    meta = score_df[meta_cols].drop_duplicates("source_id")
    out = meta.copy()
    for method in ["zh_ab", "en_ab", "en_fewshot_yesno"]:
        sub = score_df[score_df["method"] == method].groupby("source_id", dropna=False)["yes_score"].mean().reset_index()
        raw_col = f"{method}_raw"
        cal_col = f"{method}_cal"
        sub = sub.rename(columns={"yes_score": raw_col})
        out = out.merge(sub, on="source_id", how="left")
        out[cal_col] = [row[raw_col] - prior_lookup[(str(row["construction"]), method)] for _, row in out.iterrows()]
    return out


def build_prior_lookup(feature_table: pd.DataFrame) -> dict[tuple[str, str], float]:
    lookup = {}
    for construction, sub in feature_table.groupby("construction"):
        for method in ["zh_ab", "en_ab", "en_fewshot_yesno"]:
            prior = (sub[f"{method}_raw"] - sub[f"{method}_cal"]).median()
            lookup[(str(construction), method)] = float(prior)
    return lookup


def apply_calibrator(feature_df: pd.DataFrame, calibrator_models: dict) -> pd.DataFrame:
    frames = []
    for construction, sub in feature_df.groupby("construction"):
        model = calibrator_models[construction]
        cols = model["feature_cols"]
        X = sub[cols].to_numpy(float)
        mean = np.asarray(model["scaler_mean"], dtype=float)
        scale = np.asarray(model["scaler_scale"], dtype=float)
        coef = np.asarray(model["coef"], dtype=float)
        intercept = float(model["intercept"])
        z = (X - mean) / scale
        score = z @ coef + intercept
        prob = 1 / (1 + np.exp(-score))
        tmp = sub.copy()
        tmp["ensemble_score"] = score
        tmp["ensemble_prob"] = prob
        tmp["ensemble_pred"] = score > 0
        tmp["accuracy"] = tmp["ensemble_pred"].to_numpy(bool) == tmp["label"].to_numpy(bool)
        tmp["logit_gap"] = np.where(tmp["label"].to_numpy(bool), score, -score)
        frames.append(tmp)
    return pd.concat(frames, ignore_index=True)


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, n_boot: int) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan")
    if n_boot <= 0:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize_with_deltas(pred_df: pd.DataFrame, rng: np.random.Generator, n_boot: int, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, sub in pred_df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        delta_acc = sub["accuracy"].astype(float).to_numpy() - sub["baseline_accuracy"].astype(float).to_numpy()
        delta_gap = sub["logit_gap"].to_numpy(float) - sub["baseline_logit_gap"].to_numpy(float)
        acc_ci = bootstrap_ci(delta_acc, rng, n_boot)
        gap_ci = bootstrap_ci(delta_gap, rng, n_boot)
        row = {col: key for col, key in zip(group_cols, keys)}
        row.update({
            "n": int(len(sub)),
            "baseline_accuracy": float(sub["baseline_accuracy"].mean()),
            "ablated_accuracy": float(sub["accuracy"].mean()),
            "delta_accuracy": float(delta_acc.mean()),
            "delta_accuracy_ci_low": acc_ci[0],
            "delta_accuracy_ci_high": acc_ci[1],
            "baseline_logit_gap_mean": float(sub["baseline_logit_gap"].mean()),
            "ablated_logit_gap_mean": float(sub["logit_gap"].mean()),
            "delta_logit_gap_mean": float(delta_gap.mean()),
            "delta_logit_gap_ci_low": gap_ci[0],
            "delta_logit_gap_ci_high": gap_ci[1],
            "delta_logit_gap_median": float(np.median(delta_gap)),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    if not args.allow_non_compute2 and socket.gethostname() != "compute2":
        raise RuntimeError(f"This script is intended to run on compute2; current host is {socket.gethostname()}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = pd.read_csv(args.dataset)
    dataset["source_id"] = dataset["source_id"].astype(str)
    if args.limit is not None:
        dataset = dataset.head(args.limit).copy()
    full_rows = read_jsonl(args.full_dataset)
    jobs = build_prompt_jobs(dataset, full_rows)

    tokenizer, model = load_local_gemma(args.model_dir, device=args.device, torch_dtype=args.dtype)
    tokenizer.padding_side = "right"
    choice_ids = {choice: one_token_id(tokenizer, choice) for choice in ["A", "B", "Yes", "No"]}

    sae_paths = {inspect_sae(path).layer: path for path in find_sae_param_files(args.sae_root)}
    layers = sorted({spec[k]["layer"] for spec in SELECTED_FEATURES.values() for k in ["constructional_clean", "semantic_paraphrase", "form_control"]})
    dtype = next(model.parameters()).dtype
    device = torch.device(args.device)
    layer_ablators = {}
    for layer in layers:
        info = inspect_sae(sae_paths[layer])
        validate_model_for_sae(model, layer=info.layer, sae_d_in=info.d_in)
        layer_ablators[layer] = LayerAblator(sae_paths[layer], device=device, dtype=dtype)

    feature_plans, random_map = build_feature_plans(layer_ablators, args.seed)
    requested = list(dict.fromkeys(args.ablation))
    for name in requested:
        if name not in DEFAULT_ABLATIONS:
            raise ValueError(f"Unknown ablation {name}. Choices: {DEFAULT_ABLATIONS}")

    feature_table = pd.read_csv(args.feature_table)
    prior_lookup = build_prior_lookup(feature_table)
    calibrator_models = json.loads(Path(args.calibrator_models).read_text(encoding="utf-8"))

    all_predictions = []
    all_method_scores = []
    baseline_pred = None

    for ablation_name in requested:
        if ablation_name == "baseline":
            score_df = score_jobs(model, tokenizer, jobs, args, choice_ids, None, ablation_name, feature_plans, layers)
        else:
            with HookManager(model, layer_ablators) as hooks:
                score_df = score_jobs(model, tokenizer, jobs, args, choice_ids, hooks, ablation_name, feature_plans, layers)
        score_df["ablation"] = ablation_name
        all_method_scores.append(score_df)
        feat_df = raw_to_feature_table(score_df, prior_lookup)
        pred = apply_calibrator(feat_df, calibrator_models)
        pred["ablation"] = ablation_name
        if ablation_name == "baseline":
            baseline_pred = pred[["source_id", "ensemble_score", "ensemble_prob", "ensemble_pred", "accuracy", "logit_gap"]].rename(columns={
                "ensemble_score": "baseline_ensemble_score",
                "ensemble_prob": "baseline_ensemble_prob",
                "ensemble_pred": "baseline_ensemble_pred",
                "accuracy": "baseline_accuracy",
                "logit_gap": "baseline_logit_gap",
            })
        all_predictions.append(pred)

    predictions = pd.concat(all_predictions, ignore_index=True)
    if baseline_pred is None:
        raise RuntimeError("baseline ablation must be included for deltas")
    predictions = predictions.merge(baseline_pred, on="source_id", how="left")
    predictions["delta_accuracy"] = predictions["accuracy"].astype(float) - predictions["baseline_accuracy"].astype(float)
    predictions["delta_logit_gap"] = predictions["logit_gap"] - predictions["baseline_logit_gap"]
    predictions.to_csv(out_dir / "ablation_predictions.csv", index=False)
    pd.concat(all_method_scores, ignore_index=True).to_csv(out_dir / "ablation_method_prompt_scores.csv", index=False)

    non_baseline = predictions[predictions["ablation"] != "baseline"].copy()
    rng = np.random.default_rng(args.seed + 1000)
    summarize_with_deltas(non_baseline, rng, args.bootstrap_samples, ["ablation"]).to_csv(out_dir / "ablation_summary_overall.csv", index=False)
    summarize_with_deltas(non_baseline, rng, args.bootstrap_samples, ["ablation", "construction"]).to_csv(out_dir / "ablation_summary_by_construction.csv", index=False)
    summarize_with_deltas(non_baseline, rng, args.bootstrap_samples, ["ablation", "construction", "source_condition"]).to_csv(out_dir / "ablation_summary_by_construction_condition.csv", index=False)
    summarize_with_deltas(non_baseline, rng, args.bootstrap_samples, ["ablation", "source_condition"]).to_csv(out_dir / "ablation_summary_by_condition.csv", index=False)

    config = {
        "dataset": args.dataset,
        "feature_table": args.feature_table,
        "calibrator_models": args.calibrator_models,
        "model_dir": args.model_dir,
        "sae_root": args.sae_root,
        "ablation_scope": "final judged sentence tokens only, located by character offsets; prompt questions/options/few-shot examples are not ablated",
        "ablation_method": "SAE feature removal: hidden_state -= activation(feature) * W_dec[feature] at the selected SAE layer output",
        "requested_ablations": requested,
        "selected_features": SELECTED_FEATURES,
        "random_same_layer_features": random_map,
        "prior_lookup": {f"{k[0]}::{k[1]}": v for k, v in prior_lookup.items()},
        "bootstrap_samples": args.bootstrap_samples,
        "seed": args.seed,
        "num_samples": int(len(dataset)),
        "num_prompt_jobs": int(len(jobs)),
    }
    (out_dir / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Overall ablation summary")
    print(pd.read_csv(out_dir / "ablation_summary_overall.csv").to_string(index=False))
    print(f"\nWrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
