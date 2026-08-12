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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (PROJECT_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import run_meaning_feature_ablation as base
from goushi_sae.modeling import load_local_gemma, validate_model_for_sae
from goushi_sae.sae import find_sae_param_files, inspect_sae


FEATURE_TYPES = ["constructional_clean", "semantic_paraphrase", "form_control"]
CONDITIONS = ["positive", "meaning_control", "form_control", "unrelated"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 10 activation-matched same-layer random controls for meaning ablations."
    )
    parser.add_argument(
        "--dataset",
        default="/home/s202510009/workspace/sihan/goushi/outputs/usable_meaning_ablation_dataset/meaning_ablation_eval_dataset.csv",
    )
    parser.add_argument(
        "--full-dataset",
        default="/home/s202510009/workspace/sihan/goushi/dataset/construction_dataset_final.jsonl",
    )
    parser.add_argument(
        "--activation-root",
        default="/home/s202510009/workspace/sihan/goushi/outputs/sae_activations",
    )
    parser.add_argument(
        "--matching-scope-label",
        default="bare-sentence max SAE activations on the fixed evaluation set",
    )
    parser.add_argument(
        "--existing-ablation-dir",
        default="/home/s202510009/workspace/sihan/goushi/outputs/meaning_feature_ablation",
    )
    parser.add_argument("--reuse-random-dir", default=None)
    parser.add_argument("--reuse-mapping", default=None)
    parser.add_argument(
        "--feature-table",
        default="/home/s202510009/workspace/sihan/goushi/outputs/meaning_method_search/ensemble_feature_table.csv",
    )
    parser.add_argument(
        "--calibrator-models",
        default="/home/s202510009/workspace/sihan/goushi/outputs/usable_meaning_ablation_dataset/full_calibrator_models.json",
    )
    parser.add_argument("--model-dir", default="/home/s202510009/workspace/sihan/gemma-2-2b")
    parser.add_argument(
        "--sae-root", default="/home/s202510009/workspace/sihan/gemma-scope-2b-pt-res"
    )
    parser.add_argument(
        "--output-dir",
        default="/home/s202510009/workspace/sihan/goushi/outputs/meaning_matched_random_ablation",
    )
    parser.add_argument("--n-random", type=int, default=10)
    parser.add_argument("--active-rate-caliper", type=float, default=0.05)
    parser.add_argument("--mean-ratio-caliper", type=float, default=2.0)
    parser.add_argument("--zero-condition-mean-ceiling", type=float, default=0.0)
    parser.add_argument("--cosine-threshold", type=float, default=0.90)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--seed", type=int, default=20260811)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--match-only", action="store_true")
    parser.add_argument("--allow-non-compute2", action="store_true")
    return parser.parse_args()


def selected_by_layer() -> dict[int, set[int]]:
    out: dict[int, set[int]] = defaultdict(set)
    for construction_spec in base.SELECTED_FEATURES.values():
        for feature_type in FEATURE_TYPES:
            spec = construction_spec[feature_type]
            out[int(spec["layer"])].add(int(spec["feature"]))
    return out


def activation_profile(
    values: np.ndarray, conditions: np.ndarray
) -> tuple[dict[str, float], np.ndarray]:
    stats: dict[str, float] = {
        "active_rate": float((values > 0).mean()),
        "mean_activation": float(values.mean()),
        "p95_activation": float(np.percentile(values, 95)),
    }
    vector = []
    for condition in CONDITIONS:
        part = values[conditions == condition]
        rate = (part > 0).mean(axis=0)
        mean = part.mean(axis=0)
        p95 = np.percentile(part, 95, axis=0)
        if values.ndim == 1:
            stats[f"{condition}_active_rate"] = float(rate)
            stats[f"{condition}_mean_activation"] = float(mean)
            stats[f"{condition}_p95_activation"] = float(p95)
        vector.extend([rate, np.log1p(mean), np.log1p(p95)])
    return stats, np.asarray(vector)


def candidate_profiles(values: np.ndarray, conditions: np.ndarray) -> np.ndarray:
    vectors = []
    for condition in CONDITIONS:
        part = values[conditions == condition]
        vectors.extend(
            [
                (part > 0).mean(axis=0),
                np.log1p(part.mean(axis=0)),
                np.log1p(np.percentile(part, 95, axis=0)),
            ]
        )
    return np.stack(vectors, axis=1)


def load_eval_layer_matrix(
    activation_root: Path, layer: int, eval_ids: list[str]
) -> np.ndarray:
    arrays = np.load(
        activation_root / f"layer_{layer}" / "feature_matrix.npz", allow_pickle=True
    )
    ids = [str(value) for value in arrays["ids"]]
    index = {source_id: i for i, source_id in enumerate(ids)}
    missing = [source_id for source_id in eval_ids if source_id not in index]
    if missing:
        raise ValueError(f"Layer {layer}: {len(missing)} evaluation ids missing, e.g. {missing[:3]}")
    return arrays["features"][[index[source_id] for source_id in eval_ids]]


def decoder_cosines(params_path: Path, target_feature: int) -> tuple[np.ndarray, np.ndarray]:
    arrays = np.load(params_path)
    decoder = np.asarray(arrays["W_dec"], dtype=np.float32)
    norms = np.linalg.norm(decoder, axis=1)
    target = decoder[target_feature]
    denom = np.maximum(norms * np.linalg.norm(target), 1e-12)
    cosines = (decoder @ target) / denom
    return decoder, cosines


def choose_matches(
    dataset: pd.DataFrame,
    layer_matrices: dict[int, np.ndarray],
    sae_paths: dict[int, Path],
    args: argparse.Namespace,
) -> tuple[dict, pd.DataFrame]:
    forbidden_by_layer = selected_by_layer()
    already_chosen: dict[int, set[int]] = defaultdict(set)
    mapping: dict = {}
    diagnostics = []

    for construction, construction_spec in base.SELECTED_FEATURES.items():
        mapping[construction] = {}
        construction_mask = dataset["construction"].astype(str).to_numpy() == construction
        conditions = dataset.loc[construction_mask, "source_condition"].astype(str).to_numpy()

        for feature_type in FEATURE_TYPES:
            target_spec = construction_spec[feature_type]
            layer = int(target_spec["layer"])
            target_feature = int(target_spec["feature"])
            values = layer_matrices[layer][construction_mask]
            target_values = values[:, target_feature]
            target_stats, target_vector = activation_profile(target_values, conditions)
            profiles = candidate_profiles(values, conditions)

            active_rates = (values > 0).mean(axis=0)
            means = values.mean(axis=0)
            mean_lower = target_stats["mean_activation"] / args.mean_ratio_caliper
            mean_upper = target_stats["mean_activation"] * args.mean_ratio_caliper
            eligible = (
                (np.abs(active_rates - target_stats["active_rate"]) <= args.active_rate_caliper)
                & (means >= mean_lower)
                & (means <= mean_upper)
                & (means > 0)
            )
            for condition_index, condition in enumerate(CONDITIONS):
                target_condition_mean = target_stats[f"{condition}_mean_activation"]
                if target_condition_mean <= 1e-8:
                    candidate_condition_mean = np.expm1(
                        profiles[:, condition_index * 3 + 1]
                    )
                    eligible &= (
                        candidate_condition_mean <= args.zero_condition_mean_ceiling
                    )

            decoder, target_cosines = decoder_cosines(sae_paths[layer], target_feature)
            eligible &= np.abs(target_cosines) < args.cosine_threshold
            blocked = forbidden_by_layer[layer] | already_chosen[layer]
            if blocked:
                eligible[np.fromiter(sorted(blocked), dtype=np.int64)] = False

            candidate_idx = np.flatnonzero(eligible)
            if len(candidate_idx) < args.n_random:
                raise RuntimeError(
                    f"Only {len(candidate_idx)} matches for {construction}/{feature_type}; "
                    f"increase --active-rate-caliper or --mean-ratio-caliper"
                )

            scale = np.nanstd(profiles[candidate_idx], axis=0)
            scale = np.where(scale > 1e-8, scale, 1.0)
            distances = np.sqrt(
                np.mean(((profiles[candidate_idx] - target_vector) / scale) ** 2, axis=1)
            )
            ranked = candidate_idx[np.argsort(distances, kind="stable")]
            distance_lookup = dict(zip(candidate_idx.tolist(), distances.tolist()))

            chosen = []
            chosen_vectors = []
            for candidate in ranked:
                candidate = int(candidate)
                vector = decoder[candidate]
                vector_norm = max(float(np.linalg.norm(vector)), 1e-12)
                too_close = False
                for previous in chosen_vectors:
                    cosine = float(np.dot(vector, previous) / (vector_norm * max(float(np.linalg.norm(previous)), 1e-12)))
                    if abs(cosine) >= args.cosine_threshold:
                        too_close = True
                        break
                if too_close:
                    continue
                chosen.append(candidate)
                chosen_vectors.append(vector)
                if len(chosen) == args.n_random:
                    break
            if len(chosen) < args.n_random:
                raise RuntimeError(
                    f"Only {len(chosen)} distinct matches after pairwise cosine filtering for "
                    f"{construction}/{feature_type}"
                )

            mapping[construction][feature_type] = []
            for replicate, feature in enumerate(chosen, start=1):
                random_stats, _ = activation_profile(values[:, feature], conditions)
                item = {
                    "replicate": replicate,
                    "layer": layer,
                    "feature": feature,
                    "feature_key": f"layer_{layer}_f{feature}_matched_random_for_{feature_type}",
                }
                mapping[construction][feature_type].append(item)
                diagnostics.append(
                    {
                        "construction": construction,
                        "construction_name": construction_spec["construction_name"],
                        "feature_type": feature_type,
                        "target_layer": layer,
                        "target_feature": target_feature,
                        "random_replicate": replicate,
                        "random_feature": feature,
                        "match_distance": distance_lookup[feature],
                        "decoder_cosine_to_target": float(target_cosines[feature]),
                        "target_active_rate": target_stats["active_rate"],
                        "random_active_rate": random_stats["active_rate"],
                        "active_rate_difference": random_stats["active_rate"] - target_stats["active_rate"],
                        "target_mean_activation": target_stats["mean_activation"],
                        "random_mean_activation": random_stats["mean_activation"],
                        "mean_activation_ratio": random_stats["mean_activation"] / target_stats["mean_activation"],
                        **{
                            f"target_{condition}_{metric}": target_stats[f"{condition}_{metric}"]
                            for condition in CONDITIONS
                            for metric in ["active_rate", "mean_activation", "p95_activation"]
                        },
                        **{
                            f"random_{condition}_{metric}": random_stats[f"{condition}_{metric}"]
                            for condition in CONDITIONS
                            for metric in ["active_rate", "mean_activation", "p95_activation"]
                        },
                    }
                )
            already_chosen[layer].update(chosen)

    return mapping, pd.DataFrame(diagnostics)


def build_random_feature_plans(mapping: dict) -> tuple[dict, list[str]]:
    plans = {construction: {} for construction in base.SELECTED_FEATURES}
    names = []
    n_random = len(next(iter(mapping.values()))[FEATURE_TYPES[0]])
    for feature_type in FEATURE_TYPES:
        for replicate in range(1, n_random + 1):
            name = f"matched_random_{feature_type}_r{replicate:02d}"
            names.append(name)
            for construction in plans:
                plans[construction][name] = [mapping[construction][feature_type][replicate - 1]]
    return plans, names


def save_checkpoint(frames: list[pd.DataFrame], path: Path) -> None:
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(path, index=False)


def seed_reusable_results(mapping: dict, args: argparse.Namespace, out_dir: Path) -> None:
    if not args.reuse_random_dir or not args.reuse_mapping:
        return
    old_dir = Path(args.reuse_random_dir)
    old_mapping = json.loads(Path(args.reuse_mapping).read_text(encoding="utf-8"))
    old_predictions = pd.read_csv(old_dir / "matched_random_predictions.csv")
    old_scores = pd.read_csv(old_dir / "matched_random_method_prompt_scores.csv")
    prediction_path = out_dir / "matched_random_predictions.csv"
    score_path = out_dir / "matched_random_method_prompt_scores.csv"
    current_predictions = pd.read_csv(prediction_path) if prediction_path.exists() else pd.DataFrame()
    current_scores = pd.read_csv(score_path) if score_path.exists() else pd.DataFrame()
    existing_pairs = set()
    if not current_predictions.empty:
        existing_pairs = set(
            zip(
                current_predictions["ablation"].astype(str),
                current_predictions["construction"].astype(str),
            )
        )

    old_lookup = {}
    for construction in old_mapping:
        for feature_type in FEATURE_TYPES:
            for item in old_mapping[construction][feature_type]:
                old_lookup[(construction, feature_type, int(item["feature"]))] = (
                    f"matched_random_{feature_type}_r{int(item['replicate']):02d}"
                )

    prediction_additions = []
    score_additions = []
    for construction in mapping:
        for feature_type in FEATURE_TYPES:
            for item in mapping[construction][feature_type]:
                new_name = (
                    f"matched_random_{feature_type}_r{int(item['replicate']):02d}"
                )
                pair = (new_name, construction)
                if pair in existing_pairs:
                    continue
                old_name = old_lookup.get(
                    (construction, feature_type, int(item["feature"]))
                )
                if old_name is None:
                    continue
                pred = old_predictions[
                    (old_predictions["ablation"] == old_name)
                    & (old_predictions["construction"] == construction)
                ].copy()
                scores = old_scores[
                    (old_scores["ablation"] == old_name)
                    & (old_scores["construction"] == construction)
                ].copy()
                pred["ablation"] = new_name
                scores["ablation"] = new_name
                prediction_additions.append(pred)
                score_additions.append(scores)
                existing_pairs.add(pair)

    if prediction_additions:
        frames = ([current_predictions] if not current_predictions.empty else []) + prediction_additions
        pd.concat(frames, ignore_index=True).to_csv(prediction_path, index=False)
        frames = ([current_scores] if not current_scores.empty else []) + score_additions
        pd.concat(frames, ignore_index=True).to_csv(score_path, index=False)
        print(f"Reused {len(prediction_additions)} construction-feature runs from {old_dir}")


def run_random_ablations(
    dataset: pd.DataFrame,
    mapping: dict,
    sae_paths: dict[int, Path],
    args: argparse.Namespace,
    out_dir: Path,
) -> None:
    full_rows = base.read_jsonl(args.full_dataset)
    jobs = base.build_prompt_jobs(dataset, full_rows)
    feature_plans, ablation_names = build_random_feature_plans(mapping)

    prediction_path = out_dir / "matched_random_predictions.csv"
    prompt_score_path = out_dir / "matched_random_method_prompt_scores.csv"
    prediction_frames = [pd.read_csv(prediction_path)] if prediction_path.exists() else []
    score_frames = [pd.read_csv(prompt_score_path)] if prompt_score_path.exists() else []
    completed_pairs = set()
    for frame in prediction_frames:
        completed_pairs.update(
            zip(frame["ablation"].astype(str), frame["construction"].astype(str))
        )
    constructions = list(base.SELECTED_FEATURES)
    missing_by_name = {
        name: [
            construction
            for construction in constructions
            if (name, construction) not in completed_pairs
        ]
        for name in ablation_names
    }
    pending = [name for name in ablation_names if missing_by_name[name]]
    if not pending:
        print("All matched-random ablations are already complete.")
        return

    tokenizer, model = load_local_gemma(args.model_dir, device=args.device, torch_dtype=args.dtype)
    tokenizer.padding_side = "right"
    choice_ids = {
        choice: base.one_token_id(tokenizer, choice) for choice in ["A", "B", "Yes", "No"]
    }

    layers = sorted(sae_paths)
    dtype = next(model.parameters()).dtype
    device = torch.device(args.device)
    layer_ablators = {}
    for layer in layers:
        info = inspect_sae(sae_paths[layer])
        validate_model_for_sae(model, layer=info.layer, sae_d_in=info.d_in)
        layer_ablators[layer] = base.LayerAblator(
            sae_paths[layer], device=device, dtype=dtype
        )

    feature_table = pd.read_csv(args.feature_table)
    prior_lookup = base.build_prior_lookup(feature_table)
    calibrator_models = json.loads(Path(args.calibrator_models).read_text(encoding="utf-8"))

    for run_index, ablation_name in enumerate(pending, start=1):
        missing = set(missing_by_name[ablation_name])
        run_jobs = [job for job in jobs if str(job["construction"]) in missing]
        print(
            f"Matched-random run {run_index}/{len(pending)}: {ablation_name}; "
            f"constructions={sorted(missing)}"
        )
        with base.HookManager(model, layer_ablators) as hooks:
            score_df = base.score_jobs(
                model,
                tokenizer,
                run_jobs,
                args,
                choice_ids,
                hooks,
                ablation_name,
                feature_plans,
                layers,
            )
        score_df["ablation"] = ablation_name
        feature_df = base.raw_to_feature_table(score_df, prior_lookup)
        pred = base.apply_calibrator(feature_df, calibrator_models)
        pred["ablation"] = ablation_name
        score_frames.append(score_df)
        prediction_frames.append(pred)
        save_checkpoint(score_frames, prompt_score_path)
        save_checkpoint(prediction_frames, prediction_path)


def bootstrap_cluster_contrast(
    target_rows: pd.DataFrame,
    random_rows: pd.DataFrame,
    dataset_meta: pd.DataFrame,
    random_names: list[str],
    rng: np.random.Generator,
    n_boot: int,
    metric: str,
) -> dict[str, float]:
    baseline_col = f"baseline_{metric}"
    target = target_rows[["source_id", metric, baseline_col]].copy()
    target["target_drop"] = target[baseline_col].astype(float) - target[metric].astype(float)
    random = random_rows[["source_id", "ablation", metric]].copy()
    random = random.pivot(index="source_id", columns="ablation", values=metric)
    random = random.reindex(columns=random_names)
    merged = target.merge(random, left_on="source_id", right_index=True, how="inner")
    merged = merged.merge(dataset_meta[["source_id", "group_id"]], on="source_id", how="left")
    for name in random_names:
        merged[name] = merged[baseline_col].astype(float) - merged[name].astype(float)

    group_target = merged.groupby("group_id")["target_drop"].mean()
    group_random = merged.groupby("group_id")[random_names].mean().reindex(group_target.index)
    target_mean = float(group_target.mean())
    random_mean = float(group_random.to_numpy().mean())
    contrast_mean = target_mean - random_mean

    target_boot = np.empty(n_boot, dtype=float)
    random_boot = np.empty(n_boot, dtype=float)
    contrast_boot = np.empty(n_boot, dtype=float)
    n_groups = len(group_target)
    n_random = len(random_names)
    target_array = group_target.to_numpy(float)
    random_array = group_random.to_numpy(float)
    for i in range(n_boot):
        group_idx = rng.integers(0, n_groups, size=n_groups)
        random_idx = rng.integers(0, n_random, size=n_random)
        target_boot[i] = target_array[group_idx].mean()
        random_boot[i] = random_array[np.ix_(group_idx, random_idx)].mean()
        contrast_boot[i] = target_boot[i] - random_boot[i]

    def interval(values: np.ndarray) -> tuple[float, float]:
        return tuple(float(v) for v in np.percentile(values, [2.5, 97.5]))

    target_ci = interval(target_boot)
    random_ci = interval(random_boot)
    contrast_ci = interval(contrast_boot)
    p_two_sided = min(
        1.0,
        2.0
        * min(
            (float((contrast_boot <= 0).sum()) + 1.0) / (n_boot + 1.0),
            (float((contrast_boot >= 0).sum()) + 1.0) / (n_boot + 1.0),
        ),
    )
    return {
        "n_samples": int(len(merged)),
        "n_semantic_sets": int(n_groups),
        f"target_drop_{metric}": target_mean,
        f"target_drop_{metric}_ci_low": target_ci[0],
        f"target_drop_{metric}_ci_high": target_ci[1],
        f"random_drop_{metric}": random_mean,
        f"random_drop_{metric}_ci_low": random_ci[0],
        f"random_drop_{metric}_ci_high": random_ci[1],
        f"target_minus_random_{metric}": contrast_mean,
        f"target_minus_random_{metric}_ci_low": contrast_ci[0],
        f"target_minus_random_{metric}_ci_high": contrast_ci[1],
        f"target_minus_random_{metric}_p_two_sided": p_two_sided,
    }


def benjamini_hochberg(p_values: pd.Series) -> np.ndarray:
    values = p_values.to_numpy(float)
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * len(values) / np.arange(1, len(values) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    out = np.empty_like(adjusted)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def analyze_results(
    dataset: pd.DataFrame,
    mapping: dict,
    args: argparse.Namespace,
    out_dir: Path,
) -> pd.DataFrame:
    existing = pd.read_csv(Path(args.existing_ablation_dir) / "ablation_predictions.csv")
    random = pd.read_csv(out_dir / "matched_random_predictions.csv")
    baseline = existing[existing["ablation"] == "baseline"][
        ["source_id", "accuracy", "logit_gap"]
    ].rename(
        columns={"accuracy": "baseline_accuracy", "logit_gap": "baseline_logit_gap"}
    )
    random = random.merge(baseline, on="source_id", how="left")
    meta = dataset[["source_id", "group_id", "construction", "source_condition"]].copy()
    meta["source_id"] = meta["source_id"].astype(str)
    rows = []
    rng = np.random.default_rng(args.seed + 1000)

    for construction, construction_spec in base.SELECTED_FEATURES.items():
        for feature_type in FEATURE_TYPES:
            target = existing[
                (existing["ablation"] == feature_type)
                & (existing["construction"] == construction)
            ].copy()
            random_names = [
                f"matched_random_{feature_type}_r{replicate:02d}"
                for replicate in range(1, args.n_random + 1)
            ]
            random_sub = random[
                (random["construction"] == construction)
                & (random["ablation"].isin(random_names))
            ].copy()
            row = {
                "construction": construction,
                "construction_name": construction_spec["construction_name"],
                "feature_type": feature_type,
                "target_layer": int(construction_spec[feature_type]["layer"]),
                "target_feature": int(construction_spec[feature_type]["feature"]),
                "n_random": args.n_random,
            }
            row.update(
                bootstrap_cluster_contrast(
                    target,
                    random_sub,
                    meta,
                    random_names,
                    rng,
                    args.bootstrap_samples,
                    "accuracy",
                )
            )
            row.update(
                bootstrap_cluster_contrast(
                    target,
                    random_sub,
                    meta,
                    random_names,
                    rng,
                    args.bootstrap_samples,
                    "logit_gap",
                )
            )
            rows.append(row)

    result = pd.DataFrame(rows)
    for metric in ["accuracy", "logit_gap"]:
        p_col = f"target_minus_random_{metric}_p_two_sided"
        result[f"target_minus_random_{metric}_q_bh"] = benjamini_hochberg(result[p_col])
    result.to_csv(out_dir / "paired_target_minus_random_by_feature.csv", index=False)

    layer_matrices = {
        layer: load_eval_layer_matrix(
            Path(args.activation_root), layer, dataset["source_id"].tolist()
        )
        for layer in sorted(selected_by_layer())
    }
    active_rows = []
    for construction, construction_spec in base.SELECTED_FEATURES.items():
        construction_mask = dataset["construction"].astype(str).to_numpy() == construction
        for feature_type in FEATURE_TYPES:
            spec = construction_spec[feature_type]
            layer = int(spec["layer"])
            feature = int(spec["feature"])
            active_mask = construction_mask & (layer_matrices[layer][:, feature] > 0)
            active_ids = set(dataset.loc[active_mask, "source_id"].astype(str))
            random_names = [
                f"matched_random_{feature_type}_r{replicate:02d}"
                for replicate in range(1, args.n_random + 1)
            ]
            target = existing[
                (existing["ablation"] == feature_type)
                & (existing["construction"] == construction)
                & (existing["source_id"].astype(str).isin(active_ids))
            ].copy()
            random_sub = random[
                (random["construction"] == construction)
                & (random["ablation"].isin(random_names))
                & (random["source_id"].astype(str).isin(active_ids))
            ].copy()
            row = {
                "construction": construction,
                "construction_name": construction_spec["construction_name"],
                "feature_type": feature_type,
                "target_layer": layer,
                "target_feature": feature,
                "subset": "target_active_in_prompt_sentence_span",
                "n_random": args.n_random,
            }
            row.update(
                bootstrap_cluster_contrast(
                    target,
                    random_sub,
                    meta,
                    random_names,
                    rng,
                    args.bootstrap_samples,
                    "accuracy",
                )
            )
            row.update(
                bootstrap_cluster_contrast(
                    target,
                    random_sub,
                    meta,
                    random_names,
                    rng,
                    args.bootstrap_samples,
                    "logit_gap",
                )
            )
            active_rows.append(row)
    active_result = pd.DataFrame(active_rows)
    for metric in ["accuracy", "logit_gap"]:
        p_col = f"target_minus_random_{metric}_p_two_sided"
        active_result[f"target_minus_random_{metric}_q_bh"] = benjamini_hochberg(
            active_result[p_col]
        )
    active_result.to_csv(
        out_dir / "paired_target_minus_random_target_active.csv", index=False
    )

    condition_rows = []
    for construction, construction_spec in base.SELECTED_FEATURES.items():
        for feature_type in FEATURE_TYPES:
            random_names = [
                f"matched_random_{feature_type}_r{replicate:02d}"
                for replicate in range(1, args.n_random + 1)
            ]
            for condition in CONDITIONS:
                ids = set(
                    meta.loc[
                        (meta["construction"] == construction)
                        & (meta["source_condition"] == condition),
                        "source_id",
                    ]
                )
                target = existing[
                    (existing["ablation"] == feature_type)
                    & (existing["construction"] == construction)
                    & (existing["source_id"].astype(str).isin(ids))
                ].copy()
                random_sub = random[
                    (random["construction"] == construction)
                    & (random["ablation"].isin(random_names))
                    & (random["source_id"].astype(str).isin(ids))
                ].copy()
                row = {
                    "construction": construction,
                    "construction_name": construction_spec["construction_name"],
                    "feature_type": feature_type,
                    "source_condition": condition,
                }
                row.update(
                    bootstrap_cluster_contrast(
                        target,
                        random_sub,
                        meta,
                        random_names,
                        rng,
                        args.bootstrap_samples,
                        "accuracy",
                    )
                )
                row.update(
                    bootstrap_cluster_contrast(
                        target,
                        random_sub,
                        meta,
                        random_names,
                        rng,
                        args.bootstrap_samples,
                        "logit_gap",
                    )
                )
                condition_rows.append(row)
    pd.DataFrame(condition_rows).to_csv(
        out_dir / "paired_target_minus_random_by_feature_condition.csv", index=False
    )
    return result


def main() -> None:
    args = parse_args()
    if not args.allow_non_compute2 and socket.gethostname() != "compute2":
        raise RuntimeError(
            f"This experiment must run on compute2; current host is {socket.gethostname()}"
        )
    if args.n_random < 2:
        raise ValueError("--n-random must be at least 2")
    if args.mean_ratio_caliper <= 1:
        raise ValueError("--mean-ratio-caliper must be greater than 1")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = pd.read_csv(args.dataset)
    dataset["source_id"] = dataset["source_id"].astype(str)
    layers = sorted(selected_by_layer())
    sae_paths = {
        inspect_sae(path).layer: Path(path) for path in find_sae_param_files(args.sae_root)
    }
    sae_paths = {layer: sae_paths[layer] for layer in layers}
    layer_matrices = {
        layer: load_eval_layer_matrix(
            Path(args.activation_root), layer, dataset["source_id"].tolist()
        )
        for layer in layers
    }

    mapping_path = out_dir / "matched_random_features.json"
    diagnostics_path = out_dir / "matching_diagnostics.csv"
    if mapping_path.exists() and diagnostics_path.exists():
        mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
        diagnostics = pd.read_csv(diagnostics_path)
    else:
        mapping, diagnostics = choose_matches(dataset, layer_matrices, sae_paths, args)
        mapping_path.write_text(
            json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        diagnostics.to_csv(diagnostics_path, index=False)

    print(
        diagnostics[
            [
                "construction",
                "feature_type",
                "target_layer",
                "target_feature",
                "random_feature",
                "target_active_rate",
                "random_active_rate",
                "mean_activation_ratio",
                "decoder_cosine_to_target",
            ]
        ].to_string(index=False)
    )
    if args.match_only:
        print(f"\nMatching diagnostics written to {diagnostics_path}")
        return

    seed_reusable_results(mapping, args, out_dir)
    run_random_ablations(dataset, mapping, sae_paths, args, out_dir)
    result = analyze_results(dataset, mapping, args, out_dir)
    config = {
        **vars(args),
        "hostname": socket.gethostname(),
        "selected_features": base.SELECTED_FEATURES,
        "matching_scope": args.matching_scope_label,
        "matching_profile": "nearest standardized condition-wise active rate, log1p mean activation, and log1p p95 activation",
        "calipers": {
            "absolute_active_rate_difference": args.active_rate_caliper,
            "mean_activation_ratio": [
                1.0 / args.mean_ratio_caliper,
                args.mean_ratio_caliper,
            ],
            "zero_target_condition_mean_ceiling": args.zero_condition_mean_ceiling,
        },
        "near_duplicate_rule": f"exclude abs decoder cosine >= {args.cosine_threshold}",
        "random_ablation_rule": "each matched random latent is ablated separately; the 10 random effects are averaged",
        "contrast": "(baseline - target ablation) - mean_k(baseline - random_k ablation)",
        "bootstrap": "hierarchical paired bootstrap: resample semantic group_id clusters and the 10 random-latent identities with replacement",
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nPaired target-minus-random results")
    print(result.to_string(index=False))
    print(f"\nWrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
