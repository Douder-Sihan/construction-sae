#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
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

import run_form_pairwise_feature_ablation as form
import run_matched_random_meaning_ablation as matched
import run_meaning_feature_ablation as base
from goushi_sae.modeling import load_local_gemma, validate_model_for_sae
from goushi_sae.sae import find_sae_param_files, inspect_sae


FEATURE_TYPES = ["constructional_clean", "form_control"]
CONDITIONS = ["positive", "form_control"]
TARGET_ABLATIONS = {
    "constructional_clean": "constructional_clean",
    "form_control": "form_control",
    "clean_plus_form": "clean_plus_form",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 10 same-layer activation-matched random controls for form ablations."
    )
    parser.add_argument(
        "--dataset",
        default="/home/s202510009/workspace/sihan/goushi/outputs/form_pairwise_feature_ablation/form_pairwise_eval_dataset.csv",
    )
    parser.add_argument(
        "--activation-root",
        default="/home/s202510009/workspace/sihan/goushi/outputs/form_pair_prompt_sae_activations_batch16",
    )
    parser.add_argument(
        "--existing-ablation-dir",
        default="/home/s202510009/workspace/sihan/goushi/outputs/form_pairwise_feature_ablation",
    )
    parser.add_argument("--model-dir", default="/home/s202510009/workspace/sihan/gemma-2-2b")
    parser.add_argument(
        "--sae-root", default="/home/s202510009/workspace/sihan/gemma-scope-2b-pt-res"
    )
    parser.add_argument(
        "--output-dir",
        default="/home/s202510009/workspace/sihan/goushi/outputs/form_matched_random_ablation_batch16",
    )
    parser.add_argument("--n-random", type=int, default=10)
    parser.add_argument("--active-rate-caliper", type=float, default=0.10)
    parser.add_argument("--mean-ratio-caliper", type=float, default=3.0)
    parser.add_argument("--zero-condition-mean-ceiling", type=float, default=0.30)
    parser.add_argument("--cosine-threshold", type=float, default=0.90)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--ablate-side", default="both", choices=["both", "positive", "form_control"])
    parser.add_argument("--match-only", action="store_true")
    parser.add_argument("--allow-non-compute2", action="store_true")
    return parser.parse_args()


def selected_by_layer() -> dict[int, set[int]]:
    out: dict[int, set[int]] = defaultdict(set)
    for construction_spec in base.SELECTED_FEATURES.values():
        for feature_type in ["constructional_clean", "semantic_paraphrase", "form_control"]:
            spec = construction_spec[feature_type]
            out[int(spec["layer"])].add(int(spec["feature"]))
    return out


def activation_profile(
    values: np.ndarray, conditions: np.ndarray
) -> tuple[dict[str, float], np.ndarray]:
    stats = {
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


def load_layer_matrix(root: Path, layer: int, source_ids: list[str]) -> np.ndarray:
    arrays = np.load(root / f"layer_{layer}" / "feature_matrix.npz", allow_pickle=True)
    ids = [str(value) for value in arrays["ids"]]
    index = {source_id: i for i, source_id in enumerate(ids)}
    missing = [source_id for source_id in source_ids if source_id not in index]
    if missing:
        raise ValueError(f"Layer {layer}: missing ids {missing[:3]}")
    return arrays["features"][[index[source_id] for source_id in source_ids]]


def choose_matches(
    metadata: pd.DataFrame,
    matrices: dict[int, np.ndarray],
    sae_paths: dict[int, Path],
    args: argparse.Namespace,
) -> tuple[dict, pd.DataFrame]:
    forbidden = selected_by_layer()
    already_chosen: dict[int, set[int]] = defaultdict(set)
    mapping = {}
    diagnostics = []

    for construction, construction_spec in base.SELECTED_FEATURES.items():
        mapping[construction] = {}
        construction_mask = metadata["construction"].astype(str).to_numpy() == construction
        conditions = metadata.loc[construction_mask, "source_condition"].astype(str).to_numpy()
        for feature_type in FEATURE_TYPES:
            target_spec = construction_spec[feature_type]
            layer = int(target_spec["layer"])
            target_feature = int(target_spec["feature"])
            values = matrices[layer][construction_mask]
            target_values = values[:, target_feature]
            target_stats, target_vector = activation_profile(target_values, conditions)
            profiles = candidate_profiles(values, conditions)

            active_rates = (values > 0).mean(axis=0)
            means = values.mean(axis=0)
            lower = target_stats["mean_activation"] / args.mean_ratio_caliper
            upper = target_stats["mean_activation"] * args.mean_ratio_caliper
            eligible = (
                (np.abs(active_rates - target_stats["active_rate"]) <= args.active_rate_caliper)
                & (means >= lower)
                & (means <= upper)
                & (means > 0)
            )
            for condition_index, condition in enumerate(CONDITIONS):
                if target_stats[f"{condition}_mean_activation"] <= 1e-8:
                    candidate_mean = np.expm1(profiles[:, condition_index * 3 + 1])
                    eligible &= candidate_mean <= args.zero_condition_mean_ceiling

            decoder, target_cosines = matched.decoder_cosines(
                sae_paths[layer], target_feature
            )
            eligible &= np.abs(target_cosines) < args.cosine_threshold
            blocked = forbidden[layer] | already_chosen[layer]
            if blocked:
                eligible[np.fromiter(sorted(blocked), dtype=np.int64)] = False
            candidates = np.flatnonzero(eligible)
            if len(candidates) < args.n_random:
                raise RuntimeError(
                    f"Only {len(candidates)} matches for {construction}/{feature_type}"
                )

            scale = np.nanstd(profiles[candidates], axis=0)
            scale = np.where(scale > 1e-8, scale, 1.0)
            distances = np.sqrt(
                np.mean(((profiles[candidates] - target_vector) / scale) ** 2, axis=1)
            )
            ranked = candidates[np.argsort(distances, kind="stable")]
            distance_lookup = dict(zip(candidates.tolist(), distances.tolist()))

            chosen = []
            chosen_vectors = []
            for candidate in ranked:
                candidate = int(candidate)
                vector = decoder[candidate]
                norm = max(float(np.linalg.norm(vector)), 1e-12)
                if any(
                    abs(
                        float(
                            np.dot(vector, previous)
                            / (norm * max(float(np.linalg.norm(previous)), 1e-12))
                        )
                    )
                    >= args.cosine_threshold
                    for previous in chosen_vectors
                ):
                    continue
                chosen.append(candidate)
                chosen_vectors.append(vector)
                if len(chosen) == args.n_random:
                    break
            if len(chosen) < args.n_random:
                raise RuntimeError(
                    f"Only {len(chosen)} distinct matches for {construction}/{feature_type}"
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
                        "active_rate_difference": random_stats["active_rate"]
                        - target_stats["active_rate"],
                        "target_mean_activation": target_stats["mean_activation"],
                        "random_mean_activation": random_stats["mean_activation"],
                        "mean_activation_ratio": random_stats["mean_activation"]
                        / target_stats["mean_activation"],
                        **{
                            f"target_{condition}_{metric}": target_stats[
                                f"{condition}_{metric}"
                            ]
                            for condition in CONDITIONS
                            for metric in ["active_rate", "mean_activation", "p95_activation"]
                        },
                        **{
                            f"random_{condition}_{metric}": random_stats[
                                f"{condition}_{metric}"
                            ]
                            for condition in CONDITIONS
                            for metric in ["active_rate", "mean_activation", "p95_activation"]
                        },
                    }
                )
            already_chosen[layer].update(chosen)
    return mapping, pd.DataFrame(diagnostics)


def build_plans(mapping: dict, n_random: int) -> tuple[dict, list[str]]:
    plans = {construction: {} for construction in base.SELECTED_FEATURES}
    names = []
    for replicate in range(1, n_random + 1):
        clean_name = f"matched_random_constructional_clean_r{replicate:02d}"
        form_name = f"matched_random_form_control_r{replicate:02d}"
        joint_name = f"matched_random_clean_plus_form_r{replicate:02d}"
        names.extend([clean_name, form_name, joint_name])
        for construction in plans:
            clean = mapping[construction]["constructional_clean"][replicate - 1]
            form_spec = mapping[construction]["form_control"][replicate - 1]
            plans[construction][clean_name] = [clean]
            plans[construction][form_name] = [form_spec]
            plans[construction][joint_name] = [clean, form_spec]
    return plans, names


def save_frames(frames: list[pd.DataFrame], path: Path, keys: list[str]) -> None:
    pd.concat(frames, ignore_index=True).drop_duplicates(keys, keep="last").to_csv(
        path, index=False
    )


def run_predictions(
    dataset: pd.DataFrame,
    mapping: dict,
    sae_paths: dict[int, Path],
    args: argparse.Namespace,
    out_dir: Path,
) -> list[str]:
    plans, names = build_plans(mapping, args.n_random)
    prediction_path = out_dir / "matched_random_predictions.csv"
    score_path = out_dir / "matched_random_prompt_scores.csv"
    prediction_frames = [pd.read_csv(prediction_path)] if prediction_path.exists() else []
    score_frames = [pd.read_csv(score_path)] if score_path.exists() else []
    completed = set()
    for frame in prediction_frames:
        completed.update(frame["ablation"].astype(str).unique())
    pending = [name for name in names if name not in completed]
    if not pending:
        print("All form matched-random predictions already exist.")
        return names

    jobs = form.build_prompt_jobs(dataset)
    tokenizer, model = load_local_gemma(
        args.model_dir, device=args.device, torch_dtype=args.dtype
    )
    tokenizer.padding_side = "right"
    choice_ids = {choice: base.one_token_id(tokenizer, choice) for choice in ["A", "B"]}
    layers = sorted(sae_paths)
    dtype = next(model.parameters()).dtype
    device = torch.device(args.device)
    layer_ablators = {}
    for layer in layers:
        info = inspect_sae(sae_paths[layer])
        validate_model_for_sae(model, layer=layer, sae_d_in=info.d_in)
        layer_ablators[layer] = base.LayerAblator(
            sae_paths[layer], device=device, dtype=dtype
        )

    for index, name in enumerate(pending, start=1):
        print(f"Form matched random {index}/{len(pending)}: {name}")
        with base.HookManager(model, layer_ablators) as hooks:
            score_df = form.score_jobs(
                model,
                tokenizer,
                jobs,
                args,
                choice_ids,
                hooks,
                name,
                plans,
                layers,
            )
        score_df["ablation"] = name
        pred = form.scores_to_predictions(score_df)
        pred["ablation"] = name
        score_frames.append(score_df)
        prediction_frames.append(pred)
        save_frames(score_frames, score_path, ["pair_id", "prompt_variant", "ablation"])
        save_frames(prediction_frames, prediction_path, ["pair_id", "ablation"])
    return names


def analyze(
    dataset: pd.DataFrame,
    args: argparse.Namespace,
    out_dir: Path,
) -> pd.DataFrame:
    existing = pd.read_csv(Path(args.existing_ablation_dir) / "ablation_predictions.csv")
    random = pd.read_csv(out_dir / "matched_random_predictions.csv")
    for frame in (existing, random):
        frame["pair_id"] = frame["pair_id"].astype(str)
        frame["source_id"] = frame["pair_id"]

    baseline = existing[existing["ablation"] == "baseline"][
        ["source_id", "accuracy", "logit_gap"]
    ].rename(
        columns={"accuracy": "baseline_accuracy", "logit_gap": "baseline_logit_gap"}
    )
    random = random.merge(baseline, on="source_id", how="left")
    meta = dataset[["pair_id", "group_id", "construction"]].copy()
    meta["source_id"] = meta["pair_id"].astype(str)
    meta["group_id"] = (
        meta["construction"].astype(str) + "::" + meta["group_id"].astype(str)
    )

    rows = []
    rng = np.random.default_rng(args.seed + 1000)
    for construction, construction_spec in base.SELECTED_FEATURES.items():
        for ablation in TARGET_ABLATIONS:
            random_base = {
                "constructional_clean": "matched_random_constructional_clean",
                "form_control": "matched_random_form_control",
                "clean_plus_form": "matched_random_clean_plus_form",
            }[ablation]
            random_names = [
                f"{random_base}_r{replicate:02d}"
                for replicate in range(1, args.n_random + 1)
            ]
            target = existing[
                (existing["construction"] == construction)
                & (existing["ablation"] == TARGET_ABLATIONS[ablation])
            ].copy()
            random_sub = random[
                (random["construction"] == construction)
                & random["ablation"].isin(random_names)
            ].copy()
            row = {
                "construction": construction,
                "construction_name": construction_spec["construction_name"],
                "ablation": ablation,
                "n_random": args.n_random,
            }
            for metric in ["accuracy", "logit_gap"]:
                row.update(
                    matched.bootstrap_cluster_contrast(
                        target,
                        random_sub,
                        meta,
                        random_names,
                        rng,
                        args.bootstrap_samples,
                        metric,
                    )
                )
            rows.append(row)

    result = pd.DataFrame(rows)
    for metric in ["accuracy", "logit_gap"]:
        p_col = f"target_minus_random_{metric}_p_two_sided"
        result[f"target_minus_random_{metric}_q_bh"] = matched.benjamini_hochberg(
            result[p_col]
        )
    result.to_csv(out_dir / "paired_target_minus_random_by_ablation.csv", index=False)
    return result


def main() -> None:
    args = parse_args()
    if not args.allow_non_compute2 and socket.gethostname() != "compute2":
        raise RuntimeError(f"Must run on compute2; current host is {socket.gethostname()}")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = pd.read_csv(args.dataset)
    metadata = pd.read_csv(Path(args.activation_root) / "metadata.csv")
    metadata["source_id"] = metadata["source_id"].astype(str)

    sae_paths = {
        inspect_sae(path).layer: Path(path) for path in find_sae_param_files(args.sae_root)
    }
    layers = sorted(
        {
            int(spec[feature_type]["layer"])
            for spec in base.SELECTED_FEATURES.values()
            for feature_type in FEATURE_TYPES
        }
    )
    sae_paths = {layer: sae_paths[layer] for layer in layers}
    matrices = {
        layer: load_layer_matrix(
            Path(args.activation_root), layer, metadata["source_id"].tolist()
        )
        for layer in layers
    }
    mapping, diagnostics = choose_matches(metadata, matrices, sae_paths, args)
    (out_dir / "matched_random_features.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    diagnostics.to_csv(out_dir / "matching_diagnostics.csv", index=False)
    if args.match_only:
        print(diagnostics.to_string(index=False))
        return

    run_predictions(dataset, mapping, sae_paths, args, out_dir)
    result = analyze(dataset, args, out_dir)
    config = {
        **vars(args),
        "hostname": socket.gethostname(),
        "matching_scope": "max over each candidate sentence in exact form prompts, averaged over four prompt variants",
        "ablation_scope": f"{args.ablate_side} candidate sentence spans only",
        "random_controls_per_target": args.n_random,
        "bootstrap_unit": "paired semantic group",
        "selected_target_features": base.SELECTED_FEATURES,
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(result.to_string(index=False))
    print(f"Wrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
