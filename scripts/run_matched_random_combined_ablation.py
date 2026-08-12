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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (PROJECT_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import run_matched_random_meaning_ablation as matched
import run_meaning_feature_ablation as base
from goushi_sae.modeling import load_local_gemma, validate_model_for_sae
from goushi_sae.sae import find_sae_param_files, inspect_sae


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare clean+semantic joint ablation with 10 matched random pairs."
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
        "--mapping",
        default="/home/s202510009/workspace/sihan/goushi/outputs/meaning_prompt_matched_random_ablation_batch16/matched_random_features.json",
    )
    parser.add_argument(
        "--activation-root",
        default="/home/s202510009/workspace/sihan/goushi/outputs/prompt_sentence_sae_activations_batch16",
    )
    parser.add_argument(
        "--existing-ablation-dir",
        default="/home/s202510009/workspace/sihan/goushi/outputs/meaning_feature_ablation",
    )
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
        default="/home/s202510009/workspace/sihan/goushi/outputs/meaning_matched_random_combined_batch16",
    )
    parser.add_argument("--n-random", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--seed", type=int, default=20260812)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--allow-non-compute2", action="store_true")
    return parser.parse_args()


def build_plans(mapping: dict, n_random: int) -> tuple[dict, list[str]]:
    plans = {construction: {} for construction in base.SELECTED_FEATURES}
    names = []
    for replicate in range(1, n_random + 1):
        name = f"matched_random_clean_plus_semantic_r{replicate:02d}"
        names.append(name)
        for construction in plans:
            clean = mapping[construction]["constructional_clean"][replicate - 1]
            semantic = mapping[construction]["semantic_paraphrase"][replicate - 1]
            plans[construction][name] = [clean, semantic]
    return plans, names


def run_predictions(
    dataset: pd.DataFrame,
    mapping: dict,
    sae_paths: dict[int, Path],
    args: argparse.Namespace,
    out_dir: Path,
) -> list[str]:
    plans, names = build_plans(mapping, args.n_random)
    prediction_path = out_dir / "matched_random_pair_predictions.csv"
    score_path = out_dir / "matched_random_pair_prompt_scores.csv"
    prediction_frames = [pd.read_csv(prediction_path)] if prediction_path.exists() else []
    score_frames = [pd.read_csv(score_path)] if score_path.exists() else []
    completed = set()
    for frame in prediction_frames:
        completed.update(frame["ablation"].astype(str).unique())
    pending = [name for name in names if name not in completed]
    if not pending:
        print("All matched-random pair ablations are already complete.")
        return names

    jobs = base.build_prompt_jobs(dataset, base.read_jsonl(args.full_dataset))
    tokenizer, model = load_local_gemma(
        args.model_dir, device=args.device, torch_dtype=args.dtype
    )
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

    prior_lookup = base.build_prior_lookup(pd.read_csv(args.feature_table))
    calibrators = json.loads(Path(args.calibrator_models).read_text(encoding="utf-8"))
    for run_index, name in enumerate(pending, start=1):
        print(f"Matched-random pair {run_index}/{len(pending)}: {name}")
        with base.HookManager(model, layer_ablators) as hooks:
            scores = base.score_jobs(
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
        scores["ablation"] = name
        features = base.raw_to_feature_table(scores, prior_lookup)
        predictions = base.apply_calibrator(features, calibrators)
        predictions["ablation"] = name
        score_frames.append(scores)
        prediction_frames.append(predictions)
        matched.save_checkpoint(score_frames, score_path)
        matched.save_checkpoint(prediction_frames, prediction_path)
    return names


def add_fdr(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for metric in ["accuracy", "logit_gap"]:
        p_col = f"target_minus_random_{metric}_p_two_sided"
        out[f"target_minus_random_{metric}_q_bh"] = matched.benjamini_hochberg(
            out[p_col]
        )
    return out


def contrast_row(
    target: pd.DataFrame,
    random: pd.DataFrame,
    meta: pd.DataFrame,
    names: list[str],
    rng: np.random.Generator,
    args: argparse.Namespace,
    row: dict,
) -> dict:
    out = dict(row)
    for metric in ["accuracy", "logit_gap"]:
        out.update(
            matched.bootstrap_cluster_contrast(
                target,
                random,
                meta,
                names,
                rng,
                args.bootstrap_samples,
                metric,
            )
        )
    return out


def analyze(
    dataset: pd.DataFrame,
    names: list[str],
    args: argparse.Namespace,
    out_dir: Path,
) -> pd.DataFrame:
    existing = pd.read_csv(Path(args.existing_ablation_dir) / "ablation_predictions.csv")
    random = pd.read_csv(out_dir / "matched_random_pair_predictions.csv")
    baseline = existing[existing["ablation"] == "baseline"][
        ["source_id", "accuracy", "logit_gap"]
    ].rename(
        columns={"accuracy": "baseline_accuracy", "logit_gap": "baseline_logit_gap"}
    )
    random = random.merge(baseline, on="source_id", how="left")
    meta = dataset[["source_id", "group_id", "construction", "source_condition"]].copy()
    target_all = existing[existing["ablation"] == "clean_plus_semantic"].copy()
    rng = np.random.default_rng(args.seed + 1000)

    rows = []
    for construction, spec in base.SELECTED_FEATURES.items():
        target = target_all[target_all["construction"] == construction]
        random_sub = random[random["construction"] == construction]
        rows.append(
            contrast_row(
                target,
                random_sub,
                meta,
                names,
                rng,
                args,
                {
                    "construction": construction,
                    "construction_name": spec["construction_name"],
                    "ablation": "clean_plus_semantic",
                    "subset": "all",
                },
            )
        )
    by_construction = add_fdr(pd.DataFrame(rows))
    by_construction.to_csv(out_dir / "combined_contrast_by_construction.csv", index=False)

    pooled = pd.DataFrame(
        [
            contrast_row(
                target_all,
                random,
                meta,
                names,
                rng,
                args,
                {
                    "construction": "pooled_three_constructions",
                    "construction_name": "Pooled three constructions",
                    "ablation": "clean_plus_semantic",
                    "subset": "all",
                },
            )
        ]
    )
    pooled.to_csv(out_dir / "combined_contrast_pooled.csv", index=False)

    activation_matrices = {
        layer: matched.load_eval_layer_matrix(
            Path(args.activation_root), layer, dataset["source_id"].astype(str).tolist()
        )
        for layer in sorted(matched.selected_by_layer())
    }
    active_rows = []
    aligned_rows = []
    for construction, spec in base.SELECTED_FEATURES.items():
        construction_mask = dataset["construction"].astype(str).to_numpy() == construction
        clean = spec["constructional_clean"]
        semantic = spec["semantic_paraphrase"]
        active_mask = construction_mask & (
            (activation_matrices[int(clean["layer"])][:, int(clean["feature"])] > 0)
            | (activation_matrices[int(semantic["layer"])][:, int(semantic["feature"])] > 0)
        )
        active_ids = set(dataset.loc[active_mask, "source_id"].astype(str))
        aligned_mask = active_mask & dataset["source_condition"].isin(
            ["positive", "meaning_control"]
        ).to_numpy()
        aligned_ids = set(dataset.loc[aligned_mask, "source_id"].astype(str))

        for subset_name, ids, collector in [
            ("clean_or_semantic_target_active", active_ids, active_rows),
            (
                "positive_or_meaning_control_and_target_active",
                aligned_ids,
                aligned_rows,
            ),
        ]:
            target = target_all[
                (target_all["construction"] == construction)
                & (target_all["source_id"].astype(str).isin(ids))
            ]
            random_sub = random[
                (random["construction"] == construction)
                & (random["source_id"].astype(str).isin(ids))
            ]
            collector.append(
                contrast_row(
                    target,
                    random_sub,
                    meta,
                    names,
                    rng,
                    args,
                    {
                        "construction": construction,
                        "construction_name": spec["construction_name"],
                        "ablation": "clean_plus_semantic",
                        "subset": subset_name,
                    },
                )
            )
    add_fdr(pd.DataFrame(active_rows)).to_csv(
        out_dir / "combined_contrast_target_active.csv", index=False
    )
    add_fdr(pd.DataFrame(aligned_rows)).to_csv(
        out_dir / "combined_contrast_hypothesis_aligned.csv", index=False
    )

    condition_rows = []
    for construction, spec in base.SELECTED_FEATURES.items():
        for condition in matched.CONDITIONS:
            ids = set(
                meta.loc[
                    (meta["construction"] == construction)
                    & (meta["source_condition"] == condition),
                    "source_id",
                ].astype(str)
            )
            target = target_all[
                (target_all["construction"] == construction)
                & (target_all["source_id"].astype(str).isin(ids))
            ]
            random_sub = random[
                (random["construction"] == construction)
                & (random["source_id"].astype(str).isin(ids))
            ]
            condition_rows.append(
                contrast_row(
                    target,
                    random_sub,
                    meta,
                    names,
                    rng,
                    args,
                    {
                        "construction": construction,
                        "construction_name": spec["construction_name"],
                        "ablation": "clean_plus_semantic",
                        "subset": condition,
                    },
                )
            )
    pd.DataFrame(condition_rows).to_csv(
        out_dir / "combined_contrast_by_condition.csv", index=False
    )
    return by_construction


def main() -> None:
    args = parse_args()
    if not args.allow_non_compute2 and socket.gethostname() != "compute2":
        raise RuntimeError(
            f"This experiment must run on compute2; current host is {socket.gethostname()}"
        )
    if args.batch_size != 16:
        raise ValueError("Batch size must remain 16 to match the original baseline and target runs")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = pd.read_csv(args.dataset)
    dataset["source_id"] = dataset["source_id"].astype(str)
    mapping = json.loads(Path(args.mapping).read_text(encoding="utf-8"))
    layers = sorted(matched.selected_by_layer())
    found = {
        inspect_sae(path).layer: Path(path) for path in find_sae_param_files(args.sae_root)
    }
    sae_paths = {layer: found[layer] for layer in layers}

    names = run_predictions(dataset, mapping, sae_paths, args, out_dir)
    result = analyze(dataset, names, args, out_dir)
    config = {
        **vars(args),
        "hostname": socket.gethostname(),
        "target_ablation": "constructional_clean plus semantic_paraphrase",
        "random_control": "replicate-wise pair of the matched random clean and semantic latents",
        "scope": "final judged sentence tokens only",
        "contrast": "(baseline - target pair ablation) - mean_k(baseline - matched random pair k ablation)",
        "bootstrap": "10,000 hierarchical paired replicates over semantic group_id and random-pair identity",
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Combined target-minus-random results")
    print(result.to_string(index=False))
    print(f"Wrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
