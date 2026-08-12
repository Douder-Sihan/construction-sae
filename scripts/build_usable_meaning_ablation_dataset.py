#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


CONDITION_ORDER = ["positive", "meaning_control", "form_control", "unrelated"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a balanced, baseline-usable meaning ablation dataset from ensemble CV predictions.")
    parser.add_argument("--method-search-dir", default="/home/s202510009/workspace/sihan/goushi/outputs/meaning_method_search")
    parser.add_argument("--output-dir", default="/home/s202510009/workspace/sihan/goushi/outputs/usable_meaning_ablation_dataset")
    parser.add_argument("--per-cell", type=int, default=48)
    parser.add_argument("--min-margin", type=float, default=0.25)
    return parser.parse_args()


def summarize(df: pd.DataFrame, score_col: str, pred_col: str, prefix: str) -> pd.DataFrame:
    rows = []
    for condition in CONDITION_ORDER:
        sub = df[df["source_condition"] == condition]
        rows.append(summary_row(sub, condition, score_col, pred_col, prefix))
    rows.append(summary_row(df, "overall", score_col, pred_col, prefix))
    return pd.DataFrame(rows)


def summary_row(df: pd.DataFrame, label: str, score_col: str, pred_col: str, prefix: str) -> dict:
    y = df["label"].to_numpy(bool)
    score = df[score_col].to_numpy(float)
    oriented = np.where(y, score, -score)
    return {
        "source_condition": label,
        "n": int(len(df)),
        f"{prefix}_accuracy": float((df[pred_col].to_numpy(bool) == y).mean()) if len(df) else float("nan"),
        f"{prefix}_mean_score": float(score.mean()) if len(df) else float("nan"),
        f"{prefix}_mean_oriented_margin": float(oriented.mean()) if len(df) else float("nan"),
        f"{prefix}_median_oriented_margin": float(np.median(oriented)) if len(df) else float("nan"),
        f"{prefix}_min_oriented_margin": float(oriented.min()) if len(df) else float("nan"),
    }


def train_full_models(feature_table: pd.DataFrame, feature_cols: list[str]) -> tuple[dict, pd.DataFrame]:
    models = {}
    frames = []
    train_table = feature_table[~feature_table["is_demo"]].copy()
    for construction, train_df in train_table.groupby("construction"):
        X = train_df[feature_cols].to_numpy(float)
        y = train_df["label"].to_numpy(bool)
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000))
        model.fit(X, y)
        scaler = model.named_steps["standardscaler"]
        clf = model.named_steps["logisticregression"]
        models[construction] = {
            "feature_cols": feature_cols,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "coef": clf.coef_[0].tolist(),
            "intercept": float(clf.intercept_[0]),
            "classes": [bool(x) for x in clf.classes_.tolist()],
        }
        pred_df = feature_table[feature_table["construction"] == construction].copy()
        pred_df["full_model_prob"] = model.predict_proba(pred_df[feature_cols].to_numpy(float))[:, 1]
        pred_df["full_model_score"] = model.decision_function(pred_df[feature_cols].to_numpy(float))
        pred_df["full_model_pred"] = pred_df["full_model_prob"] > 0.5
        pred_df["full_model_accuracy"] = pred_df["full_model_pred"].to_numpy(bool) == pred_df["label"].to_numpy(bool)
        frames.append(pred_df[["source_id", "full_model_prob", "full_model_score", "full_model_pred", "full_model_accuracy"]])
    return models, pd.concat(frames, ignore_index=True)


def main() -> None:
    args = parse_args()
    search_dir = Path(args.method_search_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    preds = pd.read_csv(search_dir / "ensemble_logreg_cv_predictions.csv")
    feature_table = pd.read_csv(search_dir / "ensemble_feature_table.csv")
    feature_table["is_demo"] = feature_table["is_demo"].fillna(False).astype(bool)
    feature_cols = [c for c in feature_table.columns if c.endswith("_raw") or c.endswith("_cal")]

    y = preds["label"].to_numpy(bool)
    preds["oof_oriented_margin"] = np.where(y, preds["ensemble_score"], -preds["ensemble_score"])
    preds["oof_correct"] = preds["ensemble_accuracy"].astype(bool)
    pool = preds[(~preds["is_demo"].astype(bool)) & preds["oof_correct"] & (preds["oof_oriented_margin"] >= args.min_margin)].copy()

    selected_parts = []
    selection_rows = []
    for construction in sorted(preds["construction"].unique()):
        for condition in CONDITION_ORDER:
            cell = pool[(pool["construction"] == construction) & (pool["source_condition"] == condition)].copy()
            available = len(cell)
            if available < args.per_cell:
                raise RuntimeError(f"Not enough samples for {construction}/{condition}: need {args.per_cell}, available {available}")
            cell = cell.sort_values(["oof_oriented_margin", "source_id"], ascending=[False, True]).head(args.per_cell)
            selected_parts.append(cell)
            selection_rows.append({"construction": construction, "source_condition": condition, "available": available, "selected": len(cell)})
    selected = pd.concat(selected_parts, ignore_index=True)

    models, full_pred = train_full_models(feature_table, feature_cols)
    selected = selected.merge(full_pred, on="source_id", how="left")
    selected["full_model_oriented_margin"] = np.where(selected["label"].to_numpy(bool), selected["full_model_score"], -selected["full_model_score"])

    selected.to_csv(output_dir / "meaning_ablation_eval_dataset.csv", index=False)
    jsonl_cols = [
        "source_id", "construction", "construction_name", "group_id", "source_condition", "source_subtype", "domain",
        "sentence", "target_span", "label", "oof_oriented_margin", "ensemble_prob", "ensemble_score",
        "full_model_prob", "full_model_score", "full_model_oriented_margin",
    ]
    with (output_dir / "meaning_ablation_eval_dataset.jsonl").open("w", encoding="utf-8") as f:
        for record in selected[jsonl_cols].to_dict(orient="records"):
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    pd.DataFrame(selection_rows).to_csv(output_dir / "selection_counts.csv", index=False)
    oof_summary = summarize(selected, "ensemble_score", "ensemble_pred", "oof")
    oof_summary.to_csv(output_dir / "baseline_oof_summary.csv", index=False)
    full_summary = summarize(selected, "full_model_score", "full_model_pred", "full_model")
    full_summary.to_csv(output_dir / "baseline_full_model_summary.csv", index=False)

    by_construction = []
    for (construction, condition), sub in selected.groupby(["construction", "source_condition"]):
        yy = sub["label"].to_numpy(bool)
        by_construction.append({
            "construction": construction,
            "source_condition": condition,
            "n": len(sub),
            "oof_accuracy": float((sub["ensemble_pred"].to_numpy(bool) == yy).mean()),
            "oof_mean_oriented_margin": float(sub["oof_oriented_margin"].mean()),
            "full_model_accuracy": float((sub["full_model_pred"].to_numpy(bool) == yy).mean()),
            "full_model_mean_oriented_margin": float(sub["full_model_oriented_margin"].mean()),
        })
    pd.DataFrame(by_construction).to_csv(output_dir / "baseline_by_construction_condition.csv", index=False)

    config = {
        "method": "per-construction multi-prompt logistic ensemble with OOF baseline screening",
        "method_search_dir": str(search_dir),
        "per_cell": args.per_cell,
        "min_oof_margin": args.min_margin,
        "feature_cols": feature_cols,
        "conditions": CONDITION_ORDER,
    }
    (output_dir / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "full_calibrator_models.json").write_text(json.dumps(models, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Selection counts")
    print(pd.DataFrame(selection_rows).to_string(index=False))
    print("\nOOF baseline")
    print(oof_summary.to_string(index=False))
    print("\nFull-model baseline")
    print(full_summary.to_string(index=False))


if __name__ == "__main__":
    main()
