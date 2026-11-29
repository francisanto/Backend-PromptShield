#!/usr/bin/env python3
"""
Guardvane / PromptShield AI — Task Classifier Stratified Cross-Validation.
=========================================================================
Implements leak-free StratifiedKFold validation strictly within training data
(192 original training records and 771 Option A staged training records).
The 48 frozen test records remain strictly excluded from all CV folds.

Outputs:
- experiments/task_classifier/v2_staged/cv_results.json
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.train_task_classifier import TASK_DATASET


def build_baseline_pipeline() -> Pipeline:
    """Construct the exact baseline TF-IDF + LogisticRegression pipeline."""
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
                max_features=6000,
                sublinear_tf=True,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                solver="liblinear",
                C=1.5,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])


def summarize_fold_scores(
    fold_records: List[Dict[str, Any]], classes: List[str]
) -> Dict[str, Any]:
    """Aggregate per-fold overall and per-class scores into mean/std stats."""
    metrics = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
    ]
    summary = {}
    for m in metrics:
        vals = np.array([f[m] for f in fold_records], dtype=float)
        summary[m] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
            "min": round(float(np.min(vals)), 4),
            "max": round(float(np.max(vals)), 4),
        }

    per_class = {}
    for cls in classes:
        cls_vals = {
            sub: np.array([f["per_class"][cls][sub] for f in fold_records], dtype=float)
            for sub in ("precision", "recall", "f1")
        }
        per_class[cls] = {
            sub: {
                "mean": round(float(np.mean(arr)), 4),
                "std": round(float(np.std(arr, ddof=1)), 4),
            }
            for sub, arr in cls_vals.items()
        }

    return {"aggregate": summary, "per_class": per_class, "folds": fold_records}


def run_cv_protocol(
    fold_pairs: List[Tuple[pd.Series, pd.Series, pd.Series, pd.Series]],
    classes: List[str],
    pipeline_factory: Callable[[], Pipeline] = build_baseline_pipeline,
) -> Dict[str, Any]:
    """Fit fresh pipeline per fold and evaluate on fold validation slice."""
    fold_records = []
    for fold_idx, (X_tr, y_tr, X_val, y_val) in enumerate(fold_pairs, start=1):
        pipe = pipeline_factory()
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_val)
        rep = classification_report(
            y_val, y_pred, labels=classes, output_dict=True, zero_division=0
        )
        fold_records.append({
            "fold": fold_idx,
            "train_samples": int(len(X_tr)),
            "val_samples": int(len(X_val)),
            "vocab_size": int(len(pipe.named_steps["tfidf"].vocabulary_)),
            "accuracy": round(float(accuracy_score(y_val, y_pred)), 4),
            "macro_precision": round(float(precision_score(y_val, y_pred, average="macro", zero_division=0)), 4),
            "macro_recall": round(float(recall_score(y_val, y_pred, average="macro", zero_division=0)), 4),
            "macro_f1": round(float(f1_score(y_val, y_pred, average="macro", zero_division=0)), 4),
            "weighted_precision": round(float(precision_score(y_val, y_pred, average="weighted", zero_division=0)), 4),
            "weighted_recall": round(float(recall_score(y_val, y_pred, average="weighted", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(y_val, y_pred, average="weighted", zero_division=0)), 4),
            "per_class": {
                cls: {
                    "precision": round(float(rep[cls]["precision"]), 4),
                    "recall": round(float(rep[cls]["recall"]), 4),
                    "f1": round(float(rep[cls]["f1-score"]), 4),
                    "support": int(rep[cls]["support"]),
                }
                for cls in classes
            },
        })
    return summarize_fold_scores(fold_records, classes)


def main() -> None:
    exp_dir = Path(__file__).resolve().parent
    staged_df = pd.read_csv(
        REPO_ROOT / "data" / "clean" / "staged" / "task_classifier_staged_train.csv"
    )
    orig_all = pd.DataFrame(TASK_DATASET, columns=["prompt", "task_category"])
    X_orig_tr, X_test_frozen, y_orig_tr, _ = train_test_split(
        orig_all["prompt"],
        orig_all["task_category"],
        test_size=0.20,
        stratify=orig_all["task_category"],
        random_state=42,
    )
    orig_train_df = pd.DataFrame(
        {"prompt": X_orig_tr.reset_index(drop=True), "task_category": y_orig_tr.reset_index(drop=True)}
    )
    synth_df = staged_df.iloc[len(orig_train_df):].reset_index(drop=True)
    classes = sorted(orig_train_df["task_category"].unique().tolist())

    # Safety check: frozen test prompts strictly excluded from both corpora
    frozen_set = set(X_test_frozen.astype(str).str.strip().str.lower())
    staged_set = set(staged_df["prompt"].astype(str).str.strip().str.lower())
    assert len(frozen_set.intersection(staged_set)) == 0, "Frozen test leakage detected!"

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 1. Original 192-record training corpus CV
    orig_folds = [
        (
            orig_train_df["prompt"].iloc[tr],
            orig_train_df["task_category"].iloc[tr],
            orig_train_df["prompt"].iloc[va],
            orig_train_df["task_category"].iloc[va],
        )
        for tr, va in skf.split(orig_train_df["prompt"], orig_train_df["task_category"])
    ]
    res_orig_cv = run_cv_protocol(orig_folds, classes)

    # 2. Staged 771-record training corpus CV (combined domain validation)
    staged_folds = [
        (
            staged_df["prompt"].iloc[tr],
            staged_df["task_category"].iloc[tr],
            staged_df["prompt"].iloc[va],
            staged_df["task_category"].iloc[va],
        )
        for tr, va in skf.split(staged_df["prompt"], staged_df["task_category"])
    ]
    res_staged_cv = run_cv_protocol(staged_folds, classes)

    # 3. Cross-domain paired CV: Original validation folds trained WITH 579 synthetic
    orig_plus_synth_folds = [
        (
            pd.concat([orig_train_df["prompt"].iloc[tr], synth_df["prompt"]], ignore_index=True),
            pd.concat([orig_train_df["task_category"].iloc[tr], synth_df["task_category"]], ignore_index=True),
            orig_train_df["prompt"].iloc[va],
            orig_train_df["task_category"].iloc[va],
        )
        for tr, va in skf.split(orig_train_df["prompt"], orig_train_df["task_category"])
    ]
    res_orig_val_with_synth = run_cv_protocol(orig_plus_synth_folds, classes)

    # 4. Synthetic-domain 5-fold CV: Baseline-only vs (192 orig + 4/5 synth) on held-out synth fold
    synth_splits = list(skf.split(synth_df["prompt"], synth_df["task_category"]))
    synth_eval_baseline_folds = [
        (
            orig_train_df["prompt"],
            orig_train_df["task_category"],
            synth_df["prompt"].iloc[va],
            synth_df["task_category"].iloc[va],
        )
        for _, va in synth_splits
    ]
    synth_eval_staged_folds = [
        (
            pd.concat([orig_train_df["prompt"], synth_df["prompt"].iloc[tr]], ignore_index=True),
            pd.concat([orig_train_df["task_category"], synth_df["task_category"].iloc[tr]], ignore_index=True),
            synth_df["prompt"].iloc[va],
            synth_df["task_category"].iloc[va],
        )
        for tr, va in synth_splits
    ]
    res_synth_val_orig_only = run_cv_protocol(synth_eval_baseline_folds, classes)
    res_synth_val_staged = run_cv_protocol(synth_eval_staged_folds, classes)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cv_strategy": {
            "splitter": "StratifiedKFold",
            "n_splits": 5,
            "shuffle": True,
            "random_state": 42,
            "leakage_free_tfidf_per_fold": True,
            "frozen_test_excluded_rows": int(len(X_test_frozen)),
        },
        "protocols": {
            "A_original_train_192_cv": res_orig_cv,
            "B_staged_train_771_cv": res_staged_cv,
            "C_original_val_folds_trained_on_orig_plus_579_synth": res_orig_val_with_synth,
            "D1_synthetic_val_folds_trained_on_orig_192_only": res_synth_val_orig_only,
            "D2_synthetic_val_folds_trained_on_orig_plus_synth": res_synth_val_staged,
        },
    }

    out_path = exp_dir / "cv_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("Saved CV results to:", out_path)
    for k, res in payload["protocols"].items():
        agg = res["aggregate"]
        gi = res["per_class"]["general_instruction"]["f1"]
        print(
            f"{k:<55} | Acc: {agg['accuracy']['mean']*100:.2f}±{agg['accuracy']['std']*100:.2f}% "
            f"| MF1: {agg['macro_f1']['mean']*100:.2f}±{agg['macro_f1']['std']*100:.2f}% "
            f"| GI F1: {gi['mean']*100:.2f}±{gi['std']*100:.2f}%"
        )


if __name__ == "__main__":
    main()

