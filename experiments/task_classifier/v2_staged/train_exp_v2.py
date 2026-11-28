#!/usr/bin/env python3
"""
Guardvane / PromptShield AI — Task Classifier Controlled Experiment (v2_staged).
================================================================================
Trains a separate experimental candidate Task Classifier on the 771-record
Option A staged dataset using the exact baseline architecture, vectorization,
and hyperparameters, then evaluates both baseline and candidate side-by-side on
the identical 48-record frozen test split.

Safety Guarantees:
- Production models in artifacts/ and models/ are NEVER modified or replaced.
- Test data is strictly held out and never used for fitting or tuning.
- All outputs are isolated under experiments/task_classifier/v2_staged/.
"""

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.train_task_classifier import TASK_DATASET


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for file integrity verification."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def evaluate_on_split(
    pipeline: Pipeline,
    X: pd.Series,
    y: pd.Series,
    classes: List[str],
) -> Dict[str, Any]:
    """Compute aggregate, per-class, and confusion matrix metrics on a split."""
    y_pred = pipeline.predict(X)
    report = classification_report(y, y_pred, labels=classes, output_dict=True, zero_division=0)
    cm = confusion_matrix(y, y_pred, labels=classes).tolist()

    return {
        "samples": int(len(y)),
        "accuracy": round(float(accuracy_score(y, y_pred)), 4),
        "macro_precision": round(float(precision_score(y, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y, y_pred, average="macro", zero_division=0)), 4),
        "weighted_precision": round(float(precision_score(y, y_pred, average="weighted", zero_division=0)), 4),
        "weighted_recall": round(float(recall_score(y, y_pred, average="weighted", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y, y_pred, average="weighted", zero_division=0)), 4),
        "per_class": {
            cls: {
                "precision": round(float(report[cls]["precision"]), 4),
                "recall": round(float(report[cls]["recall"]), 4),
                "f1": round(float(report[cls]["f1-score"]), 4),
                "support": int(report[cls]["support"]),
            }
            for cls in classes
        },
        "confusion_matrix": {
            "labels": classes,
            "matrix": cm,
        },
    }


def main() -> None:
    exp_dir = Path(__file__).resolve().parent
    staged_csv_path = REPO_ROOT / "data" / "clean" / "staged" / "task_classifier_staged_train.csv"
    baseline_model_path = REPO_ROOT / "artifacts" / "task_classifier" / "model.pkl"
    baseline_hash_before = sha256_file(baseline_model_path)

    # 1. Reconstruct the exact frozen 48-record test split (never used for fitting/tuning)
    orig_df = pd.DataFrame(TASK_DATASET, columns=["prompt", "task_category"])
    X_tr_orig, X_test, y_tr_orig, y_test = train_test_split(
        orig_df["prompt"],
        orig_df["task_category"],
        test_size=0.20,
        stratify=orig_df["task_category"],
        random_state=42,
    )

    # 2. Load 771 staged training records and verify zero test leakage
    staged_df = pd.read_csv(staged_csv_path)
    assert list(staged_df.columns) == ["prompt", "task_category"], f"Unexpected columns: {staged_df.columns}"
    assert len(staged_df) == 771, f"Expected 771 staged rows, found {len(staged_df)}"

    test_norm = set(X_test.astype(str).str.strip().str.lower())
    staged_norm = set(staged_df["prompt"].astype(str).str.strip().str.lower())
    assert len(test_norm.intersection(staged_norm)) == 0, "Leakage detected between staged train and frozen test!"

    # 3. Load frozen baseline model without retraining
    baseline_artifact = joblib.load(baseline_model_path)
    baseline_pipeline: Pipeline = baseline_artifact["pipeline"]
    classes = sorted(list(baseline_pipeline.named_steps["classifier"].classes_))

    # 4. Build experimental candidate pipeline with IDENTICAL architecture & hyperparameters
    candidate_pipeline = Pipeline([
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

    t0 = time.perf_counter()
    candidate_pipeline.fit(staged_df["prompt"], staged_df["task_category"])
    train_elapsed_sec = time.perf_counter() - t0

    # 5. Evaluate baseline and candidate on the exact same frozen 48-record test set
    baseline_train_metrics = evaluate_on_split(baseline_pipeline, X_tr_orig, y_tr_orig, classes)
    baseline_test_metrics = evaluate_on_split(baseline_pipeline, X_test, y_test, classes)

    candidate_train_metrics = evaluate_on_split(
        candidate_pipeline, staged_df["prompt"], staged_df["task_category"], classes
    )
    candidate_test_metrics = evaluate_on_split(candidate_pipeline, X_test, y_test, classes)

    # 6. Collect per-sample test comparison (flips and errors)
    base_test_preds = baseline_pipeline.predict(X_test)
    cand_test_preds = candidate_pipeline.predict(X_test)
    cand_test_probs = candidate_pipeline.predict_proba(X_test).max(axis=1)

    prediction_diffs = []
    for idx, (prompt, true_lbl, b_pred, c_pred, c_prob) in enumerate(
        zip(X_test, y_test, base_test_preds, cand_test_preds, cand_test_probs)
    ):
        if b_pred != c_pred or c_pred != true_lbl or b_pred != true_lbl:
            prediction_diffs.append({
                "test_pos": idx,
                "prompt": str(prompt),
                "true_label": str(true_lbl),
                "baseline_pred": str(b_pred),
                "candidate_pred": str(c_pred),
                "candidate_conf": round(float(c_prob), 4),
                "status": (
                    "FIXED" if (b_pred != true_lbl and c_pred == true_lbl)
                    else "REGRESSED" if (b_pred == true_lbl and c_pred != true_lbl)
                    else "BOTH_WRONG" if (b_pred != true_lbl and c_pred != true_lbl)
                    else "DIFF_MATCH"
                ),
            })

    # 7. Save experimental model artifact inside experiments/task_classifier/v2_staged/
    candidate_artifact = {
        "model_name": "PromptShield Task Classifier (Experimental v2_staged)",
        "experiment_id": "v2_staged_option_a",
        "pipeline": candidate_pipeline,
        "classes": classes,
        "training_time_seconds": round(train_elapsed_sec, 6),
        "train_samples": int(len(staged_df)),
        "test_samples": int(len(X_test)),
        "metrics": {
            "accuracy": candidate_test_metrics["accuracy"],
            "weighted_f1": candidate_test_metrics["weighted_f1"],
            "macro_f1": candidate_test_metrics["macro_f1"],
        },
    }
    exp_model_path = exp_dir / "model.pkl"
    joblib.dump(candidate_artifact, exp_model_path)

    # 8. Save evaluation results and experiment config JSONs
    eval_results = {
        "experiment_id": "v2_staged_option_a",
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "frozen_test_samples": int(len(X_test)),
        "candidate_training_time_seconds": round(train_elapsed_sec, 6),
        "baseline": {
            "artifact_path": str(baseline_model_path),
            "train_metrics": baseline_train_metrics,
            "test_metrics": baseline_test_metrics,
        },
        "candidate": {
            "artifact_path": str(exp_model_path),
            "train_metrics": candidate_train_metrics,
            "test_metrics": candidate_test_metrics,
        },
        "test_deltas_candidate_minus_baseline": {
            "accuracy": round(candidate_test_metrics["accuracy"] - baseline_test_metrics["accuracy"], 4),
            "macro_precision": round(candidate_test_metrics["macro_precision"] - baseline_test_metrics["macro_precision"], 4),
            "macro_recall": round(candidate_test_metrics["macro_recall"] - baseline_test_metrics["macro_recall"], 4),
            "macro_f1": round(candidate_test_metrics["macro_f1"] - baseline_test_metrics["macro_f1"], 4),
            "weighted_precision": round(candidate_test_metrics["weighted_precision"] - baseline_test_metrics["weighted_precision"], 4),
            "weighted_recall": round(candidate_test_metrics["weighted_recall"] - baseline_test_metrics["weighted_recall"], 4),
            "weighted_f1": round(candidate_test_metrics["weighted_f1"] - baseline_test_metrics["weighted_f1"], 4),
        },
        "test_error_comparison": prediction_diffs,
    }
    with open(exp_dir / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(eval_results, f, indent=2)

    exp_config = {
        "experiment_id": "v2_staged_option_a",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python_version": sys.version.split()[0],
            "scikit_learn_version": sklearn.__version__,
        },
        "datasets": {
            "staged_train_csv": str(staged_csv_path),
            "staged_train_sha256": sha256_file(staged_csv_path),
            "staged_train_rows": int(len(staged_df)),
            "staged_class_counts": staged_df["task_category"].value_counts().to_dict(),
            "frozen_test_rows": int(len(X_test)),
            "frozen_test_split_params": {"test_size": 0.20, "stratify": True, "random_state": 42},
        },
        "baseline_hyperparameters_matched": {
            "tfidf": {
                "lowercase": True,
                "stop_words": "english",
                "ngram_range": [1, 2],
                "max_features": 6000,
                "sublinear_tf": True,
            },
            "classifier": {
                "model": "LogisticRegression",
                "solver": "liblinear",
                "C": 1.5,
                "class_weight": "balanced",
                "random_state": 42,
            },
        },
        "vocab_size_fitted": int(len(candidate_pipeline.named_steps["tfidf"].vocabulary_)),
        "production_artifact_hashes": {
            "artifacts/task_classifier/model.pkl_before": baseline_hash_before,
            "artifacts/task_classifier/model.pkl_after": sha256_file(baseline_model_path),
        },
    }
    with open(exp_dir / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(exp_config, f, indent=2)

    # Assert baseline artifact stayed intact
    assert sha256_file(baseline_model_path) == baseline_hash_before

    print("=" * 75)
    print("TASK CLASSIFIER CONTROLLED EXPERIMENT (v2_staged) COMPLETE")
    print("=" * 75)
    print(f"Candidate training time: {train_elapsed_sec:.4f}s (N={len(staged_df)})")
    print(f"Baseline  Test Acc: {baseline_test_metrics['accuracy']*100:.2f}% | Macro F1: {baseline_test_metrics['macro_f1']*100:.2f}% | Weighted F1: {baseline_test_metrics['weighted_f1']*100:.2f}%")
    print(f"Candidate Test Acc: {candidate_test_metrics['accuracy']*100:.2f}% | Macro F1: {candidate_test_metrics['macro_f1']*100:.2f}% | Weighted F1: {candidate_test_metrics['weighted_f1']*100:.2f}%")
    print(f"Saved model & metrics to: {exp_dir}")


if __name__ == "__main__":
    main()

