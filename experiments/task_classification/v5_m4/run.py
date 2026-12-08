#!/usr/bin/env python3
"""
Milestone 4 Experiment — Task Classifier Candidate (`experiments/task_classification/v5_m4/`).
Trains on `data/staging/task_classification/task_classifier_staged_train_clean.csv`
(807 clean rows, zero 36-review leakage, zero test/eval overlap),
tunes on `task_classifier_staged_val_clean.csv` (143 rows), and evaluates ONCE
against frozen TASK_DATASET N=48 (raw ML + M1 hybrid) and independent_eval_180.
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyzers.model_comparison.task_classifier import LocalTaskClassifier
from training.train_task_classifier import TASK_DATASET


def _build_union() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=12000, sublinear_tf=True)),
        ("char", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), max_features=18000, min_df=2, sublinear_tf=True)),
    ])


def _metrics_dict(y_true, y_pred, labels) -> Dict[str, Any]:
    return {
        "n": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def run_experiment() -> Dict[str, Any]:
    out_dir = Path(__file__).resolve().parent
    staging = REPO_ROOT / "data" / "staging" / "task_classification"
    tr_df = pd.read_csv(staging / "task_classifier_staged_train_clean.csv")
    va_df = pd.read_csv(staging / "task_classifier_staged_val_clean.csv")

    X_tr = tr_df["prompt"].astype(str).tolist()
    y_tr = tr_df["task_category"].astype(str).tolist()
    X_va = va_df["prompt"].astype(str).tolist()
    y_va = va_df["task_category"].astype(str).tolist()
    labels = sorted(list(set(y_tr)))

    sample_weights_map = {
        "w_uniform": np.ones(len(tr_df)),
        "w_orig_boost": np.where(tr_df["provenance"] == "staged_v2_771", 1.25, 0.85),
    }

    candidates = {
        "lr_union_c3": lambda: Pipeline([
            ("feat", _build_union()),
            ("clf", LogisticRegression(solver="liblinear", C=3.0, class_weight="balanced", random_state=42)),
        ]),
        "linsvc_cal_union": lambda: Pipeline([
            ("feat", _build_union()),
            ("clf", CalibratedClassifierCV(LinearSVC(C=0.8, class_weight="balanced", random_state=42), method="sigmoid", cv=3)),
        ]),
        "soft_vote_union": lambda: Pipeline([
            ("feat", _build_union()),
            ("clf", VotingClassifier(
                estimators=[
                    ("lr", LogisticRegression(solver="liblinear", C=3.0, class_weight="balanced", random_state=42)),
                    ("svc", CalibratedClassifierCV(LinearSVC(C=0.8, class_weight="balanced", random_state=42), method="sigmoid", cv=3)),
                ],
                voting="soft",
            )),
        ]),
    }

    val_results = {}
    best_key = ""
    best_mf1 = -1.0
    best_pipe = None

    for w_name, sw in sample_weights_map.items():
        for c_name, factory in candidates.items():
            pipe = factory()
            pipe.fit(X_tr, y_tr, clf__sample_weight=sw)
            pred_va = pipe.predict(X_va)
            m = _metrics_dict(y_va, pred_va, labels)
            key = f"{c_name}__{w_name}"
            val_results[key] = m
            if (m["macro_f1"], m["accuracy"]) > (best_mf1, -1.0):
                best_mf1 = m["macro_f1"]
                best_key = key
                best_pipe = pipe

    model_path = out_dir / "model.pkl"
    artifact = {
        "model_name": "PromptShield Task Classifier v5_m4",
        "experiment_id": "task_classification_v5_m4",
        "selected_variant": best_key,
        "classes": list(best_pipe.classes_),
        "pipeline": best_pipe,
    }
    joblib.dump(artifact, model_path)

    # Evaluate on frozen TASK_DATASET N=48 + independent_eval_180 using raw ML and M1 hybrid
    df_base = pd.DataFrame(TASK_DATASET, columns=["prompt", "task_category"])
    _, X_48, _, y_48 = train_test_split(
        df_base["prompt"], df_base["task_category"], test_size=0.20, stratify=df_base["task_category"], random_state=42
    )
    X_48_list = list(X_48)
    y_48_list = list(y_48)

    clf_hyb = LocalTaskClassifier(model_path=model_path, version="v4")
    t0 = time.perf_counter()
    hyb_48 = [clf_hyb.classify_task(p) for p in X_48_list]
    latency_ms = ((time.perf_counter() - t0) * 1000.0) / len(X_48_list)
    raw_48_preds = [r.ml_predicted_category or "unknown" for r in hyb_48]
    hyb_48_preds = [r.predicted_category for r in hyb_48]

    eval_180_df = pd.read_csv(REPO_ROOT / "data" / "clean" / "task_classifier_independent_eval_180.csv")
    X_180 = eval_180_df["prompt"].astype(str).tolist()
    y_180 = eval_180_df["task_category"].astype(str).tolist()
    hyb_180 = [clf_hyb.classify_task(p) for p in X_180]
    raw_180_preds = [r.ml_predicted_category or "unknown" for r in hyb_180]
    hyb_180_preds = [r.predicted_category for r in hyb_180]

    metrics = {
        "experiment_id": "task_classification_v5_m4",
        "selected_variant": best_key,
        "validation_143_candidates": val_results,
        "frozen_test_48_raw_ml": _metrics_dict(y_48_list, raw_48_preds, labels),
        "frozen_test_48_runtime_hybrid": _metrics_dict(y_48_list, hyb_48_preds, labels),
        "independent_eval_180_pending_review": {
            "review_status": "ai_authored_pending_independent_human_review",
            "raw_ml": _metrics_dict(y_180, raw_180_preds, labels),
            "runtime_hybrid": _metrics_dict(y_180, hyb_180_preds, labels),
        },
        "inference_latency_ms_per_prompt": round(latency_ms, 4),
        "artifact_size_mb": round(model_path.stat().st_size / (1024 * 1024), 3),
    }
    (out_dir / "evaluation_results.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))

