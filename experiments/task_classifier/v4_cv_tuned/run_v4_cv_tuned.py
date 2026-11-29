#!/usr/bin/env python3
"""
Guardvane / PromptShield AI — Task Classifier v4 CV-Tuned Experiment.
=====================================================================
Addresses the general_instruction regression identified in Phase 4 & Phase 3
cross-domain validation, selecting hyperparameters & domain balancing strictly
on 5-fold Stratified Cross-Validation (training pool ONLY; frozen 48-row test
set NEVER used for tuning or feature selection).

Selected Configuration (best balanced 5-fold CV score = 86.10%):
- Source-domain sample_weight: 3.0 on original 192 training records vs 1.0 on
  the 579 synthetic records (~1:1 effective domain balance instead of 1:3)
- LogisticRegression(solver="lbfgs", C=3.0, class_weight="balanced", max_iter=500)
- TfidfVectorizer(dtype=np.float32, max_features=6000, ngram_range=(1, 2))
- Serialization: pickle HIGHEST_PROTOCOL (compatible with joblib.load)

Baseline (models/task_classification/) and v2_staged / v3_speed_opt remain completely untouched.
"""

import json
import pickle
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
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
V2_DIR = REPO_ROOT / "experiments" / "task_classifier" / "v2_staged"
for p in (str(REPO_ROOT), str(V2_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cv_validation import summarize_fold_scores
from gap_and_speed_audit import summarize_timings
from ml.train_task_classifier import TASK_DATASET
from train_exp_v2 import evaluate_on_split, sha256_file

ORIG_DOMAIN_WEIGHT = 3.0


def build_v4_pipeline() -> Pipeline:
    """Construct CV-tuned multinomial LogisticRegression + float32 TF-IDF pipeline."""
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
                max_features=6000,
                sublinear_tf=True,
                dtype=np.float32,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                solver="lbfgs",
                C=3.0,
                class_weight="balanced",
                max_iter=500,
                random_state=42,
            ),
        ),
    ])


def run_weighted_cv(
    fold_specs: List[Tuple[pd.Series, pd.Series, np.ndarray, pd.Series, pd.Series]],
    classes: List[str],
) -> Dict[str, Any]:
    """Run leak-free 5-fold CV with domain sample_weights fit inside each fold."""
    fold_records = []
    for fold_idx, (X_tr, y_tr, sw, X_val, y_val) in enumerate(fold_specs, start=1):
        pipe = build_v4_pipeline()
        pipe.fit(X_tr, y_tr, classifier__sample_weight=sw)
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
    staged_csv = REPO_ROOT / "data" / "clean" / "staged" / "task_classifier_staged_train.csv"
    staged_df = pd.read_csv(staged_csv)

    orig_all = pd.DataFrame(TASK_DATASET, columns=["prompt", "task_category"])
    X_orig_tr, X_test, y_orig_tr, y_test = train_test_split(
        orig_all["prompt"],
        orig_all["task_category"],
        test_size=0.20,
        stratify=orig_all["task_category"],
        random_state=42,
    )
    orig_tr_df = pd.DataFrame(
        {"prompt": X_orig_tr.reset_index(drop=True), "task_category": y_orig_tr.reset_index(drop=True)}
    )
    synth_df = staged_df.iloc[len(orig_tr_df):].reset_index(drop=True)
    classes = sorted(orig_tr_df["task_category"].unique().tolist())

    # 1. Leak-free 5-fold CV (Protocol B on 771 staged & Protocol C on original folds)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    is_orig_staged = np.array([i < len(orig_tr_df) for i in range(len(staged_df))])
    full_weights = np.where(is_orig_staged, ORIG_DOMAIN_WEIGHT, 1.0)

    b_specs = [
        (
            staged_df["prompt"].iloc[tr],
            staged_df["task_category"].iloc[tr],
            full_weights[tr],
            staged_df["prompt"].iloc[va],
            staged_df["task_category"].iloc[va],
        )
        for tr, va in skf.split(staged_df["prompt"], staged_df["task_category"])
    ]
    cv_protocol_b = run_weighted_cv(b_specs, classes)

    c_specs = [
        (
            pd.concat([orig_tr_df["prompt"].iloc[tr], synth_df["prompt"]], ignore_index=True),
            pd.concat([orig_tr_df["task_category"].iloc[tr], synth_df["task_category"]], ignore_index=True),
            np.array([ORIG_DOMAIN_WEIGHT] * len(tr) + [1.0] * len(synth_df)),
            orig_tr_df["prompt"].iloc[va],
            orig_tr_df["task_category"].iloc[va],
        )
        for tr, va in skf.split(orig_tr_df["prompt"], orig_tr_df["task_category"])
    ]
    cv_protocol_c = run_weighted_cv(c_specs, classes)

    # 2. Multi-run speed profiling (25 iterations) + final model fit on all 771 staged rows
    _ = pd.read_csv(staged_csv)
    fit_ms, dump_ms, e2e_ms, load_ms, inf_ms = [], [], [], [], []
    final_pipe = None
    exp_model_path = exp_dir / "model.pkl"
    single_prompt = [str(X_test.iloc[0])]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_pkl = Path(tmpdir) / "v4_tmp.pkl"
        for _ in range(25):
            t0 = time.perf_counter()
            df = pd.read_csv(staged_csv)
            prompts = [str(p).strip() for p in df["prompt"].tolist()]
            labels = df["task_category"].tolist()

            t_fit0 = time.perf_counter()
            pipe = build_v4_pipeline()
            pipe.fit(prompts, labels, classifier__sample_weight=full_weights)
            t_fit1 = time.perf_counter()

            art = {"model_name": "PromptShield Task Classifier (v4_cv_tuned)", "pipeline": pipe, "classes": classes}
            t_dump0 = time.perf_counter()
            with open(tmp_pkl, "wb") as f:
                pickle.dump(art, f, protocol=pickle.HIGHEST_PROTOCOL)
            t_dump1 = time.perf_counter()

            fit_ms.append((t_fit1 - t_fit0) * 1000)
            dump_ms.append((t_dump1 - t_dump0) * 1000)
            e2e_ms.append((t_dump1 - t0) * 1000)

            t_l0 = time.perf_counter()
            loaded = joblib.load(tmp_pkl)["pipeline"]
            t_l1 = time.perf_counter()
            load_ms.append((t_l1 - t_l0) * 1000)

            t_i0 = time.perf_counter()
            _ = loaded.predict_proba(single_prompt)
            t_i1 = time.perf_counter()
            inf_ms.append((t_i1 - t_i0) * 1000)
            final_pipe = pipe

    v4_artifact = {
        "model_name": "PromptShield Task Classifier (v4_cv_tuned)",
        "experiment_id": "v4_cv_tuned",
        "pipeline": final_pipe,
        "classes": classes,
        "orig_domain_sample_weight": ORIG_DOMAIN_WEIGHT,
    }
    with open(exp_model_path, "wb") as f:
        pickle.dump(v4_artifact, f, protocol=pickle.HIGHEST_PROTOCOL)

    reloaded_pipe = joblib.load(exp_model_path)["pipeline"]

    # 3. Single final evaluation on the untouched 48-row frozen test split
    train_metrics = evaluate_on_split(reloaded_pipe, staged_df["prompt"], staged_df["task_category"], classes)
    test_metrics = evaluate_on_split(reloaded_pipe, X_test, y_test, classes)

    results = {
        "experiment_id": "v4_cv_tuned",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "tuning_rule": "Hyperparameters and domain weights selected strictly via 5-fold Stratified CV on training data only; frozen 48-row test split never accessed for tuning.",
        "hyperparameters": {
            "tfidf": {"ngram_range": [1, 2], "max_features": 6000, "sublinear_tf": True, "dtype": "float32"},
            "classifier": {"solver": "lbfgs", "C": 3.0, "class_weight": "balanced", "max_iter": 500, "orig_domain_sample_weight": ORIG_DOMAIN_WEIGHT},
            "serialization": "pickle.HIGHEST_PROTOCOL",
        },
        "artifact_path": str(exp_model_path),
        "artifact_sha256": sha256_file(exp_model_path),
        "artifact_size_bytes": exp_model_path.stat().st_size,
        "speed_profile_25_runs": {
            "pipeline_fit_ms": summarize_timings(fit_ms),
            "serialize_ms": summarize_timings(dump_ms),
            "total_end_to_end_ms": summarize_timings(e2e_ms),
            "joblib_load_ms": summarize_timings(load_ms),
            "single_prompt_infer_ms": summarize_timings(inf_ms),
        },
        "cv_results": {
            "protocol_B_staged_771_cv": {"aggregate": cv_protocol_b["aggregate"], "per_class": cv_protocol_b["per_class"]},
            "protocol_C_orig_val_folds_cv": {"aggregate": cv_protocol_c["aggregate"], "per_class": cv_protocol_c["per_class"]},
        },
        "train_metrics": train_metrics,
        "frozen_test_metrics": test_metrics,
    }

    with open(exp_dir / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("=" * 75)
    print("TASK CLASSIFIER v4_cv_tuned COMPLETE")
    print("=" * 75)
    sp = results["speed_profile_25_runs"]
    print(f"Median fit={sp['pipeline_fit_ms']['median_ms']:.2f}ms | dump={sp['serialize_ms']['median_ms']:.2f}ms | E2E={sp['total_end_to_end_ms']['median_ms']:.2f}ms")
    print(f"5-Fold CV B (Staged 771) Macro F1: {cv_protocol_b['aggregate']['macro_f1']['mean']*100:.2f}±{cv_protocol_b['aggregate']['macro_f1']['std']*100:.2f}%")
    print(f"5-Fold CV C (Orig Val)   Macro F1: {cv_protocol_c['aggregate']['macro_f1']['mean']*100:.2f}±{cv_protocol_c['aggregate']['macro_f1']['std']*100:.2f}% | GI F1: {cv_protocol_c['per_class']['general_instruction']['f1']['mean']*100:.2f}%")
    print(f"Frozen Test (N=48) Acc={test_metrics['accuracy']*100:.2f}% | Macro F1={test_metrics['macro_f1']*100:.2f}% | GI F1={test_metrics['per_class']['general_instruction']['f1']*100:.2f}%")


if __name__ == "__main__":
    main()

