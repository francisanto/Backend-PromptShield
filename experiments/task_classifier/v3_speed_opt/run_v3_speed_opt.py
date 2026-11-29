#!/usr/bin/env python3
"""
Guardvane / PromptShield AI — Task Classifier v3 Speed Optimization Experiment.
=============================================================================
Preserves the exact TF-IDF + LogisticRegression architecture, vectorization
parameters, and hyperparameters of v2_staged while optimizing storage/precision
bottlenecks identified during Phase 6 profiling:
- TfidfVectorizer(..., dtype=np.float32) to halve feature matrix footprint
- Direct list passing + pickle HIGHEST_PROTOCOL serialization (~9x faster dump,
  100% compatible with joblib.load())

Baseline (models/task_classification/) and v2_staged remain completely untouched.
"""

import json
import pickle
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
V2_DIR = REPO_ROOT / "experiments" / "task_classifier" / "v2_staged"
for p in (str(REPO_ROOT), str(V2_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cv_validation import run_cv_protocol
from gap_and_speed_audit import summarize_timings
from ml.train_task_classifier import TASK_DATASET
from train_exp_v2 import evaluate_on_split, sha256_file


def build_v3_pipeline() -> Pipeline:
    """Construct identical TF-IDF + LogisticRegression pipeline with float32 dtype."""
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
                solver="liblinear",
                C=1.5,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])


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
    orig_train_df = pd.DataFrame(
        {"prompt": X_orig_tr.reset_index(drop=True), "task_category": y_orig_tr.reset_index(drop=True)}
    )
    classes = sorted(orig_train_df["task_category"].unique().tolist())

    # 1. Warm-profile training & serialization stages (25 iterations)
    _ = pd.read_csv(staged_csv)
    fit_ms, dump_ms, e2e_ms, load_ms, inf_ms = [], [], [], [], []
    final_pipe = None
    exp_model_path = exp_dir / "model.pkl"
    batch_test = X_test.tolist()
    single_prompt = [batch_test[0]]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_pkl = Path(tmpdir) / "v3_tmp.pkl"
        for _ in range(25):
            t0 = time.perf_counter()
            df = pd.read_csv(staged_csv)
            prompts = [str(p).strip() for p in df["prompt"].tolist()]
            labels = df["task_category"].tolist()
            t_fit0 = time.perf_counter()
            pipe = build_v3_pipeline()
            pipe.fit(prompts, labels)
            t_fit1 = time.perf_counter()

            artifact = {"model_name": "PromptShield Task Classifier (v3_speed_opt)", "pipeline": pipe, "classes": classes}
            t_dump0 = time.perf_counter()
            with open(tmp_pkl, "wb") as f:
                pickle.dump(artifact, f, protocol=pickle.HIGHEST_PROTOCOL)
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

    # Save deterministic model artifact to experiments/task_classifier/v3_speed_opt/model.pkl
    v3_artifact = {
        "model_name": "PromptShield Task Classifier (v3_speed_opt)",
        "experiment_id": "v3_speed_opt",
        "pipeline": final_pipe,
        "classes": classes,
    }
    with open(exp_model_path, "wb") as f:
        pickle.dump(v3_artifact, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Confirm joblib.load compatibility
    reloaded_pipe = joblib.load(exp_model_path)["pipeline"]

    # 2. Evaluate on staged train & identical 48-row frozen test split + 5-fold CV
    train_metrics = evaluate_on_split(reloaded_pipe, staged_df["prompt"], staged_df["task_category"], classes)
    test_metrics = evaluate_on_split(reloaded_pipe, X_test, y_test, classes)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    staged_folds = [
        (
            staged_df["prompt"].iloc[tr],
            staged_df["task_category"].iloc[tr],
            staged_df["prompt"].iloc[va],
            staged_df["task_category"].iloc[va],
        )
        for tr, va in skf.split(staged_df["prompt"], staged_df["task_category"])
    ]
    cv_staged = run_cv_protocol(staged_folds, classes, pipeline_factory=build_v3_pipeline)

    results = {
        "experiment_id": "v3_speed_opt",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "optimizations": [
            "TfidfVectorizer dtype=np.float32 (50% sparse feature array memory reduction)",
            "Python list preprocessing + pickle HIGHEST_PROTOCOL serialization (compatible with joblib.load)",
        ],
        "hyperparameters_identical_to_v2": True,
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
        "train_metrics": train_metrics,
        "frozen_test_metrics": test_metrics,
        "staged_5fold_cv": cv_staged["aggregate"],
    }

    with open(exp_dir / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("=" * 75)
    print("TASK CLASSIFIER v3_speed_opt COMPLETE")
    print("=" * 75)
    sp = results["speed_profile_25_runs"]
    print(f"Median fit={sp['pipeline_fit_ms']['median_ms']:.2f}ms | dump={sp['serialize_ms']['median_ms']:.2f}ms | E2E={sp['total_end_to_end_ms']['median_ms']:.2f}ms | size={results['artifact_size_bytes']} bytes")
    print(f"Frozen Test Acc={test_metrics['accuracy']*100:.2f}% | Macro F1={test_metrics['macro_f1']*100:.2f}% | Weighted F1={test_metrics['weighted_f1']*100:.2f}%")


if __name__ == "__main__":
    main()

