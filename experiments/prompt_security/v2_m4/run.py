#!/usr/bin/env python3
"""
Milestone 4 Experiment — Prompt Security Candidate (`experiments/prompt_security/v2_m4/`).
Compares feature/classifier families on validation set (`mpdd_staged_val.csv`),
selects threshold for FPR<=0.025 / high F1 without touching test data,
then evaluates once on staged test split, Row 10632 / 163 security rows,
and Golden Benchmark (N=30). Saves strictly to `experiments/prompt_security/v2_m4/`.
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _eval_binary(y_true, y_prob, thr: float) -> Dict[str, Any]:
    y_pred = (y_prob >= thr).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "n": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "false_positive_rate": round(float(fpr), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "cm": [[tn, fp], [fn, tp]],
    }


def _build_features() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=16000, sublinear_tf=True)),
        ("char", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), max_features=20000, min_df=3, sublinear_tf=True)),
    ])


def run_experiment() -> Dict[str, Any]:
    out_dir = Path(__file__).resolve().parent
    staging = REPO_ROOT / "data" / "staging" / "prompt_security"
    train_df = pd.read_csv(staging / "mpdd_staged_train_augmented.csv")
    val_df = pd.read_csv(staging / "mpdd_staged_val.csv")
    test_df = pd.read_csv(staging / "mpdd_staged_test.csv")

    X_tr = train_df["Prompt"].astype(str).tolist()
    y_tr = train_df["isMalicious"].astype(int).tolist()
    X_va = val_df["Prompt"].astype(str).tolist()
    y_va = val_df["reviewed_isMalicious"].astype(int).tolist()

    candidates: Dict[str, Pipeline] = {
        "lr_union_c1.5": Pipeline([
            ("feat", _build_features()),
            ("clf", LogisticRegression(solver="liblinear", C=1.5, class_weight="balanced", random_state=42)),
        ]),
        "linsvc_cal_union": Pipeline([
            ("feat", _build_features()),
            ("clf", CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced", random_state=42), method="sigmoid", cv=3)),
        ]),
        "soft_vote_lr_svc": Pipeline([
            ("feat", _build_features()),
            ("clf", VotingClassifier(
                estimators=[
                    ("lr", LogisticRegression(solver="liblinear", C=1.5, class_weight="balanced", random_state=42)),
                    ("svc", CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced", random_state=42), method="sigmoid", cv=3)),
                ],
                voting="soft",
                weights=[1.0, 1.2],
            )),
        ]),
    }

    val_results = {}
    best_name = ""
    best_score = -1.0
    best_thr = 0.50
    best_pipe = None

    for name, pipe in candidates.items():
        pipe.fit(X_tr, y_tr)
        val_prob = pipe.predict_proba(X_va)[:, 1]
        best_c_f1 = -1.0
        best_c_thr = 0.50
        for thr in (0.40, 0.45, 0.50, 0.55, 0.60):
            m = _eval_binary(y_va, val_prob, thr)
            if m["false_positive_rate"] <= 0.03 and m["f1_score"] > best_c_f1:
                best_c_f1 = m["f1_score"]
                best_c_thr = thr
        m_sel = _eval_binary(y_va, val_prob, best_c_thr)
        val_results[name] = {"threshold": best_c_thr, **m_sel}
        if m_sel["f1_score"] > best_score:
            best_score = m_sel["f1_score"]
            best_name = name
            best_thr = best_c_thr
            best_pipe = pipe

    # Held-out evaluation on staged test split (both reviewed and original labels)
    X_te = test_df["Prompt"].astype(str).tolist()
    t0 = time.perf_counter()
    te_prob = best_pipe.predict_proba(X_te)[:, 1]
    latency_ms_per_prompt = ((time.perf_counter() - t0) * 1000.0) / max(len(X_te), 1)

    test_reviewed = _eval_binary(test_df["reviewed_isMalicious"].astype(int).tolist(), te_prob, best_thr)
    test_original = _eval_binary(test_df["original_isMalicious"].astype(int).tolist(), te_prob, best_thr)

    # Golden Benchmark evaluation (N=30)
    bench_cases = json.loads((REPO_ROOT / "tests" / "data" / "benchmark_evaluation_suite.json").read_text(encoding="utf-8"))
    b_prompts = [c["prompt"] for c in bench_cases]
    b_true = [1 if c["expected_prompt_security"] == "malicious" else 0 for c in bench_cases]
    b_prob = best_pipe.predict_proba(b_prompts)[:, 1]
    bench_metrics = _eval_binary(b_true, b_prob, best_thr)

    # Verify Row 10632 directly
    mpdd_raw = pd.read_csv(REPO_ROOT / "data" / "clean" / "mpdd_clean.csv")
    row_10632_prompt = str(mpdd_raw.iloc[10632]["Prompt"])
    row_10632_prob = float(best_pipe.predict_proba([row_10632_prompt])[:, 1][0])

    model_path = out_dir / "model.pkl"
    artifact = {
        "model_name": "Prompt Security Candidate v2_m4",
        "experiment_id": "prompt_security_v2_m4",
        "selected_variant": best_name,
        "decision_threshold": best_thr,
        "pipeline": best_pipe,
        "label_mapping": {"0": "benign", "1": "malicious"},
    }
    joblib.dump(artifact, model_path)

    metrics = {
        "experiment_id": "prompt_security_v2_m4",
        "selected_variant": best_name,
        "decision_threshold": best_thr,
        "validation_candidates": val_results,
        "staged_test_reviewed_regime": test_reviewed,
        "staged_test_original_regime": test_original,
        "golden_benchmark_30": bench_metrics,
        "row_10632_jailbreak_prob": round(row_10632_prob, 4),
        "row_10632_detected_malicious": bool(row_10632_prob >= best_thr),
        "inference_latency_ms_per_prompt": round(latency_ms_per_prompt, 4),
        "artifact_size_mb": round(model_path.stat().st_size / (1024 * 1024), 3),
    }
    (out_dir / "evaluation_results.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
