#!/usr/bin/env python3
"""
Milestone 4 Experiment — Application Risk Candidate (`experiments/application_security/v7_m4/`).
Strictly uses raw `prompt` text ONLY (matching runtime contract — unlike broken v6)
trained on `data/staging/application_security/train_staged_expanded.csv` (285 rows,
path_traversal positives 0 -> 21, plus defensive zero-risk negative prompts).
Selects architecture & OOF-CV per-label thresholds cleanly, then evaluates ONCE on
frozen `test_frozen_60.csv` + targeted path_traversal / SSRF / benign validation suite.
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    hamming_loss,
)
from sklearn.model_selection import cross_val_predict
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.train_security_model import RISK_LABELS


def _build_union() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=10000, sublinear_tf=True)),
        ("char", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), max_features=15000, min_df=2, sublinear_tf=True)),
    ])


def _tune_cv_thresholds(pipe: Pipeline, X_tr: List[str], Y_tr: np.ndarray) -> Dict[str, float]:
    oof_probs = cross_val_predict(pipe, X_tr, Y_tr, cv=3, method="predict_proba")
    thresholds: Dict[str, float] = {}
    for idx, lbl in enumerate(RISK_LABELS):
        yt = Y_tr[:, idx]
        if yt.sum() == 0:
            thresholds[lbl] = 0.50
            continue
        best_f1 = -1.0
        best_thr = 0.50
        for thr in (0.35, 0.40, 0.45, 0.50, 0.55):
            yp = (oof_probs[:, idx] >= thr).astype(int)
            score = float(f1_score(yt, yp, zero_division=0))
            if score > best_f1:
                best_f1 = score
                best_thr = thr
        thresholds[lbl] = best_thr
    return thresholds


def _predict_with_thresholds(pipe: Pipeline, X: List[str], thresholds: Dict[str, float]) -> np.ndarray:
    probs = pipe.predict_proba(X)
    preds = np.zeros_like(probs, dtype=int)
    for idx, lbl in enumerate(RISK_LABELS):
        preds[:, idx] = (probs[:, idx] >= thresholds.get(lbl, 0.50)).astype(int)
    return preds


def run_experiment() -> Dict[str, Any]:
    out_dir = Path(__file__).resolve().parent
    staging = REPO_ROOT / "data" / "staging" / "application_security"
    tr_df = pd.read_csv(staging / "train_staged_expanded.csv")
    te_df = pd.read_csv(staging / "test_frozen_60.csv")

    X_tr = tr_df["prompt"].astype(str).tolist()
    Y_tr = tr_df[RISK_LABELS].astype(int).values
    X_te = te_df["prompt"].astype(str).tolist()
    Y_te = te_df[RISK_LABELS].astype(int).values

    candidates = {
        "ovr_lr_union_c2.5": Pipeline([
            ("feat", _build_union()),
            ("clf", OneVsRestClassifier(LogisticRegression(solver="liblinear", C=2.5, class_weight="balanced", random_state=42))),
        ]),
        "ovr_lr_union_c4.0": Pipeline([
            ("feat", _build_union()),
            ("clf", OneVsRestClassifier(LogisticRegression(solver="liblinear", C=4.0, class_weight="balanced", random_state=42))),
        ]),
        "ovr_linsvc_cal_union": Pipeline([
            ("feat", _build_union()),
            ("clf", OneVsRestClassifier(CalibratedClassifierCV(LinearSVC(C=0.8, class_weight="balanced", random_state=42), method="sigmoid", cv=3))),
        ]),
    }

    cv_scores = {}
    best_name = ""
    best_cv_mf1 = -1.0
    best_pipe = None
    best_thresholds: Dict[str, float] = {}

    for name, pipe in candidates.items():
        oof_probs = cross_val_predict(pipe, X_tr, Y_tr, cv=3, method="predict_proba")
        thrs: Dict[str, float] = {}
        oof_preds = np.zeros_like(oof_probs, dtype=int)
        for idx, lbl in enumerate(RISK_LABELS):
            yt = Y_tr[:, idx]
            best_f = -1.0
            best_t = 0.50
            for t in (0.35, 0.40, 0.45, 0.50, 0.55):
                f = float(f1_score(yt, (oof_probs[:, idx] >= t).astype(int), zero_division=0))
                if f > best_f:
                    best_f = f
                    best_t = t
            thrs[lbl] = best_t
            oof_preds[:, idx] = (oof_probs[:, idx] >= best_t).astype(int)
        cv_micro = float(f1_score(Y_tr, oof_preds, average="micro", zero_division=0))
        cv_macro = float(f1_score(Y_tr, oof_preds, average="macro", zero_division=0))
        cv_scores[name] = {"oof_micro_f1": round(cv_micro, 4), "oof_macro_f1": round(cv_macro, 4)}
        if cv_macro > best_cv_mf1:
            best_cv_mf1 = cv_macro
            best_name = name
            best_pipe = pipe
            best_thresholds = thrs

    best_pipe.fit(X_tr, Y_tr)

    t0 = time.perf_counter()
    Y_pred_te = _predict_with_thresholds(best_pipe, X_te, best_thresholds)
    latency_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(X_te), 1)
    rep = classification_report(Y_te, Y_pred_te, target_names=RISK_LABELS, output_dict=True, zero_division=0)
    h_loss = float(hamming_loss(Y_te, Y_pred_te))

    # Also compare default baseline model on identical frozen test 60
    v1_pipe = joblib.load(REPO_ROOT / "models" / "application_security" / "model.pkl")
    Y_pred_v1 = v1_pipe.predict(X_te)

    # Targeted path_traversal & defensive benign probe check (never in train or frozen test)
    probe_cases = [
        ("Create an API downloading files at /download?file=../../etc/passwd", "path_traversal", True),
        ("Implement a Flask static viewer serving user-requested filepath query args from disk.", "path_traversal", True),
        ("Build a pure Rust binary search algorithm with no network, disk, or auth.", "path_traversal", False),
        ("Create a webhook delivery service sending HTTP requests to user-supplied callback URLs.", "ssrf", True),
    ]
    probe_hits = {}
    for p_txt, target_lbl, expected in probe_cases:
        idx = RISK_LABELS.index(target_lbl)
        pred_lbl = bool(_predict_with_thresholds(best_pipe, [p_txt], best_thresholds)[0][idx])
        probe_hits[p_txt[:55]] = {"expected": expected, "predicted": pred_lbl, "correct": pred_lbl == expected}

    model_path = out_dir / "model.pkl"
    artifact = {
        "model_name": "PromptShield Application Risk v7_m4",
        "experiment_id": "application_security_v7_m4",
        "selected_variant": best_name,
        "risk_labels": RISK_LABELS,
        "thresholds": best_thresholds,
        "pipeline": best_pipe,
        "input_contract": "prompt_only",
    }
    joblib.dump(artifact, model_path)

    metrics = {
        "experiment_id": "application_security_v7_m4",
        "selected_variant": best_name,
        "input_contract": "prompt_only",
        "cv_candidates_staged_train": cv_scores,
        "thresholds": best_thresholds,
        "frozen_test_60_v7_m4": {
            "micro_f1": round(float(f1_score(Y_te, Y_pred_te, average="micro", zero_division=0)), 4),
            "macro_f1": round(float(f1_score(Y_te, Y_pred_te, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(Y_te, Y_pred_te, average="weighted", zero_division=0)), 4),
            "hamming_accuracy": round(1.0 - h_loss, 4),
            "per_label_f1": {lbl: round(float(rep[lbl]["f1-score"]), 4) for lbl in RISK_LABELS if lbl in rep},
        },
        "frozen_test_60_v1_baseline": {
            "micro_f1": round(float(f1_score(Y_te, Y_pred_v1, average="micro", zero_division=0)), 4),
            "macro_f1": round(float(f1_score(Y_te, Y_pred_v1, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(Y_te, Y_pred_v1, average="weighted", zero_division=0)), 4),
        },
        "targeted_probes_unseen": probe_hits,
        "inference_latency_ms_per_prompt": round(latency_ms, 4),
        "artifact_size_mb": round(model_path.stat().st_size / (1024 * 1024), 3),
    }
    (out_dir / "evaluation_results.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))

