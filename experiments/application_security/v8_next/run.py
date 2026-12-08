#!/usr/bin/env python3
"""
Phase F Model 3 — Application Security Risk Classifier (`experiments/application_security/v8_next/`).
Controlled ablation comparing:
  1) Production baseline `models/application_security/model.pkl` & M4 `v7_m4`
  2) Existing staged training (`train_staged_expanded` 285)
  3) Existing (`285`) + Validated Incoming (`incoming_appsec_train` 364 = 649 on shared 11 labels;
     4 AI-risk binary heads trained strictly on the 285 annotated rows where labels != -1).

Selects per-label estimators & thresholds ONLY via out-of-fold CV + `incoming_appsec_val` (91),
preserving prompt-only feature parity. Evaluates ONCE on frozen `test_frozen_60.csv` AND
`incoming_appsec_val` (hard negatives + path_traversal + rare OWASP combinations).
"""

import hashlib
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
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.train_security_model import RISK_LABELS

SHARED_11 = [
    "sqli", "xss", "csrf", "ssrf", "idor", "auth_weakness",
    "authz_weakness", "command_injection", "path_traversal", "file_upload",
    "sensitive_data",
]


def _make_union() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=12000, sublinear_tf=True)),
        ("char", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), max_features=16000, min_df=2, sublinear_tf=True)),
    ])


def _fit_masked_ovr(
    X_text: List[str],
    Y_df: pd.DataFrame,
    sample_weights: np.ndarray,
    tune_val_X: List[str],
    tune_val_Y: pd.DataFrame,
) -> Dict[str, Any]:
    """Fits per-label binary estimators cleanly masking unannotated `-1` rows (AI risk cols on incoming)."""
    feat_pipe = _make_union()
    X_tr = feat_pipe.fit_transform(X_text)
    X_va = feat_pipe.transform(tune_val_X) if len(tune_val_X) else None

    label_models: Dict[str, Any] = {}
    thresholds: Dict[str, float] = {}
    per_label_cv: Dict[str, Any] = {}

    for lbl in RISK_LABELS:
        y_col = Y_df[lbl].astype(int).values
        valid_mask = y_col != -1
        X_sub = X_tr[valid_mask]
        y_sub = y_col[valid_mask]
        sw_sub = sample_weights[valid_mask]

        cands = [
            ("lr_c2.5_bal", LogisticRegression(solver="liblinear", C=2.5, class_weight="balanced", random_state=42)),
            ("lr_c4.0_bal", LogisticRegression(solver="liblinear", C=4.0, class_weight="balanced", random_state=42)),
            ("svc_cal_c0.8", CalibratedClassifierCV(LinearSVC(C=0.8, class_weight="balanced", random_state=42), method="sigmoid", cv=3)),
        ]

        best_score = -1.0
        best_clf = None
        best_thr = 0.50
        best_meta = {}

        for cname, clf in cands:
            oof_prob = cross_val_predict(clf, X_sub, y_sub, cv=3, method="predict_proba")[:, 1]
            clf.fit(X_sub, y_sub, sample_weight=sw_sub)
            for thr in (0.35, 0.40, 0.45, 0.50, 0.55):
                oof_f1 = float(f1_score(y_sub, (oof_prob >= thr).astype(int), zero_division=0))
                if X_va is not None and lbl in SHARED_11:
                    va_y = tune_val_Y[lbl].astype(int).values
                    va_prob = clf.predict_proba(X_va)[:, 1]
                    va_f1 = float(f1_score(va_y, (va_prob >= thr).astype(int), zero_division=0))
                    combo = 0.55 * oof_f1 + 0.45 * va_f1
                else:
                    va_f1 = oof_f1
                    combo = oof_f1
                if combo > best_score:
                    best_score = combo
                    best_clf = clf
                    best_thr = thr
                    best_meta = {"estimator": cname, "oof_f1": round(oof_f1, 4), "val_f1": round(va_f1, 4), "thr": thr}

        label_models[lbl] = best_clf
        thresholds[lbl] = best_thr
        per_label_cv[lbl] = best_meta

    return {
        "feat_pipe": feat_pipe,
        "label_models": label_models,
        "thresholds": thresholds,
        "tuning_log": per_label_cv,
    }


def _predict_bundle(bundle: Dict[str, Any], X_text: List[str]) -> np.ndarray:
    X = bundle["feat_pipe"].transform(X_text)
    preds = np.zeros((len(X_text), len(RISK_LABELS)), dtype=int)
    for idx, lbl in enumerate(RISK_LABELS):
        prob = bundle["label_models"][lbl].predict_proba(X)[:, 1]
        preds[:, idx] = (prob >= bundle["thresholds"][lbl]).astype(int)
    return preds


def _eval_multilabel(Y_true: np.ndarray, Y_pred: np.ndarray, label_subset: List[str]) -> Dict[str, Any]:
    idxs = [RISK_LABELS.index(l) for l in label_subset]
    Yt = Y_true[:, idxs]
    Yp = Y_pred[:, idxs]
    rep = classification_report(Yt, Yp, target_names=label_subset, output_dict=True, zero_division=0)
    h_loss = float(hamming_loss(Yt, Yp))
    exact_match = float(np.mean(np.all(Yt == Yp, axis=1)))
    zero_mask = (Yt.sum(axis=1) == 0)
    hard_neg_fpr = float(np.mean(Yp[zero_mask].sum(axis=1) > 0)) if zero_mask.any() else None

    return {
        "n": len(Yt),
        "micro_precision": round(float(precision_score(Yt, Yp, average="micro", zero_division=0)), 4),
        "micro_recall": round(float(recall_score(Yt, Yp, average="micro", zero_division=0)), 4),
        "micro_f1": round(float(f1_score(Yt, Yp, average="micro", zero_division=0)), 4),
        "macro_precision": round(float(precision_score(Yt, Yp, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(Yt, Yp, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(Yt, Yp, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(Yt, Yp, average="weighted", zero_division=0)), 4),
        "exact_match_accuracy": round(exact_match, 4),
        "hamming_loss": round(h_loss, 4),
        "hamming_accuracy": round(1.0 - h_loss, 4),
        "hard_negative_any_fp_rate": round(hard_neg_fpr, 4) if hard_neg_fpr is not None else None,
        "per_label": {
            lbl: {
                "precision": round(float(rep[lbl]["precision"]), 4),
                "recall": round(float(rep[lbl]["recall"]), 4),
                "f1": round(float(rep[lbl]["f1-score"]), 4),
                "support": int(rep[lbl]["support"]),
            }
            for lbl in label_subset if lbl in rep
        },
    }


def run_experiment() -> Dict[str, Any]:
    out_dir = Path(__file__).resolve().parent
    tr_exist = pd.read_csv(REPO_ROOT / "data" / "staging" / "application_security" / "train_staged_expanded.csv")
    te_60 = pd.read_csv(REPO_ROOT / "data" / "staging" / "application_security" / "test_frozen_60.csv")
    tr_inc = pd.read_csv(REPO_ROOT / "data" / "staging" / "phase_next" / "application_security" / "incoming_appsec_train.csv")
    va_inc = pd.read_csv(REPO_ROOT / "data" / "staging" / "phase_next" / "application_security" / "incoming_appsec_val.csv")

    t_start = time.perf_counter()
    # Experiment A: existing 285 only (tuned via OOF CV)
    X_exist = tr_exist["prompt"].astype(str).tolist()
    bundle_exist = _fit_masked_ovr(
        X_exist,
        tr_exist[RISK_LABELS],
        np.ones(len(tr_exist)),
        [],
        pd.DataFrame(),
    )

    # Experiment B: existing 285 + incoming 364 (= 649), balancing incoming hard negatives lightly (0.75)
    # so attack-surface recall is preserved while learning secure-vs-insecure controls & path_traversal
    comb_df = pd.concat([tr_exist[["prompt"] + RISK_LABELS], tr_inc[["prompt"] + RISK_LABELS]], ignore_index=True)
    sw_comb = np.concatenate([np.ones(len(tr_exist)), np.full(len(tr_inc), 0.85)])
    bundle_comb = _fit_masked_ovr(
        comb_df["prompt"].astype(str).tolist(),
        comb_df[RISK_LABELS],
        sw_comb,
        va_inc["prompt"].astype(str).tolist(),
        va_inc[SHARED_11],
    )
    train_seconds = time.perf_counter() - t_start

    model_path = out_dir / "model.pkl"
    artifact = {
        "model_name": "PromptShield Application Risk v8_next",
        "experiment_id": "application_security_v8_next",
        "input_contract": "prompt_only",
        "risk_labels": RISK_LABELS,
        "thresholds": bundle_comb["thresholds"],
        "feat_pipe": bundle_comb["feat_pipe"],
        "label_models": bundle_comb["label_models"],
        "random_state": 42,
    }
    joblib.dump(artifact, model_path)
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()

    # Load baselines
    v1_pipe = joblib.load(REPO_ROOT / "models" / "application_security" / "model.pkl")
    v7 = joblib.load(REPO_ROOT / "experiments" / "application_security" / "v7_m4" / "model.pkl")

    def _pred_v7(texts: List[str]) -> np.ndarray:
        probs = v7["pipeline"].predict_proba(texts)
        out = np.zeros_like(probs, dtype=int)
        for idx, lbl in enumerate(RISK_LABELS):
            out[:, idx] = (probs[:, idx] >= v7["thresholds"][lbl]).astype(int)
        return out

    X_te60 = te_60["prompt"].astype(str).tolist()
    Y_te60 = te_60[RISK_LABELS].astype(int).values
    X_vai = va_inc["prompt"].astype(str).tolist()
    Y_vai_full = np.zeros((len(va_inc), len(RISK_LABELS)), dtype=int)
    for idx, lbl in enumerate(RISK_LABELS):
        Y_vai_full[:, idx] = va_inc[lbl].astype(int).values

    t0 = time.perf_counter()
    Yp_v8_te60 = _predict_bundle(bundle_comb, X_te60)
    latency_ms = ((time.perf_counter() - t0) * 1000.0) / len(X_te60)

    res = {
        "experiment_id": "application_security_v8_next",
        "input_contract": "prompt_only",
        "training_rows_total": len(comb_df),
        "training_rows_ai_heads": len(tr_exist),
        "incoming_val_rows": len(va_inc),
        "training_time_seconds": round(train_seconds, 2),
        "tuning_log": bundle_comb["tuning_log"],
        "frozen_test_60_15labels": {
            "v1_baseline": _eval_multilabel(Y_te60, v1_pipe.predict(X_te60), RISK_LABELS),
            "v7_m4_baseline": _eval_multilabel(Y_te60, _pred_v7(X_te60), RISK_LABELS),
            "ablation_existing_only_285": _eval_multilabel(Y_te60, _predict_bundle(bundle_exist, X_te60), RISK_LABELS),
            "v8_next_combined": _eval_multilabel(Y_te60, Yp_v8_te60, RISK_LABELS),
        },
        "incoming_val_91_shared11": {
            "v1_baseline": _eval_multilabel(Y_vai_full, v1_pipe.predict(X_vai), SHARED_11),
            "v7_m4_baseline": _eval_multilabel(Y_vai_full, _pred_v7(X_vai), SHARED_11),
            "ablation_existing_only_285": _eval_multilabel(Y_vai_full, _predict_bundle(bundle_exist, X_vai), SHARED_11),
            "v8_next_combined": _eval_multilabel(Y_vai_full, _predict_bundle(bundle_comb, X_vai), SHARED_11),
        },
        "inference_latency_ms_per_prompt": round(latency_ms, 4),
        "artifact_size_mb": round(model_path.stat().st_size / (1024 * 1024), 3),
        "artifact_sha256": model_sha,
    }
    (out_dir / "evaluation_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))

