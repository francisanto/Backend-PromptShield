#!/usr/bin/env python3
"""
Milestone 4 Experiment — Implementation Scope Candidate (`experiments/implementation_scope/v3_m4/`).
Trains isolated candidate artifacts in standard `ImplementationScopePredictor` layout
using `data/staging/implementation_scope/train_staged_scope.csv` + validation-tuned
downweighted `train_auth_ext_supplement.csv` on `data/splits/val.csv` (129).
Evaluates ONCE on `data/splits/test.csv` (131) and `data/clean/independent_eval_dataset.csv` (36).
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyzers.implementation_scope_predictor import ImplementationScopePredictor


def _eval_predictor(pred: ImplementationScopePredictor, df: pd.DataFrame, col: str) -> Dict[str, Any]:
    preds = [pred.predict(str(p)) for p in df[col].tolist()]
    y_scope_t = df["primary_scope"].astype(str).tolist()
    y_scope_p = [r.primary_scope for r in preds]
    req_f1 = {}
    for rk in ImplementationScopePredictor.REQUIREMENT_KEYS:
        if rk in df.columns:
            req_f1[rk] = round(
                float(f1_score(df[rk].astype(int).tolist(), [int(r.requirements[rk].is_required) for r in preds], zero_division=0)),
                4,
            )
    return {
        "n": len(df),
        "primary_scope_accuracy": round(float(accuracy_score(y_scope_t, y_scope_p)), 4),
        "primary_scope_macro_f1": round(float(f1_score(y_scope_t, y_scope_p, average="macro", zero_division=0)), 4),
        "requirement_f1": req_f1,
        "mean_requirement_f1": round(float(np.mean(list(req_f1.values()))), 4),
        "complexity_accuracy": round(float(accuracy_score(df["complexity"].astype(str).tolist(), [r.complexity for r in preds])), 4),
        "complexity_macro_f1": round(float(f1_score(df["complexity"].astype(str).tolist(), [r.complexity for r in preds], average="macro", zero_division=0)), 4),
        "design_emphasis_accuracy": round(float(accuracy_score(df["design_emphasis"].astype(str).tolist(), [r.design_emphasis for r in preds])), 4),
        "design_emphasis_macro_f1": round(float(f1_score(df["design_emphasis"].astype(str).tolist(), [r.design_emphasis for r in preds], average="macro", zero_division=0)), 4),
        "task_intent_accuracy": round(float(accuracy_score(df["task_intent"].astype(str).tolist(), [r.task_intent for r in preds])), 4),
        "task_intent_macro_f1": round(float(f1_score(df["task_intent"].astype(str).tolist(), [r.task_intent for r in preds], average="macro", zero_division=0)), 4),
    }


def run_experiment() -> Dict[str, Any]:
    out_dir = Path(__file__).resolve().parent
    staging = REPO_ROOT / "data" / "staging" / "implementation_scope"
    tr_df = pd.read_csv(staging / "train_staged_scope.csv")
    auth_df = pd.read_csv(staging / "train_auth_ext_supplement.csv")
    val_df = pd.read_csv(REPO_ROOT / "data" / "splits" / "val.csv")
    test_df = pd.read_csv(REPO_ROOT / "data" / "splits" / "test.csv")
    indep_df = pd.read_csv(REPO_ROOT / "data" / "clean" / "independent_eval_dataset.csv")

    # Feature pipeline matching runtime FeatureUnion expectations (pure scikit-learn)
    feat_pipe = FeatureUnion([
        ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_features=8000, sublinear_tf=True)),
        ("char", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=12000, sublinear_tf=True)),
    ])
    X_tr_text = tr_df["enhanced_prompt"].astype(str).tolist()
    X_va_text = val_df["enhanced_prompt"].astype(str).tolist()
    X_tr = feat_pipe.fit_transform(X_tr_text)
    X_va = feat_pipe.transform(X_va_text)
    tr_sw = tr_df["sample_weight"].astype(float).values

    # 1. Primary Scope selection on val.csv
    best_scope_clf = None
    best_scope_score = -1.0
    for c_val, cw in ((1.5, "balanced"), (3.0, "balanced"), (5.0, "balanced")):
        clf = LogisticRegression(solver="liblinear", C=c_val, class_weight=cw, random_state=42)
        clf.fit(X_tr, tr_df["primary_scope"].astype(str), sample_weight=tr_sw)
        pv = clf.predict(X_va)
        score = 0.5 * f1_score(val_df["primary_scope"].astype(str), pv, average="macro", zero_division=0) + 0.5 * accuracy_score(val_df["primary_scope"].astype(str), pv)
        if score > best_scope_score:
            best_scope_score = score
            best_scope_clf = clf

    # 2. Requirement Heads (selecting supplement weight & C & threshold purely on val.csv)
    req_models: Dict[str, Dict[str, Any]] = {}
    auth_X = feat_pipe.transform(auth_df["enhanced_prompt"].astype(str).tolist())
    for rk in ImplementationScopePredictor.REQUIREMENT_KEYS:
        best_r_f1 = -1.0
        best_entry = None
        y_va_r = val_df[rk].astype(int).values
        if rk in {"authentication_required", "external_integration_required"}:
            # Test with and without downweighted auth_ext supplement cleanly on validation split
            from scipy.sparse import vstack
            weight_grid = (0.0, 0.25, 0.45)
        else:
            weight_grid = (0.0,)

        for w_supp in weight_grid:
            if w_supp > 0:
                from scipy.sparse import vstack
                X_fit = vstack([X_tr, auth_X])
                y_fit = np.concatenate([tr_df[rk].astype(int).values, auth_df[rk].astype(int).values])
                sw_fit = np.concatenate([tr_sw, np.full(len(auth_df), w_supp)])
            else:
                X_fit = X_tr
                y_fit = tr_df[rk].astype(int).values
                sw_fit = tr_sw

            for c_val in (1.0, 2.0, 4.0):
                for cw in (None, "balanced"):
                    clf = LogisticRegression(solver="liblinear", C=c_val, class_weight=cw, random_state=42)
                    clf.fit(X_fit, y_fit, sample_weight=sw_fit)
                    probs = clf.predict_proba(X_va)[:, 1]
                    for thr in np.arange(0.30, 0.71, 0.05):
                        f = float(f1_score(y_va_r, (probs >= thr).astype(int), zero_division=0))
                        if f > best_r_f1:
                            best_r_f1 = f
                            best_entry = {"model": clf, "threshold": round(float(thr), 2)}
        req_models[rk] = best_entry

    # 3. Secondary Heads (complexity, design_emphasis, task_intent) tuned on val.csv
    sec_models: Dict[str, Dict[str, Any]] = {}
    for sk in ImplementationScopePredictor.SECONDARY_KEYS:
        best_s_score = -1.0
        best_s_clf = None
        y_va_s = val_df[sk].astype(str)
        for c_val in (1.0, 2.5, 4.0):
            for cw in (None, "balanced"):
                clf = LogisticRegression(solver="liblinear", C=c_val, class_weight=cw, random_state=42)
                clf.fit(X_tr, tr_df[sk].astype(str), sample_weight=tr_sw)
                pv = clf.predict(X_va)
                score = float(f1_score(y_va_s, pv, average="macro", zero_division=0)) * 0.5 + float(accuracy_score(y_va_s, pv)) * 0.5
                if score > best_s_score:
                    best_s_score = score
                    best_s_clf = clf
        sec_models[sk] = {"model": best_s_clf}

    joblib.dump(feat_pipe, out_dir / "feature_pipeline.joblib")
    joblib.dump(best_scope_clf, out_dir / "primary_scope_model.joblib")
    joblib.dump(req_models, out_dir / "requirement_models.joblib")
    joblib.dump(sec_models, out_dir / "secondary_models.joblib")
    (out_dir / "model_metadata.json").write_text(
        json.dumps({"model_version": "v3.0-m4-candidate", "trained_on": "data/staging/implementation_scope"}, indent=2),
        encoding="utf-8",
    )

    cand_pred = ImplementationScopePredictor(models_dir=out_dir)
    t0 = time.perf_counter()
    test_eval = _eval_predictor(cand_pred, test_df, "enhanced_prompt")
    latency_ms = ((time.perf_counter() - t0) * 1000.0) / len(test_df)
    indep_eval = _eval_predictor(cand_pred, indep_df, "prompt")

    total_mb = sum((out_dir / fn).stat().st_size for fn in ("feature_pipeline.joblib", "primary_scope_model.joblib", "requirement_models.joblib", "secondary_models.joblib")) / (1024 * 1024)
    metrics = {
        "experiment_id": "implementation_scope_v3_m4",
        "splits_test_131": test_eval,
        "independent_eval_36": indep_eval,
        "inference_latency_ms_per_prompt": round(latency_ms, 4),
        "artifact_bundle_size_mb": round(total_mb, 3),
    }
    (out_dir / "evaluation_results.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))

