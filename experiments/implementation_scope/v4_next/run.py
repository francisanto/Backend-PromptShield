#!/usr/bin/env python3
"""
Phase F Model 1 — Implementation Scope Predictor (`experiments/implementation_scope/v4_next/`).
Controlled comparison across:
  A) Baseline v1 & M4 v3_m4
  B) Existing training (train_staged_scope 667) with word+char union
  C) Combined (667 + incoming_scope_train 200 = 867) + downweighted auth_ext_supplement (200)
  D) Same with independent per-head estimator family (LR vs Calibrated LinearSVC) & threshold tuning
     strictly on combined validation (val.csv 129 + incoming_scope_val 50 = 179).

Evaluates locked winner ONCE on frozen test.csv (131) and independent_eval_dataset.csv (36),
plus breakdown on incoming_scope_val (50). Preserves all existing models and v1..v3_m4.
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
from scipy.sparse import vstack
from sklearn.calibration import CalibratedClassifierCV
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
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyzers.implementation_scope_predictor import ImplementationScopePredictor, get_scope_predictor


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _eval_full(pred: ImplementationScopePredictor, df: pd.DataFrame, col: str) -> Dict[str, Any]:
    preds = [pred.predict(str(p)) for p in df[col].tolist()]
    y_scope_t = df["primary_scope"].astype(str).tolist()
    y_scope_p = [r.primary_scope for r in preds]
    scope_labels = sorted(list(set(y_scope_t) | set(y_scope_p)))
    rep = classification_report(y_scope_t, y_scope_p, labels=scope_labels, output_dict=True, zero_division=0)

    req_f1: Dict[str, float] = {}
    req_pr: Dict[str, Dict[str, float]] = {}
    for rk in ImplementationScopePredictor.REQUIREMENT_KEYS:
        if rk in df.columns:
            yt = df[rk].astype(int).tolist()
            yp = [int(r.requirements[rk].is_required) for r in preds]
            req_f1[rk] = round(float(f1_score(yt, yp, zero_division=0)), 4)
            req_pr[rk] = {
                "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
                "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
                "f1": req_f1[rk],
                "support": int(sum(yt)),
            }

    return {
        "n": len(df),
        "primary_scope_accuracy": round(float(accuracy_score(y_scope_t, y_scope_p)), 4),
        "primary_scope_macro_precision": round(float(precision_score(y_scope_t, y_scope_p, average="macro", zero_division=0)), 4),
        "primary_scope_macro_recall": round(float(recall_score(y_scope_t, y_scope_p, average="macro", zero_division=0)), 4),
        "primary_scope_macro_f1": round(float(f1_score(y_scope_t, y_scope_p, average="macro", zero_division=0)), 4),
        "primary_scope_labels": scope_labels,
        "primary_scope_confusion_matrix": confusion_matrix(y_scope_t, y_scope_p, labels=scope_labels).tolist(),
        "primary_scope_per_class": {
            lbl: {k: round(float(v), 4) if isinstance(v, (int, float, np.floating, np.integer)) else v for k, v in rep[lbl].items()}
            for lbl in scope_labels if lbl in rep
        },
        "requirement_f1": req_f1,
        "requirement_details": req_pr,
        "mean_requirement_f1": round(float(np.mean(list(req_f1.values()))), 4),
        "complexity_accuracy": round(float(accuracy_score(df["complexity"].astype(str).tolist(), [r.complexity for r in preds])), 4),
        "complexity_macro_f1": round(float(f1_score(df["complexity"].astype(str).tolist(), [r.complexity for r in preds], average="macro", zero_division=0)), 4),
        "design_emphasis_accuracy": round(float(accuracy_score(df["design_emphasis"].astype(str).tolist(), [r.design_emphasis for r in preds])), 4) if "design_emphasis" in df.columns else None,
        "design_emphasis_macro_f1": round(float(f1_score(df["design_emphasis"].astype(str).tolist(), [r.design_emphasis for r in preds], average="macro", zero_division=0)), 4) if "design_emphasis" in df.columns else None,
        "task_intent_accuracy": round(float(accuracy_score(df["task_intent"].astype(str).tolist(), [r.task_intent for r in preds])), 4) if "task_intent" in df.columns else None,
        "task_intent_macro_f1": round(float(f1_score(df["task_intent"].astype(str).tolist(), [r.task_intent for r in preds], average="macro", zero_division=0)), 4) if "task_intent" in df.columns else None,
    }


def _fit_candidate_bundle(
    tr_df: pd.DataFrame,
    auth_df: pd.DataFrame,
    val_df_orig: pd.DataFrame,
    val_df_inc: pd.DataFrame,
    allow_svc: bool = True,
) -> Dict[str, Any]:
    """Fits feature union + per-head models selecting strictly on combined validation."""
    feat_pipe = FeatureUnion([
        ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_features=10000, sublinear_tf=True)),
        ("char", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=15000, sublinear_tf=True)),
    ])
    X_tr = feat_pipe.fit_transform(tr_df["enhanced_prompt"].astype(str).tolist())
    tr_sw = tr_df["sample_weight"].astype(float).values
    X_va_orig = feat_pipe.transform(val_df_orig["enhanced_prompt"].astype(str).tolist())
    X_va_inc = feat_pipe.transform(val_df_inc["enhanced_prompt"].astype(str).tolist())

    X_va_comb = vstack([X_va_orig, X_va_inc])
    y_va_scope_comb = np.concatenate([val_df_orig["primary_scope"].astype(str), val_df_inc["primary_scope"].astype(str)])

    # 1. Primary scope head selection on combined val (macro_f1 + accuracy balanced)
    scope_candidates = [
        ("lr_c1.5_bal", LogisticRegression(solver="liblinear", C=1.5, class_weight="balanced", random_state=42)),
        ("lr_c3.0_bal", LogisticRegression(solver="liblinear", C=3.0, class_weight="balanced", random_state=42)),
        ("lr_c5.0_bal", LogisticRegression(solver="liblinear", C=5.0, class_weight="balanced", random_state=42)),
    ]
    if allow_svc:
        scope_candidates.extend([
            ("svc_cal_c0.6", CalibratedClassifierCV(LinearSVC(C=0.6, class_weight="balanced", random_state=42), method="sigmoid", cv=3)),
            ("svc_cal_c1.0", CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced", random_state=42), method="sigmoid", cv=3)),
        ])

    best_scope_clf = None
    best_scope_name = ""
    best_scope_score = -1.0
    scope_val_log = {}
    y_tr_scope = tr_df["primary_scope"].astype(str).values

    for name, clf in scope_candidates:
        clf.fit(X_tr, y_tr_scope, sample_weight=tr_sw)
        pv = clf.predict(X_va_comb)
        acc = float(accuracy_score(y_va_scope_comb, pv))
        mf1 = float(f1_score(y_va_scope_comb, pv, average="macro", zero_division=0))
        score = 0.55 * mf1 + 0.45 * acc
        scope_val_log[name] = {"val_comb_acc": round(acc, 4), "val_comb_macro_f1": round(mf1, 4)}
        if score > best_scope_score:
            best_scope_score = score
            best_scope_clf = clf
            best_scope_name = name

    # 2. Requirement heads (independently selected per head on combined validation!)
    req_models: Dict[str, Dict[str, Any]] = {}
    req_val_log: Dict[str, Any] = {}
    auth_X = feat_pipe.transform(auth_df["enhanced_prompt"].astype(str).tolist()) if len(auth_df) else None

    for rk in ImplementationScopePredictor.REQUIREMENT_KEYS:
        y_va_r = np.concatenate([val_df_orig[rk].astype(int).values, val_df_inc[rk].astype(int).values])
        if rk in {"authentication_required", "external_integration_required"} and auth_X is not None:
            weight_grid = (0.0, 0.25, 0.45)
        else:
            weight_grid = (0.0,)

        # For frontend_required check whether excluding design_only (incoming design_only has fe=0) improves validation
        fe_mask_options = (True, False) if rk == "frontend_required" else (False,)

        best_r_f1 = -1.0
        best_entry = None
        best_meta = {}
        for drop_inc_design_fe in fe_mask_options:
            if drop_inc_design_fe:
                mask_tr = ~((tr_df["source"] == "incoming_implementation_scope_expansion_01") & (tr_df["primary_scope"] == "design_only"))
            else:
                mask_tr = np.ones(len(tr_df), dtype=bool)
            X_base_r = X_tr[mask_tr]
            y_base_r = tr_df.loc[mask_tr, rk].astype(int).values
            sw_base_r = tr_sw[mask_tr]

            for w_supp in weight_grid:
                if w_supp > 0:
                    X_fit = vstack([X_base_r, auth_X])
                    y_fit = np.concatenate([y_base_r, auth_df[rk].astype(int).values])
                    sw_fit = np.concatenate([sw_base_r, np.full(len(auth_df), w_supp)])
                else:
                    X_fit = X_base_r
                    y_fit = y_base_r
                    sw_fit = sw_base_r

                est_grid = [
                    ("lr_c1.5_none", LogisticRegression(solver="liblinear", C=1.5, class_weight=None, random_state=42)),
                    ("lr_c3.0_bal", LogisticRegression(solver="liblinear", C=3.0, class_weight="balanced", random_state=42)),
                ]
                if allow_svc:
                    est_grid.append(("svc_c0.6_bal", CalibratedClassifierCV(LinearSVC(C=0.6, class_weight="balanced", random_state=42), method="sigmoid", cv=3)))

                for ename, clf in est_grid:
                    clf.fit(X_fit, y_fit, sample_weight=sw_fit)
                    probs = clf.predict_proba(X_va_comb)[:, 1]
                    for thr in np.arange(0.30, 0.71, 0.05):
                        f = float(f1_score(y_va_r, (probs >= thr).astype(int), zero_division=0))
                        if f > best_r_f1:
                            best_r_f1 = f
                            best_entry = {"model": clf, "threshold": round(float(thr), 2)}
                            best_meta = {"estimator": ename, "supp_weight": w_supp, "drop_inc_design_fe": drop_inc_design_fe, "val_f1": round(f, 4), "thr": round(float(thr), 2)}
        req_models[rk] = best_entry
        req_val_log[rk] = best_meta

    # 3. Secondary heads (complexity, design_emphasis, task_intent), masking rows with empty string!
    sec_models: Dict[str, Dict[str, Any]] = {}
    sec_val_log: Dict[str, Any] = {}
    for sk in ImplementationScopePredictor.SECONDARY_KEYS:
        mask_tr = tr_df[sk].fillna("").astype(str).str.strip() != ""
        X_tr_s = X_tr[mask_tr.values]
        y_tr_s = tr_df.loc[mask_tr, sk].astype(str).values
        sw_tr_s = tr_sw[mask_tr.values]

        has_inc_col = (sk in val_df_inc.columns) and bool((val_df_inc[sk].fillna("").astype(str).str.strip() != "").any())
        if has_inc_col:
            mask_inc_va = val_df_inc[sk].fillna("").astype(str).str.strip() != ""
            X_va_s = vstack([X_va_orig, X_va_inc[mask_inc_va.values]])
            y_va_s = np.concatenate([val_df_orig[sk].astype(str).values, val_df_inc.loc[mask_inc_va, sk].astype(str).values])
        else:
            X_va_s = X_va_orig
            y_va_s = val_df_orig[sk].astype(str).values

        best_s_score = -1.0
        best_s_clf = None
        best_s_meta = {}
        sec_cands = [
            ("lr_c1.5_none", LogisticRegression(solver="liblinear", C=1.5, class_weight=None, random_state=42)),
            ("lr_c2.5_bal", LogisticRegression(solver="liblinear", C=2.5, class_weight="balanced", random_state=42)),
        ]
        if allow_svc:
            sec_cands.append(("svc_c0.6_bal", CalibratedClassifierCV(LinearSVC(C=0.6, class_weight="balanced", random_state=42), method="sigmoid", cv=3)))

        for ename, clf in sec_cands:
            clf.fit(X_tr_s, y_tr_s, sample_weight=sw_tr_s)
            pv = clf.predict(X_va_s)
            acc = float(accuracy_score(y_va_s, pv))
            mf1 = float(f1_score(y_va_s, pv, average="macro", zero_division=0))
            sc = 0.5 * acc + 0.5 * mf1
            if sc > best_s_score:
                best_s_score = sc
                best_s_clf = clf
                best_s_meta = {"estimator": ename, "val_acc": round(acc, 4), "val_macro_f1": round(mf1, 4)}
        sec_models[sk] = {"model": best_s_clf}
        sec_val_log[sk] = best_s_meta

    return {
        "feat_pipe": feat_pipe,
        "scope_clf": best_scope_clf,
        "req_models": req_models,
        "sec_models": sec_models,
        "val_summary": {
            "primary_scope_selected": best_scope_name,
            "primary_scope_candidates": scope_val_log,
            "requirements": req_val_log,
            "secondary": sec_val_log,
        },
    }


def run_experiment() -> Dict[str, Any]:
    out_dir = Path(__file__).resolve().parent
    tr_existing = pd.read_csv(REPO_ROOT / "data" / "staging" / "implementation_scope" / "train_staged_scope.csv")
    auth_df = pd.read_csv(REPO_ROOT / "data" / "staging" / "implementation_scope" / "train_auth_ext_supplement.csv")
    tr_inc = pd.read_csv(REPO_ROOT / "data" / "staging" / "phase_next" / "implementation_scope" / "incoming_scope_train.csv")
    va_inc = pd.read_csv(REPO_ROOT / "data" / "staging" / "phase_next" / "implementation_scope" / "incoming_scope_val.csv")
    va_orig = pd.read_csv(REPO_ROOT / "data" / "splits" / "val.csv")
    te_df = pd.read_csv(REPO_ROOT / "data" / "splits" / "test.csv")
    indep_df = pd.read_csv(REPO_ROOT / "data" / "clean" / "independent_eval_dataset.csv")

    t_start = time.perf_counter()
    # Controlled ablation B: Existing 667 only (improved features) vs C: Existing 667 + Incoming 200
    bundle_existing = _fit_candidate_bundle(tr_existing, auth_df, va_orig, va_inc, allow_svc=True)
    bundle_combined = _fit_candidate_bundle(
        pd.concat([tr_existing, tr_inc], ignore_index=True),
        auth_df,
        va_orig,
        va_inc,
        allow_svc=True,
    )
    train_seconds = time.perf_counter() - t_start

    # Save candidate C (`v4_next`) to out_dir
    joblib.dump(bundle_combined["feat_pipe"], out_dir / "feature_pipeline.joblib")
    joblib.dump(bundle_combined["scope_clf"], out_dir / "primary_scope_model.joblib")
    joblib.dump(bundle_combined["req_models"], out_dir / "requirement_models.joblib")
    joblib.dump(bundle_combined["sec_models"], out_dir / "secondary_models.joblib")

    # Compare ablation existing-only via temp dir inside scratch (not saved over candidate)
    tmp_exist_dir = out_dir / "_tmp_existing_ablation"
    tmp_exist_dir.mkdir(exist_ok=True)
    joblib.dump(bundle_existing["feat_pipe"], tmp_exist_dir / "feature_pipeline.joblib")
    joblib.dump(bundle_existing["scope_clf"], tmp_exist_dir / "primary_scope_model.joblib")
    joblib.dump(bundle_existing["req_models"], tmp_exist_dir / "requirement_models.joblib")
    joblib.dump(bundle_existing["sec_models"], tmp_exist_dir / "secondary_models.joblib")
    pred_existing_only = ImplementationScopePredictor(models_dir=tmp_exist_dir)

    meta = {
        "model_version": "v4.0-next-candidate",
        "random_state": 42,
        "train_existing_rows": len(tr_existing),
        "incoming_train_accepted_rows": len(tr_inc),
        "combined_train_rows": len(tr_existing) + len(tr_inc),
        "auth_ext_supplement_rows": len(auth_df),
        "val_combined_rows": len(va_orig) + len(va_inc),
        "training_time_seconds": round(train_seconds, 2),
        "selection_log": bundle_combined["val_summary"],
    }
    (out_dir / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Evaluate locked candidate ONCE across all benchmarks
    cand_pred = ImplementationScopePredictor(models_dir=out_dir)
    base_v1 = get_scope_predictor("v1")
    cand_v3 = ImplementationScopePredictor(models_dir=REPO_ROOT / "experiments" / "implementation_scope" / "v3_m4")

    t0 = time.perf_counter()
    cand_test131 = _eval_full(cand_pred, te_df, "enhanced_prompt")
    latency_ms = ((time.perf_counter() - t0) * 1000.0) / len(te_df)

    # Train accuracy check for overfitting gap
    cand_tr_acc = float(accuracy_score(tr_existing["primary_scope"].astype(str), [cand_pred.predict(str(p)).primary_scope for p in tr_existing["enhanced_prompt"]]))

    artifact_hashes = {
        fn: _sha256(out_dir / fn)
        for fn in ("feature_pipeline.joblib", "primary_scope_model.joblib", "requirement_models.joblib", "secondary_models.joblib")
    }
    total_mb = sum((out_dir / fn).stat().st_size for fn in artifact_hashes) / (1024 * 1024)

    results = {
        "experiment_id": "implementation_scope_v4_next",
        "training_metadata": meta,
        "train_existing_primary_accuracy": round(cand_tr_acc, 4),
        "ablation_existing_only_validation": bundle_existing["val_summary"],
        "ablation_existing_only_test131": _eval_full(pred_existing_only, te_df, "enhanced_prompt"),
        "ablation_existing_only_indep36": _eval_full(pred_existing_only, indep_df, "prompt"),
        "candidate_v4_next": {
            "splits_test_131": cand_test131,
            "independent_eval_36": _eval_full(cand_pred, indep_df, "prompt"),
            "incoming_val_50": _eval_full(cand_pred, va_inc, "enhanced_prompt"),
        },
        "baselines": {
            "v1_test_131": _eval_full(base_v1, te_df, "enhanced_prompt"),
            "v1_indep_36": _eval_full(base_v1, indep_df, "prompt"),
            "v3_m4_test_131": _eval_full(cand_v3, te_df, "enhanced_prompt"),
            "v3_m4_indep_36": _eval_full(cand_v3, indep_df, "prompt"),
        },
        "inference_latency_ms_per_prompt": round(latency_ms, 4),
        "artifact_bundle_size_mb": round(total_mb, 3),
        "artifact_hashes": artifact_hashes,
    }
    # Clean temporary ablation folder cleanly
    import shutil
    shutil.rmtree(tmp_exist_dir, ignore_errors=True)

    (out_dir / "evaluation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))

