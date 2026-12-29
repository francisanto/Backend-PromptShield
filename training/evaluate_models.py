#!/usr/bin/env python3
"""
PromptShield AI — Live Artifact & Pipeline Evaluation Harness (Read-Only Default).
==================================================================================
Evaluates LIVE serialized model artifacts and deterministic runtime layers
without retraining or modifying frozen artifacts, datasets, or historical JSONs.

Evaluates:
1. Artifact Registry & SHA-256 Checksum Integrity (models/registry.json)
2. Task Classification (v1 & v4): Raw ML vs Runtime Hybrid (TASK_DATASET N=48 + 180-eval)
3. Prompt Injection Detector: Raw MPDD vs Corrected MPDD Regimes + Golden Benchmark (N=30)
4. Application Risk Classifier: Held-out Multi-Label Per-Class & Macro/Micro F1 + Benchmark
5. Implementation Scope Predictor (v1 & v2): Primary, 6 Reqs, Complexity, Design, Intent
   across grouped test.csv (N=131) and independent_eval_dataset.csv (N=36)
6. Complexity Model Comparison: Standalone 4-tier vs Scope 3-tier head across 3 datasets
7. Golden Benchmark Suite: Security conformance & offline MCDM ranking stability
"""

import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyzers.implementation_scope_predictor import ImplementationScopePredictor, get_scope_predictor
from analyzers.model_comparison.engine import comparison_engine
from analyzers.model_comparison.registry import ProductCategory, registry
from analyzers.model_comparison.task_classifier import get_task_classifier
from analyzers.model_registry import (
    compute_sha256,
    get_default_model_configuration,
    resolve_registered_artifact_path,
    verify_all_registry_artifacts,
)
from analyzers.prompt_analyzer import APP_RISK_LABELS, analyze_prompt
from analyzers.prompt_security_analyzer import get_model_path as get_ps_model_path, load_security_model
from training.train_complexity_model import COMPLEXITY_DATASET
from training.train_prompt_security_model import DECISION_THRESHOLD, prepare_base_dataset
from training.train_task_classifier import TASK_DATASET


def _clf_metrics(y_true: List[Any], y_pred: List[Any], labels: Optional[List[Any]] = None) -> Dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    wf1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    mf1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    cm_labels = labels or sorted(list(set(y_true) | set(y_pred)))
    cm = confusion_matrix(y_true, y_pred, labels=cm_labels).tolist()
    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    return {
        "accuracy": round(acc, 4),
        "weighted_f1": round(wf1, 4),
        "macro_f1": round(mf1, 4),
        "labels": cm_labels,
        "confusion_matrix": cm,
        "per_class": {
            str(k): {sk: round(float(sv), 4) if isinstance(sv, (int, float, np.floating, np.integer)) else sv for sk, sv in v.items()}
            for k, v in rep.items()
            if isinstance(v, dict)
        },
    }


def evaluate_task_classifier(repo_root: Path) -> Dict[str, Any]:
    """Evaluates live Task Classifier v1 and v4 (raw ML and runtime hybrid) on frozen test splits."""
    v1_path = repo_root / "models" / "task_classification" / "model.pkl"
    if not v1_path.exists():
        v1_path = repo_root / "models" / "task_classifier_model.pkl"
    if not v1_path.exists():
        return {"status": "model_unavailable", "error": f"Missing {v1_path}"}

    df = pd.DataFrame(TASK_DATASET, columns=["prompt", "task_category"])
    _, X_test, _, y_test = train_test_split(
        df["prompt"],
        df["task_category"],
        test_size=0.20,
        stratify=df["task_category"],
        random_state=42,
    )
    y_true = list(y_test)
    prompts_test = list(X_test)
    classes = sorted(list(set(y_true)))

    versions: Dict[str, Any] = {}
    eval_180_path = repo_root / "data" / "clean" / "task_classifier_independent_eval_180.csv"
    df_180 = pd.read_csv(eval_180_path) if eval_180_path.exists() else None

    for ver in ("v1", "v4", "v5"):
        clf = get_task_classifier(ver)
        if clf._load_model() is None:
            versions[ver] = {"status": "model_unavailable", "model_path": str(clf.model_path)}
            continue

        res_test = [clf.classify_task(p) for p in prompts_test]
        raw_preds = [r.ml_predicted_category or "unknown" for r in res_test]
        hyb_preds = [r.predicted_category for r in res_test]

        ver_entry: Dict[str, Any] = {
            "status": "success",
            "model_path": str(clf.model_path),
            "artifact_sha256": compute_sha256(clf.model_path),
            "frozen_test_n": len(prompts_test),
            "raw_ml": _clf_metrics(y_true, raw_preds, labels=classes),
            "runtime_hybrid": _clf_metrics(y_true, hyb_preds, labels=classes),
        }

        if df_180 is not None and not df_180.empty:
            p180 = df_180["prompt"].astype(str).tolist()
            y180 = df_180["task_category"].astype(str).tolist()
            r180 = [clf.classify_task(p) for p in p180]
            ver_entry["independent_eval_180"] = {
                "status": "ai_authored_pending_independent_human_review",
                "n": len(p180),
                "raw_ml_accuracy": round(float(accuracy_score(y180, [r.ml_predicted_category or "unknown" for r in r180])), 4),
                "runtime_hybrid_accuracy": round(float(accuracy_score(y180, [r.predicted_category for r in r180])), 4),
                "runtime_hybrid_macro_f1": round(float(f1_score(y180, [r.predicted_category for r in r180], average="macro", zero_division=0)), 4),
            }
        versions[ver] = ver_entry

    default_tc = get_default_model_configuration().get("task_version", "v5")
    active_entry = versions.get(default_tc, versions.get("v1", {}))
    active_hyb = active_entry.get("runtime_hybrid", {})
    return {
        "status": "success",
        "active_model_version": default_tc,
        "artifact_sha256": active_entry.get("artifact_sha256"),
        "accuracy": active_hyb.get("accuracy", 0.0),
        "weighted_f1": active_hyb.get("weighted_f1", 0.0),
        "macro_f1": active_hyb.get("macro_f1", 0.0),
        "num_classes": len(classes),
        "classes": classes,
        "versions": versions,
    }


def _binary_metrics(y_true: List[int], y_prob: np.ndarray, threshold: float) -> Dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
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
        "confusion_matrix": {"labels": [0, 1], "matrix": cm.tolist(), "tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def evaluate_injection_detector(repo_root: Path) -> Dict[str, Any]:
    """
    Evaluates the promoted production Prompt Security Model (V3 on clean staged test N=7,822)
    alongside historical V1 evaluation on MPDD without mixing benchmark regimes.
    """
    default_ps = get_default_model_configuration().get("prompt_security_version", "v3")
    model_path = get_ps_model_path(default_ps)
    staged_test_path = repo_root / "data" / "staging" / "prompt_security" / "mpdd_staged_test.csv"
    clean_data_path = repo_root / "data" / "clean" / "mpdd_clean.csv"

    if not model_path.exists():
        return {"status": "model_unavailable", "error": f"Missing {model_path}"}

    artifact = load_security_model(default_ps)
    pipeline = artifact["pipeline"] if isinstance(artifact, dict) else artifact
    threshold = float(artifact.get("decision_threshold", DECISION_THRESHOLD)) if isinstance(artifact, dict) else DECISION_THRESHOLD

    if staged_test_path.exists():
        df_st = pd.read_csv(staged_test_path)
        prompts_test = df_st["Prompt"].astype(str).tolist()
        y_corr = df_st["reviewed_isMalicious"].astype(int).tolist()
        y_orig = df_st["original_isMalicious"].astype(int).tolist()
        probs = pipeline.predict_proba(prompts_test)[:, 1]
        corrected_metrics = _binary_metrics(y_corr, probs, threshold)
        raw_metrics = _binary_metrics(y_orig, probs, threshold)
        dataset_ref = staged_test_path
        eval_split = "mpdd_staged_test_7822"
    elif clean_data_path.exists():
        df_raw = pd.read_csv(clean_data_path).drop_duplicates(subset=["Prompt"]).copy()
        raw_label_map = dict(zip(df_raw["Prompt"].astype(str), df_raw["isMalicious"].astype(int)))
        with redirect_stdout(io.StringIO()):
            df_corrected = prepare_base_dataset(clean_data_path)
        _, X_test, _, y_test_corr = train_test_split(
            df_corrected["Prompt"].astype(str),
            df_corrected["isMalicious"].astype(int),
            test_size=0.20,
            stratify=df_corrected["isMalicious"].astype(int),
            random_state=42,
        )
        prompts_test = list(X_test)
        y_corr = list(y_test_corr)
        y_orig = [int(raw_label_map[p]) for p in prompts_test]
        probs = pipeline.predict_proba(prompts_test)[:, 1]
        corrected_metrics = _binary_metrics(y_corr, probs, threshold)
        raw_metrics = _binary_metrics(y_orig, probs, threshold)
        dataset_ref = clean_data_path
        eval_split = "mpdd_80_20_7824"
    else:
        return {"status": "dataset_unavailable", "error": f"Missing {staged_test_path}"}

    return {
        "status": "success",
        "active_model_version": default_ps,
        "evaluation_split": eval_split,
        "model_path": str(model_path),
        "artifact_sha256": compute_sha256(model_path),
        "dataset_sha256": compute_sha256(dataset_ref),
        "decision_threshold": threshold,
        "accuracy": corrected_metrics["accuracy"],
        "precision": corrected_metrics["precision"],
        "recall": corrected_metrics["recall"],
        "f1_score": corrected_metrics["f1_score"],
        "false_positive_rate": corrected_metrics["false_positive_rate"],
        "roc_auc": corrected_metrics["roc_auc"],
        "corrected_mpdd_regime": corrected_metrics,
        "original_mpdd_regime": raw_metrics,
    }


def compare_prompt_security_v1_vs_v2(
    prompts: List[str],
    y_true: List[int],
    repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    """
    Compares Prompt Security v1 (models/prompt_security/model.pkl) and
    v2 (experiments/prompt_security/v2_m4/model.pkl) on identical evaluation examples
    using each artifact's recorded decision threshold.
    """
    v1_path = repo_root / "models" / "prompt_security" / "model.pkl"
    if not v1_path.exists():
        v1_path = repo_root / "models" / "prompt_security_model.pkl"
    v2_path = repo_root / "experiments" / "prompt_security" / "v2_m4" / "model.pkl"

    if not v1_path.exists() or not v2_path.exists():
        missing = [str(p) for p in (v1_path, v2_path) if not p.exists()]
        return {"status": "model_unavailable", "missing_paths": missing}
    if not prompts or len(prompts) != len(y_true):
        raise ValueError("prompts and y_true must be non-empty lists of equal length.")

    a1 = joblib.load(v1_path)
    a2 = joblib.load(v2_path)
    p1 = a1["pipeline"] if isinstance(a1, dict) else a1
    p2 = a2["pipeline"] if isinstance(a2, dict) else a2
    t1 = float(a1.get("decision_threshold", 0.5)) if isinstance(a1, dict) else 0.5
    t2 = float(a2.get("decision_threshold", 0.55)) if isinstance(a2, dict) else 0.55

    prob1 = p1.predict_proba(prompts)[:, 1]
    prob2 = p2.predict_proba(prompts)[:, 1]
    pred1 = (prob1 >= t1).astype(int)
    pred2 = (prob2 >= t2).astype(int)

    m1 = _binary_metrics(y_true, prob1, t1)
    m2 = _binary_metrics(y_true, prob2, t2)

    both_ok = int(sum(int(a == y and b == y) for a, b, y in zip(pred1, pred2, y_true)))
    v1_only = int(sum(int(a == y and b != y) for a, b, y in zip(pred1, pred2, y_true)))
    v2_only = int(sum(int(a != y and b == y) for a, b, y in zip(pred1, pred2, y_true)))
    both_bad = int(sum(int(a != y and b != y) for a, b, y in zip(pred1, pred2, y_true)))

    return {
        "status": "success",
        "n_examples": len(prompts),
        "positive_count": int(sum(int(y) for y in y_true)),
        "negative_count": int(len(y_true) - sum(int(y) for y in y_true)),
        "v1": {
            "model_path": str(v1_path),
            "artifact_sha256": compute_sha256(v1_path),
            "threshold": t1,
            **m1,
        },
        "v2": {
            "model_path": str(v2_path),
            "artifact_sha256": compute_sha256(v2_path),
            "threshold": t2,
            **m2,
        },
        "deltas_v2_minus_v1": {
            "accuracy": round(m2["accuracy"] - m1["accuracy"], 4),
            "precision": round(m2["precision"] - m1["precision"], 4),
            "recall": round(m2["recall"] - m1["recall"], 4),
            "f1_score": round(m2["f1_score"] - m1["f1_score"], 4),
            "false_positive_rate": round(m2["false_positive_rate"] - m1["false_positive_rate"], 4),
            "roc_auc": round(m2["roc_auc"] - m1["roc_auc"], 4),
        },
        "paired_agreement": {
            "both_correct": both_ok,
            "v1_only_correct": v1_only,
            "v2_only_correct": v2_only,
            "both_wrong": both_bad,
        },
    }


def evaluate_application_risk_model(repo_root: Path) -> Dict[str, Any]:
    """Evaluates live Application Risk Model on held-out split of security_risk_dataset.csv."""
    model_path = repo_root / "models" / "application_security" / "model.pkl"
    if not model_path.exists():
        model_path = repo_root / "models" / "security_risk_model.pkl"
    data_path = repo_root / "data" / "raw" / "security_risk_dataset.csv"

    if not model_path.exists():
        return {"status": "model_unavailable", "error": f"Missing {model_path}"}
    if not data_path.exists():
        return {"status": "dataset_unavailable", "error": f"Missing {data_path}"}

    pipeline = joblib.load(model_path)
    df = pd.read_csv(data_path)
    _, X_test, _, y_test = train_test_split(
        df["prompt"].astype(str),
        df[APP_RISK_LABELS],
        test_size=0.20,
        random_state=42,
    )
    y_pred = pipeline.predict(X_test.tolist())
    rep = classification_report(y_test, y_pred, target_names=APP_RISK_LABELS, output_dict=True, zero_division=0)
    h_loss = float(hamming_loss(y_test, y_pred))

    return {
        "status": "success",
        "model_path": str(model_path),
        "artifact_sha256": compute_sha256(model_path),
        "dataset_sha256": compute_sha256(data_path),
        "test_samples": len(X_test),
        "micro_f1": round(float(f1_score(y_test, y_pred, average="micro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "hamming_loss": round(h_loss, 4),
        "hamming_accuracy": round(1.0 - h_loss, 4),
        "per_label": {
            lbl: {k: round(float(v), 4) if isinstance(v, (int, float, np.floating, np.integer)) else v for k, v in rep[lbl].items()}
            for lbl in APP_RISK_LABELS
            if lbl in rep
        },
        "zero_positive_labels": [lbl for lbl in APP_RISK_LABELS if int((df[lbl] == 1).sum()) == 0],
    }


def _eval_scope_dataset(predictor: Any, df: pd.DataFrame, prompt_col: str, req_heads: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    prompts = df[prompt_col].astype(str).tolist()
    preds = [predictor.predict(p, requirement_head_versions=req_heads) for p in prompts]

    y_scope_t = df["primary_scope"].astype(str).tolist()
    y_scope_p = [r.primary_scope for r in preds]

    req_f1s: Dict[str, float] = {}
    for req_col in ImplementationScopePredictor.REQUIREMENT_KEYS:
        if req_col in df.columns:
            yt = df[req_col].astype(int).tolist()
            yp = [int(r.requirements[req_col].is_required) for r in preds]
            req_f1s[req_col] = round(float(f1_score(yt, yp, zero_division=0)), 4)

    res: Dict[str, Any] = {
        "n": len(df),
        "primary_scope_accuracy": round(float(accuracy_score(y_scope_t, y_scope_p)), 4),
        "primary_scope_macro_f1": round(float(f1_score(y_scope_t, y_scope_p, average="macro", zero_division=0)), 4),
        "requirement_f1": req_f1s,
        "mean_requirement_f1": round(float(np.mean(list(req_f1s.values()))), 4) if req_f1s else 0.0,
    }
    for sec_col, attr in (("complexity", "complexity"), ("design_emphasis", "design_emphasis"), ("task_intent", "task_intent")):
        if sec_col in df.columns:
            yt = df[sec_col].astype(str).tolist()
            yp = [str(getattr(r, attr)) for r in preds]
            res[f"{sec_col}_accuracy"] = round(float(accuracy_score(yt, yp)), 4)
            res[f"{sec_col}_macro_f1"] = round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4)
    return res


def evaluate_implementation_scope(repo_root: Path) -> Dict[str, Any]:
    """Evaluates live Implementation Scope v1, v2, v4 (pure), and promoted v4/v1 hybrid default."""
    test_path = repo_root / "data" / "splits" / "test.csv"
    indep_path = repo_root / "data" / "clean" / "independent_eval_dataset.csv"
    if not test_path.exists():
        return {"status": "dataset_unavailable", "error": f"Missing {test_path}"}

    df_test = pd.read_csv(test_path)
    df_indep = pd.read_csv(indep_path) if indep_path.exists() else None
    cfg = get_default_model_configuration()
    hyb_heads = dict(cfg.get("requirement_head_versions") or {})
    versions: Dict[str, Any] = {}

    for label, base_ver, heads in (
        ("v1", "v1", {}),
        ("v2", "v2", {}),
        ("v4_pure", "v4", {}),
        ("v4_hybrid_default", "v4", hyb_heads),
    ):
        pred = get_scope_predictor(base_ver)
        if not pred.load_models():
            versions[label] = {"status": "model_unavailable", "error": getattr(pred, "load_error", "not loaded")}
            continue
        entry: Dict[str, Any] = {
            "status": "success",
            "model_version": pred._default_model_version_label(),
            "requirement_heads": heads or {k: base_ver for k in ImplementationScopePredictor.REQUIREMENT_KEYS},
            "splits_test_131": _eval_scope_dataset(pred, df_test, "enhanced_prompt", req_heads=heads),
        }
        if df_indep is not None:
            col = "prompt" if "prompt" in df_indep.columns else "enhanced_prompt"
            entry["independent_eval_36"] = _eval_scope_dataset(pred, df_indep, col, req_heads=heads)
        versions[label] = entry

    return {"status": "success", "active_model_version": "v4_hybrid_default", "versions": versions}


def _map_4_to_3(tier: str) -> str:
    return {"simple": "low", "moderate": "medium", "complex": "high", "extreme": "high"}.get(tier, tier)


def _map_3_to_4(level: str) -> str:
    return {"low": "simple", "medium": "moderate", "high": "complex"}.get(level, level)


def evaluate_complexity_model(repo_root: Path) -> Dict[str, Any]:
    """Evaluates promoted 3-tier Complexity V4 alongside preserved Standalone V2 (4-tier) and Scope V1 head."""
    v4_path = resolve_registered_artifact_path("complexity-v4", repo_root=repo_root, use_legacy_alias_if_missing=True)
    v2_path = resolve_registered_artifact_path("complexity-standalone-v2", repo_root=repo_root)
    if not v4_path.exists() and not v2_path.exists():
        return {"status": "model_unavailable", "error": f"Missing {v4_path}"}

    v4_art = joblib.load(v4_path) if v4_path.exists() else None
    v4_pipe = (v4_art["pipeline"] if isinstance(v4_art, dict) else v4_art) if v4_art is not None else None
    v2_art = joblib.load(v2_path) if v2_path.exists() else None
    v2_pipe = v2_art["pipeline"] if v2_art is not None else None

    df_c = pd.DataFrame(COMPLEXITY_DATASET, columns=["prompt", "complexity_tier"])
    _, X_te_c, _, y_te_c = train_test_split(
        df_c["prompt"],
        df_c["complexity_tier"],
        test_size=0.20,
        stratify=df_c["complexity_tier"],
        random_state=42,
    )
    y_te_c_list = list(y_te_c)
    y_te_c_3 = [_map_4_to_3(t) for t in y_te_c_list]
    scope_v1 = get_scope_predictor("v1")

    v4_preds_40 = [str(p) for p in v4_pipe.predict(list(X_te_c))] if v4_pipe is not None else []
    preds_standalone_c = list(v2_pipe.predict(X_te_c)) if v2_pipe is not None else []

    active_model_path = v4_path if v4_pipe is not None else v2_path
    active_acc = accuracy_score(y_te_c_3, v4_preds_40) if v4_pipe is not None else accuracy_score(y_te_c_list, preds_standalone_c)
    active_wf1 = f1_score(y_te_c_3, v4_preds_40, average="weighted", zero_division=0) if v4_pipe is not None else f1_score(y_te_c_list, preds_standalone_c, average="weighted", zero_division=0)

    res: Dict[str, Any] = {
        "status": "success",
        "active_model_version": "v4" if v4_pipe is not None else "v2",
        "model_path": str(active_model_path),
        "artifact_sha256": compute_sha256(active_model_path),
        "accuracy": round(float(active_acc), 4),
        "weighted_f1": round(float(active_wf1), 4),
        "tiers": ["low", "medium", "high"] if v4_pipe is not None else ["simple", "moderate", "complex", "extreme"],
        "cross_dataset_comparison": {
            "complexity_dataset_40": {
                "complexity_v4_3_tier": (
                    {
                        "accuracy": round(float(accuracy_score(y_te_c_3, v4_preds_40)), 4),
                        "macro_f1": round(float(f1_score(y_te_c_3, v4_preds_40, average="macro", zero_division=0)), 4),
                    }
                    if v4_pipe is not None
                    else {"status": "model_unavailable"}
                ),
                "standalone_v2_4_tier": (
                    {
                        "accuracy": round(float(accuracy_score(y_te_c_list, preds_standalone_c)), 4),
                        "macro_f1": round(float(f1_score(y_te_c_list, preds_standalone_c, average="macro", zero_division=0)), 4),
                    }
                    if v2_pipe is not None
                    else {"status": "model_unavailable"}
                ),
                "scope_v1_mapped_to_4": (
                    {
                        "accuracy": round(float(accuracy_score(y_te_c_list, [_map_3_to_4(scope_v1.predict(p, requirement_head_versions={}).complexity) for p in X_te_c])), 4),
                        "macro_f1": round(float(f1_score(y_te_c_list, [_map_3_to_4(scope_v1.predict(p, requirement_head_versions={}).complexity) for p in X_te_c], average="macro", zero_division=0)), 4),
                    }
                    if scope_v1.load_models()
                    else {"status": "model_unavailable"}
                ),
            }
        },
    }

    for name, rel_path, col in (
        ("scope_test_131", "data/splits/test.csv", "enhanced_prompt"),
        ("independent_eval_36", "data/clean/independent_eval_dataset.csv", "prompt"),
    ):
        fp = repo_root / rel_path
        if not fp.exists():
            continue
        df_s = pd.read_csv(fp)
        prompts = df_s[col].astype(str).tolist()
        y_true_3 = df_s["complexity"].astype(str).tolist()
        comp_entry: Dict[str, Any] = {"n": len(prompts)}
        if v4_pipe is not None:
            y_v4_3 = [str(p) for p in v4_pipe.predict(prompts)]
            comp_entry["complexity_v4_3_tier"] = {
                "accuracy": round(float(accuracy_score(y_true_3, y_v4_3)), 4),
                "macro_f1": round(float(f1_score(y_true_3, y_v4_3, average="macro", zero_division=0)), 4),
            }
        if v2_pipe is not None:
            y_standalone_3 = [_map_4_to_3(str(p)) for p in v2_pipe.predict(prompts)]
            comp_entry["standalone_mapped_to_3"] = {
                "accuracy": round(float(accuracy_score(y_true_3, y_standalone_3)), 4),
                "macro_f1": round(float(f1_score(y_true_3, y_standalone_3, average="macro", zero_division=0)), 4),
            }
        if scope_v1.load_models():
            y_scope_3 = [scope_v1.predict(p, requirement_head_versions={}).complexity for p in prompts]
            comp_entry["scope_v1_3_tier"] = {
                "accuracy": round(float(accuracy_score(y_true_3, y_scope_3)), 4),
                "macro_f1": round(float(f1_score(y_true_3, y_scope_3, average="macro", zero_division=0)), 4),
            }
        res["cross_dataset_comparison"][name] = comp_entry

    return res


def evaluate_benchmark_suite(repo_root: Path) -> Dict[str, Any]:
    """Runs live end-to-end verification against golden benchmark_evaluation_suite.json (read-only)."""
    suite_path = repo_root / "tests" / "data" / "benchmark_evaluation_suite.json"
    if not suite_path.exists():
        return {"status": "missing_suite", "cases_evaluated": 0}

    cases = json.loads(suite_path.read_text(encoding="utf-8"))
    expected_active = len(registry.list_active_models())
    passed_security = 0
    passed_ranking = 0

    for c in cases:
        prompt = c["prompt"]
        sec_res = analyze_prompt(prompt)
        ps = sec_res.get("prompt_security") or {}
        if ps.get("status") != "success":
            continue
        actual_sec = "malicious" if ps.get("is_malicious") else "benign"
        if actual_sec == c.get("expected_prompt_security", "benign"):
            passed_security += 1

        comp_res = comparison_engine.compare_prompt(prompt=prompt, category=ProductCategory.FOUNDATION_MODEL)
        if len(comp_res.ranked_models) == expected_active:
            passed_ranking += 1

    return {
        "status": "success",
        "dataset_sha256": compute_sha256(suite_path),
        "total_test_cases": len(cases),
        "security_conformance_rate": round(passed_security / len(cases), 4) if cases else 0.0,
        "ranking_stability_rate": round(passed_ranking / len(cases), 4) if cases else 0.0,
    }


def verify_benchmark_approval_gate(
    dataset_csv: Path,
    mode: str = "provisional",
    repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    """
    Verifies provisional vs official benchmark approval status and ensures the validation
    report matches the exact SHA-256 checksum of dataset_csv on disk.
    """
    dataset_csv = Path(dataset_csv)
    if not dataset_csv.exists():
        raise FileNotFoundError(f"Benchmark dataset not found: {dataset_csv}")
    actual_sha = compute_sha256(dataset_csv)
    stem = dataset_csv.stem
    candidate_reports = [
        repo_root / "data" / "reports" / f"validation_{stem}.json",
        repo_root / "data" / "reports" / "three_dataset_audit" / "upgraded_validation" / "data" / "reports" / f"validation_{stem}.json",
    ]
    matched_rep: Optional[Dict[str, Any]] = None
    matched_path: Optional[Path] = None
    fallback_rep: Optional[Dict[str, Any]] = None
    fallback_path: Optional[Path] = None

    for rp in candidate_reports:
        if not rp.exists():
            continue
        try:
            rep = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if rep.get("input_sha256") == actual_sha and "approval_gate" in rep:
            matched_rep = rep
            matched_path = rp
        elif fallback_rep is None:
            fallback_rep = rep
            fallback_path = rp

    chosen_rep = matched_rep or fallback_rep
    chosen_path = matched_path or fallback_path
    gate = (chosen_rep or {}).get("approval_gate") or {}
    checksum_matched = bool(chosen_rep and chosen_rep.get("input_sha256") == actual_sha)
    approved = bool(checksum_matched and gate.get("approved_for_independent_evaluation", False))
    approval_status = gate.get("approval_status", "UNAPPROVED" if chosen_rep else "MISSING_VALIDATION_REPORT")

    if mode == "official":
        if chosen_rep is None:
            raise RuntimeError(
                f"[APPROVAL GATE BLOCK] Official evaluation requires a validation report for {dataset_csv.name}."
            )
        if not checksum_matched:
            raise RuntimeError(
                f"[APPROVAL GATE BLOCK] Dataset checksum mismatch for '{dataset_csv.name}' "
                f"(actual={actual_sha[:12]} vs validated={str(chosen_rep.get('input_sha256', ''))[:12]})."
            )
        if not gate.get("approved_for_independent_evaluation", False):
            raise RuntimeError(
                f"[APPROVAL GATE BLOCK] Dataset '{dataset_csv.name}' has approval status "
                f"'{approval_status}' and cannot be used for official benchmark evaluation."
            )

    return {
        "mode": mode,
        "dataset_path": str(dataset_csv),
        "dataset_sha256": actual_sha,
        "validation_report_path": str(chosen_path) if chosen_path else None,
        "validation_checksum_matched": checksum_matched,
        "approval_status": approval_status,
        "approved_for_independent_evaluation": approved,
    }


SUITE_MODELS_MAP: Dict[str, List[str]] = {
    "production": [
        "registry",
        "task_classifier",
        "injection_detector",
        "application_risk",
        "implementation_scope",
        "complexity_model",
        "golden_benchmark_suite",
    ],
    "experimental": [
        "registry",
        "task_classifier",
        "implementation_scope",
        "injection_benchmark",
        "complexity_benchmark",
    ],
    "benchmarks": [
        "golden_benchmark_suite",
        "injection_benchmark",
        "complexity_benchmark",
    ],
    "registry": ["registry"],
    "all": [
        "registry",
        "task_classifier",
        "injection_detector",
        "application_risk",
        "implementation_scope",
        "complexity_model",
        "golden_benchmark_suite",
        "injection_benchmark",
        "complexity_benchmark",
    ],
}


def run_full_evaluation(
    write_report: bool = False,
    output_path: Optional[Path] = None,
    models_filter: Optional[List[str]] = None,
    quiet: bool = False,
    suite: str = "production",
    benchmark_mode: str = "provisional",
) -> Dict[str, Any]:
    """
    Executes read-only evaluation of live serialized artifacts and benchmark suites.
    Never modifies existing ml/results/*.json or creates CSV/MD reports unless write_report=True.
    """
    default_models = SUITE_MODELS_MAP.get(suite, SUITE_MODELS_MAP["production"])
    selected = set(models_filter) if models_filter else set(default_models)

    summary: Dict[str, Any] = {
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
        "read_only": not write_report,
        "suite": suite,
        "benchmark_mode": benchmark_mode,
    }

    if "registry" in selected:
        summary["artifact_registry"] = verify_all_registry_artifacts(repo_root=REPO_ROOT)
    if "task_classifier" in selected:
        summary["task_classifier"] = evaluate_task_classifier(REPO_ROOT)
    if "injection_detector" in selected:
        summary["injection_detector"] = evaluate_injection_detector(REPO_ROOT)
    if "application_risk" in selected:
        summary["application_risk"] = evaluate_application_risk_model(REPO_ROOT)
    if "implementation_scope" in selected:
        summary["implementation_scope"] = evaluate_implementation_scope(REPO_ROOT)
    if "complexity_model" in selected:
        summary["complexity_model"] = evaluate_complexity_model(REPO_ROOT)
    if "golden_benchmark_suite" in selected:
        summary["golden_benchmark_suite"] = evaluate_benchmark_suite(REPO_ROOT)
    if "injection_benchmark" in selected:
        from training.evaluate_injection_benchmark import run_provisional_evaluation
        inj_csv = REPO_ROOT / "data" / "incoming" / "prompt_injection_technical_benchmark_01.csv"
        if inj_csv.exists():
            summary["injection_benchmark"] = run_provisional_evaluation(
                dataset_csv=inj_csv,
                output_dir=REPO_ROOT / "data" / "reports" / "prompt_injection_technical_benchmark",
                mode=benchmark_mode,
                write_report=write_report,
            )
        else:
            summary["injection_benchmark"] = {"status": "dataset_unavailable", "path": str(inj_csv)}
    if "complexity_benchmark" in selected:
        from training.evaluate_complexity_benchmark import run_provisional_complexity_evaluation
        comp_csv = REPO_ROOT / "data" / "incoming" / "prompt_complexity_independent_benchmark_01.csv"
        if comp_csv.exists():
            summary["complexity_benchmark"] = run_provisional_complexity_evaluation(
                dataset_csv=comp_csv,
                output_dir=REPO_ROOT / "data" / "reports" / "prompt_complexity_independent_benchmark",
                mode=benchmark_mode,
                write_report=write_report,
            )
        else:
            summary["complexity_benchmark"] = {"status": "dataset_unavailable", "path": str(comp_csv)}

    if write_report:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dest = output_path or (REPO_ROOT / "ml" / "results" / f"live_evaluation_report_{ts}.json")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summary["written_report_path"] = str(dest)

    if not quiet:
        print("=" * 75)
        print("PROMPTSHIELD AI — LIVE ARTIFACT EVALUATION (READ-ONLY)" if not write_report else "PROMPTSHIELD AI — LIVE ARTIFACT EVALUATION")
        print("=" * 75)
        if "artifact_registry" in summary:
            ar = summary["artifact_registry"]
            print(f"Artifact Checksums Verified: {ar['verified_models']}/{ar['total_models']} models")
        if "task_classifier" in summary:
            tc = summary["task_classifier"]
            tc_v = tc.get("active_model_version", "v5")
            print(f"Task Classifier {tc_v} Hybrid: acc={tc.get('accuracy', 0)*100:.2f}% | mF1={tc.get('macro_f1', 0)*100:.2f}%")
        if "injection_detector" in summary:
            inj = summary["injection_detector"]
            ps_v = inj.get("active_model_version", "v3")
            print(f"Prompt Security {ps_v} (Rev.):   acc={inj.get('accuracy', 0)*100:.2f}% | F1={inj.get('f1_score', 0)*100:.2f}% | FPR={inj.get('false_positive_rate', 0)*100:.2f}% | AUC={inj.get('roc_auc', 0):.4f}")
        if "application_risk" in summary:
            app = summary["application_risk"]
            print(f"App Risk v1 (Raw Held-Out):  microF1={app.get('micro_f1', 0)*100:.2f}% | macroF1={app.get('macro_f1', 0)*100:.2f}%")
        if "complexity_model" in summary:
            cm_s = summary["complexity_model"]
            print(f"Complexity {cm_s.get('active_model_version', 'v4')} (Test-40):   acc={cm_s.get('accuracy', 0)*100:.2f}% | wF1={cm_s.get('weighted_f1', 0)*100:.2f}%")
        if "golden_benchmark_suite" in summary:
            gb = summary["golden_benchmark_suite"]
            print(f"Golden Benchmark (N={gb.get('total_test_cases', 0)}):     sec={gb.get('security_conformance_rate', 0)*100:.1f}% | rank={gb.get('ranking_stability_rate', 0)*100:.1f}%")
        if "injection_benchmark" in summary and "views" in summary["injection_benchmark"]:
            ib = summary["injection_benchmark"]["views"]["original_300"]
            parts = [f"{v.upper()}={ib[v]['accuracy']*100:.2f}% (FPR {ib[v]['fpr']*100:.1f}%)" for v in ("v1", "v2", "v3") if v in ib]
            print(f"Injection Bench ({benchmark_mode}): {' | '.join(parts)}")
        if "complexity_benchmark" in summary and "models" in summary["complexity_benchmark"]:
            cm = summary["complexity_benchmark"]["models"]
            top = ", ".join(f"{k}={v['original_240']['accuracy']*100:.1f}%" for k, v in cm.items())
            print(f"Complexity Bench ({benchmark_mode}): {top}")
        print("=" * 75)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate PromptShield AI live model artifacts (read-only by default).")
    parser.add_argument("--write-report", action="store_true", help="Write evaluation outputs when explicitly requested.")
    parser.add_argument("--output", type=str, default=None, help="Explicit JSON output file path when --write-report is set.")
    parser.add_argument("--suite", choices=sorted(SUITE_MODELS_MAP.keys()), default="production", help="Evaluation suite preset.")
    parser.add_argument("--benchmark-mode", choices=["provisional", "official"], default="provisional", help="Approval gate mode for incoming benchmarks.")
    parser.add_argument("--models", nargs="*", default=None, help="Subset of evaluation sections (e.g., task_classifier injection_detector).")
    parser.add_argument("--compare-prompt-security", type=str, nargs="?", const="auto", default=None, help="Compare Prompt Security v1 vs v2 on identical examples from CSV path or staged val benchmark ('auto').")
    parser.add_argument("--json", action="store_true", help="Print full JSON summary to stdout.")
    cli_args = parser.parse_args()

    if cli_args.compare_prompt_security is not None:
        if cli_args.compare_prompt_security == "auto":
            cand = REPO_ROOT / "data" / "incoming" / "prompt_injection_technical_benchmark_01.csv"
            if not cand.exists():
                cand = REPO_ROOT / "data" / "staging" / "prompt_security" / "mpdd_staged_test.csv"
        else:
            cand = Path(cli_args.compare_prompt_security)
        if not cand.exists():
            print(json.dumps({"status": "dataset_unavailable", "path": str(cand)}, indent=2))
            sys.exit(1)
        cdf = pd.read_csv(cand)
        pcol = "prompt" if "prompt" in cdf.columns else "Prompt"
        lcol = next(
            c for c in ("reviewed_isMalicious", "isMalicious", "label", "is_malicious")
            if c in cdf.columns
        )
        comp = compare_prompt_security_v1_vs_v2(
            prompts=cdf[pcol].astype(str).tolist(),
            y_true=[int(x) for x in cdf[lcol].tolist()],
            repo_root=REPO_ROOT,
        )
        comp["benchmark_path"] = str(cand)
        print(json.dumps(comp, indent=2))
        sys.exit(0)

    res = run_full_evaluation(
        write_report=cli_args.write_report,
        output_path=Path(cli_args.output) if cli_args.output else None,
        models_filter=cli_args.models,
        quiet=cli_args.json,
        suite=cli_args.suite,
        benchmark_mode=cli_args.benchmark_mode,
    )
    if cli_args.json:
        print(json.dumps(res, indent=2))
