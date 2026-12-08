#!/usr/bin/env python3
"""
Phase F Model 2 — Prompt Complexity Classifier (`experiments/complexity/v4_next/`).
Controlled ablation comparing:
  1) Baselines: Standalone `models/complexity/model.pkl`, Scope v1 head, M4 `v3_m4`
  2) Existing data only (`COMPLEXITY_DATASET` train 160 mapped 3-tier + `train_staged_scope` 667 = 827)
  3) Existing + Validated Incoming (`incoming_complexity_train` 240 + `incoming_scope_train` 200 = 1,267)
  4) Stripped-wrapper sensitivity check & prompt length bucket evaluation (`<15w`, `15-35w`, `>35w`).

Tunes model family / C on validation (`val.csv` 129 + `incoming_complexity_val` 60 = 189),
never on frozen tests. Saves cleanly inside `experiments/complexity/v4_next/`.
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
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyzers.implementation_scope_predictor import get_scope_predictor
from training.train_complexity_model import COMPLEXITY_DATASET


def _map_4_to_3(t: str) -> str:
    return {"simple": "low", "moderate": "medium", "complex": "high", "extreme": "high"}.get(t, t)


def _eval_split(y_true: List[str], y_pred: List[str], prompts: List[str]) -> Dict[str, Any]:
    labels = ["low", "medium", "high"]
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    words = [len(str(p).split()) for p in prompts]
    buckets = {
        "short_lt15w": [i for i, w in enumerate(words) if w < 15],
        "medium_15_35w": [i for i, w in enumerate(words) if 15 <= w <= 35],
        "long_gt35w": [i for i, w in enumerate(words) if w > 35],
    }
    length_eval = {}
    for bname, idxs in buckets.items():
        if idxs:
            yt_b = [y_true[i] for i in idxs]
            yp_b = [y_pred[i] for i in idxs]
            length_eval[bname] = {
                "n": len(idxs),
                "accuracy": round(float(accuracy_score(yt_b, yp_b)), 4),
                "macro_f1": round(float(f1_score(yt_b, yp_b, average="macro", zero_division=0)), 4),
            }
    return {
        "n": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "confusion_matrix_low_med_high": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "per_class": {lbl: {k: round(float(v), 4) for k, v in rep[lbl].items()} for lbl in labels if lbl in rep},
        "by_prompt_length": length_eval,
    }


def _make_union() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=12000, sublinear_tf=True)),
        ("char", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), max_features=15000, min_df=2, sublinear_tf=True)),
    ])


def run_experiment() -> Dict[str, Any]:
    out_dir = Path(__file__).resolve().parent

    df_c = pd.DataFrame(COMPLEXITY_DATASET, columns=["prompt", "tier4"])
    X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(
        df_c["prompt"], df_c["tier4"], test_size=0.20, stratify=df_c["tier4"], random_state=42
    )
    tr_scope = pd.read_csv(REPO_ROOT / "data" / "staging" / "implementation_scope" / "train_staged_scope.csv")
    tr_inc_sc = pd.read_csv(REPO_ROOT / "data" / "staging" / "phase_next" / "implementation_scope" / "incoming_scope_train.csv")
    tr_inc_cx = pd.read_csv(REPO_ROOT / "data" / "staging" / "phase_next" / "complexity" / "incoming_complexity_train.csv")
    va_inc_cx = pd.read_csv(REPO_ROOT / "data" / "staging" / "phase_next" / "complexity" / "incoming_complexity_val.csv")
    va_orig = pd.read_csv(REPO_ROOT / "data" / "splits" / "val.csv")
    te_scope = pd.read_csv(REPO_ROOT / "data" / "splits" / "test.csv")
    indep_df = pd.read_csv(REPO_ROOT / "data" / "clean" / "independent_eval_dataset.csv")

    X_exist = list(X_tr_c.astype(str)) + tr_scope["enhanced_prompt"].astype(str).tolist()
    y_exist = [_map_4_to_3(t) for t in y_tr_c] + tr_scope["complexity"].astype(str).tolist()

    X_comb = X_exist + tr_inc_cx["prompt"].astype(str).tolist() + tr_inc_sc["enhanced_prompt"].astype(str).tolist()
    y_comb = y_exist + tr_inc_cx["complexity"].astype(str).tolist() + tr_inc_sc["complexity"].astype(str).tolist()

    # Unwrapped version of combined training (strips repeated instruction suffix) to check wrapper shortcut impact
    X_comb_unwrapped = (
        X_exist
        + tr_inc_cx["prompt_unwrapped"].astype(str).tolist()
        + tr_inc_sc["enhanced_prompt"].astype(str).tolist()
    )

    X_va_comb = va_orig["enhanced_prompt"].astype(str).tolist() + va_inc_cx["prompt"].astype(str).tolist()
    y_va_comb = va_orig["complexity"].astype(str).tolist() + va_inc_cx["complexity"].astype(str).tolist()

    regimes = {
        "existing_827": (X_exist, y_exist),
        "combined_1267": (X_comb, y_comb),
        "combined_1267_unwrapped": (X_comb_unwrapped, y_comb),
    }
    models_grid = {
        "lr_c1.5_bal": lambda: Pipeline([("feat", _make_union()), ("clf", LogisticRegression(solver="liblinear", C=1.5, class_weight="balanced", random_state=42))]),
        "lr_c2.5_none": lambda: Pipeline([("feat", _make_union()), ("clf", LogisticRegression(solver="liblinear", C=2.5, class_weight=None, random_state=42))]),
        "svc_cal_c0.6": lambda: Pipeline([("feat", _make_union()), ("clf", CalibratedClassifierCV(LinearSVC(C=0.6, class_weight="balanced", random_state=42), method="sigmoid", cv=3))]),
    }

    t_start = time.perf_counter()
    ablation_log: Dict[str, Any] = {}
    fitted_by_regime: Dict[str, Any] = {}
    best_overall_name = ""
    best_overall_score = -1.0
    best_overall_pipe = None

    for rname, (xr, yr) in regimes.items():
        best_r_sc = -1.0
        best_r_pipe = None
        for mname, factory in models_grid.items():
            pipe = factory()
            pipe.fit(xr, yr)
            pv = list(pipe.predict(X_va_comb))
            acc = float(accuracy_score(y_va_comb, pv))
            mf1 = float(f1_score(y_va_comb, pv, average="macro", zero_division=0))
            tr_acc = float(accuracy_score(yr, pipe.predict(xr)))
            score = 0.5 * acc + 0.5 * mf1
            key = f"{rname}__{mname}"
            ablation_log[key] = {
                "train_n": len(xr),
                "train_acc": round(tr_acc, 4),
                "val_comb_acc": round(acc, 4),
                "val_comb_macro_f1": round(mf1, 4),
                "gen_gap": round(tr_acc - acc, 4),
            }
            if score > best_r_sc:
                best_r_sc = score
                best_r_pipe = pipe
            if rname.startswith("combined") and score > best_overall_score:
                best_overall_score = score
                best_overall_name = key
                best_overall_pipe = pipe
        fitted_by_regime[rname] = best_r_pipe
    train_seconds = time.perf_counter() - t_start

    model_path = out_dir / "model.pkl"
    artifact = {
        "model_name": "PromptShield Complexity 3-Tier v4_next",
        "experiment_id": "complexity_v4_next",
        "selected_variant": best_overall_name,
        "classes": list(best_overall_pipe.classes_),
        "pipeline": best_overall_pipe,
        "random_state": 42,
    }
    joblib.dump(artifact, model_path)
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()

    # Fair evaluation across all 4 sets vs baselines & existing-only regime
    standalone = joblib.load(REPO_ROOT / "models" / "complexity" / "model.pkl")["pipeline"]
    scope_v1 = get_scope_predictor("v1")
    v3_m4 = joblib.load(REPO_ROOT / "experiments" / "complexity" / "v3_m4" / "model.pkl")["pipeline"]

    eval_sets = {
        "complexity_test_40": (list(X_te_c.astype(str)), [_map_4_to_3(t) for t in y_te_c]),
        "scope_test_131": (te_scope["enhanced_prompt"].astype(str).tolist(), te_scope["complexity"].astype(str).tolist()),
        "independent_eval_36": (indep_df["prompt"].astype(str).tolist(), indep_df["complexity"].astype(str).tolist()),
        "incoming_complexity_val_60": (va_inc_cx["prompt"].astype(str).tolist(), va_inc_cx["complexity"].astype(str).tolist()),
    }

    comparison: Dict[str, Any] = {}
    t0 = time.perf_counter()
    for sname, (px, py) in eval_sets.items():
        comparison[sname] = {
            "v4_next_combined": _eval_split(py, list(best_overall_pipe.predict(px)), px),
            "ablation_existing_only_827": _eval_split(py, list(fitted_by_regime["existing_827"].predict(px)), px),
            "baseline_v3_m4": _eval_split(py, list(v3_m4.predict(px)), px),
            "baseline_standalone_4to3": _eval_split(py, [_map_4_to_3(str(x)) for x in standalone.predict(px)], px),
            "baseline_scope_v1": _eval_split(py, [scope_v1.predict(p).complexity for p in px], px),
        }
    latency_ms = ((time.perf_counter() - t0) * 1000.0) / (4 * 131.0)

    res = {
        "experiment_id": "complexity_v4_next",
        "selected_variant": best_overall_name,
        "training_time_seconds": round(train_seconds, 2),
        "ablation_validation_189": ablation_log,
        "evaluations": comparison,
        "inference_latency_ms_per_prompt": round(latency_ms, 4),
        "artifact_size_mb": round(model_path.stat().st_size / (1024 * 1024), 3),
        "artifact_sha256": model_sha,
    }
    (out_dir / "evaluation_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))

