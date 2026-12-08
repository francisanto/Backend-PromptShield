#!/usr/bin/env python3
"""
Milestone 4 Experiment — Complexity Model Cross-Domain Candidate (`experiments/complexity/v3_m4/`).
Trains a unified 3-tier complexity classifier (`low`, `medium`, `high`) using non-leaking
`COMPLEXITY_DATASET` train split (mapped cleanly) + `data/staging/implementation_scope/train_staged_scope.csv`,
tuned on `data/splits/val.csv`, then compares side-by-side against Standalone `models/complexity/model.pkl`
and Scope v1 across ALL 3 test benchmarks.
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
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


def run_experiment() -> Dict[str, Any]:
    out_dir = Path(__file__).resolve().parent

    df_c = pd.DataFrame(COMPLEXITY_DATASET, columns=["prompt", "tier4"])
    X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(
        df_c["prompt"], df_c["tier4"], test_size=0.20, stratify=df_c["tier4"], random_state=42
    )

    tr_scope = pd.read_csv(REPO_ROOT / "data" / "staging" / "implementation_scope" / "train_staged_scope.csv")
    val_scope = pd.read_csv(REPO_ROOT / "data" / "splits" / "val.csv")
    te_scope = pd.read_csv(REPO_ROOT / "data" / "splits" / "test.csv")
    indep_scope = pd.read_csv(REPO_ROOT / "data" / "clean" / "independent_eval_dataset.csv")

    X_tr = list(X_tr_c.astype(str)) + tr_scope["enhanced_prompt"].astype(str).tolist()
    y_tr = [_map_4_to_3(t) for t in y_tr_c] + tr_scope["complexity"].astype(str).tolist()

    X_va = val_scope["enhanced_prompt"].astype(str).tolist()
    y_va = val_scope["complexity"].astype(str).tolist()

    def make_union():
        return FeatureUnion([
            ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=10000, sublinear_tf=True)),
            ("char", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), max_features=12000, min_df=2, sublinear_tf=True)),
        ])

    candidates = {
        "lr_c2_bal": Pipeline([("feat", make_union()), ("clf", LogisticRegression(solver="liblinear", C=2.0, class_weight="balanced", random_state=42))]),
        "lr_c1.5_unbal": Pipeline([("feat", make_union()), ("clf", LogisticRegression(solver="liblinear", C=1.5, class_weight=None, random_state=42))]),
        "svc_cal": Pipeline([("feat", make_union()), ("clf", CalibratedClassifierCV(LinearSVC(C=0.6, class_weight="balanced", random_state=42), method="sigmoid", cv=3))]),
    }

    best_name = ""
    best_val_score = -1.0
    best_pipe = None
    val_res = {}
    for name, pipe in candidates.items():
        pipe.fit(X_tr, y_tr)
        pv = pipe.predict(X_va)
        acc = float(accuracy_score(y_va, pv))
        mf1 = float(f1_score(y_va, pv, average="macro", zero_division=0))
        val_res[name] = {"accuracy": round(acc, 4), "macro_f1": round(mf1, 4)}
        if (0.5 * acc + 0.5 * mf1) > best_val_score:
            best_val_score = 0.5 * acc + 0.5 * mf1
            best_name = name
            best_pipe = pipe

    model_path = out_dir / "model.pkl"
    joblib.dump({"model_name": "Complexity 3-Tier Unified v3_m4", "pipeline": best_pipe, "classes": list(best_pipe.classes_)}, model_path)

    # Fair evaluation against Standalone v2 & Scope v1 across 3 benchmarks
    standalone = joblib.load(REPO_ROOT / "models" / "complexity" / "model.pkl")["pipeline"]
    scope_v1 = get_scope_predictor("v1")

    benchmarks = [
        ("complexity_test_40_mapped3", list(X_te_c.astype(str)), [_map_4_to_3(t) for t in y_te_c]),
        ("scope_test_131", te_scope["enhanced_prompt"].astype(str).tolist(), te_scope["complexity"].astype(str).tolist()),
        ("independent_eval_36", indep_scope["prompt"].astype(str).tolist(), indep_scope["complexity"].astype(str).tolist()),
    ]
    comparison: Dict[str, Any] = {}
    t0 = time.perf_counter()
    for bname, px, py in benchmarks:
        p_cand = list(best_pipe.predict(px))
        p_stand = [_map_4_to_3(str(x)) for x in standalone.predict(px)]
        p_scope = [scope_v1.predict(p).complexity for p in px]
        comparison[bname] = {
            "n": len(px),
            "v3_m4_unified": {"accuracy": round(float(accuracy_score(py, p_cand)), 4), "macro_f1": round(float(f1_score(py, p_cand, average="macro", zero_division=0)), 4)},
            "standalone_4to3": {"accuracy": round(float(accuracy_score(py, p_stand)), 4), "macro_f1": round(float(f1_score(py, p_stand, average="macro", zero_division=0)), 4)},
            "scope_v1": {"accuracy": round(float(accuracy_score(py, p_scope)), 4), "macro_f1": round(float(f1_score(py, p_scope, average="macro", zero_division=0)), 4)},
        }
    latency_ms = ((time.perf_counter() - t0) * 1000.0) / 131.0

    metrics = {
        "experiment_id": "complexity_v3_m4",
        "selected_variant": best_name,
        "validation_129": val_res,
        "cross_dataset_comparison": comparison,
        "inference_latency_ms_per_prompt": round(latency_ms, 4),
        "artifact_size_mb": round(model_path.stat().st_size / (1024 * 1024), 3),
    }
    (out_dir / "evaluation_results.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))

