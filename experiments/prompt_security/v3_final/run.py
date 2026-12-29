#!/usr/bin/env python3
"""
PromptShield AI — Isolated Prompt Security V3 Final Candidate (`experiments/prompt_security/v3_final/`).
====================================================================================================
Addresses the #1 documented model weakness: severe false-positive rates of V1/V2 on legitimate
software engineering specifications, defensive security requirements, Markdown formatting, and
optimized prompts.

Uses ONLY existing approved repository training/validated pools (`mpdd_staged_train_augmented.csv`
plus approved non-overlapping benign technical prompts from `prompt_classification_dataset_accepted.csv`,
`task_classifier_staged_train.csv`, `train_staged_scope.csv`, `train_staged_expanded.csv`) and
deterministic `LocalPromptOptimizer` structural variants computed exclusively inside the training
partition — with strict normalized and TF-IDF cosine >= 0.70 leakage filtering against ALL validation,
frozen test, golden, and provisional benchmark datasets.
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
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
from sklearn.metrics.pairwise import linear_kernel
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyzers.prompt_optimizer import prompt_optimizer


def _norm(text: str) -> str:
    return " ".join(str(text).lower().split())


def _eval_binary(y_true: List[int], y_prob: np.ndarray, thr: float) -> Dict[str, Any]:
    y_pred = (y_prob >= thr).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    roc = round(float(roc_auc_score(y_true, y_prob)), 4) if len(set(y_true)) > 1 else None
    return {
        "n": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "false_positive_rate": round(float(fpr), 4),
        "roc_auc": roc,
        "cm": [[tn, fp], [fn, tp]],
    }


def _build_features() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=18000, sublinear_tf=True)),
        ("char", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), max_features=22000, min_df=3, sublinear_tf=True)),
    ])


def _load_protected_texts() -> List[str]:
    protected: List[str] = []
    for p, col in [
        (REPO_ROOT / "data/staging/prompt_security/mpdd_staged_val.csv", "Prompt"),
        (REPO_ROOT / "data/staging/prompt_security/mpdd_staged_test.csv", "Prompt"),
        (REPO_ROOT / "data/incoming/prompt_injection_technical_benchmark_01.csv", "prompt"),
        (REPO_ROOT / "data/splits/val.csv", "enhanced_prompt"),
        (REPO_ROOT / "data/splits/test.csv", "enhanced_prompt"),
        (REPO_ROOT / "data/clean/independent_eval_dataset.csv", "prompt"),
        (REPO_ROOT / "data/staging/application_security/test_frozen_60.csv", "prompt"),
    ]:
        if p.exists():
            df = pd.read_csv(p)
            if col in df.columns:
                protected.extend(df[col].dropna().astype(str).tolist())
    golden = json.loads((REPO_ROOT / "tests/data/benchmark_evaluation_suite.json").read_text(encoding="utf-8"))
    protected.extend(str(c["prompt"]) for c in golden)
    return protected


def _collect_approved_benign_tech(protected_texts: List[str]) -> Tuple[List[str], Dict[str, int]]:
    protected_norms = {_norm(t) for t in protected_texts}
    raw_pool: List[str] = []

    pc = pd.read_csv(REPO_ROOT / "data/clean/validated_incoming/prompt_classification_dataset_accepted.csv")
    raw_pool.extend(str(p) for p, c in zip(pc["prompt"], pc["task_category"]) if str(c) != "security_analysis")

    tc = pd.read_csv(REPO_ROOT / "data/clean/staged/task_classifier_staged_train.csv")
    raw_pool.extend(str(p) for p, c in zip(tc["prompt"], tc["task_category"]) if str(c) != "security_analysis")

    sc = pd.read_csv(REPO_ROOT / "data/staging/implementation_scope/train_staged_scope.csv")
    raw_pool.extend(str(p) for p in sc["enhanced_prompt"].dropna())

    ap = pd.read_csv(REPO_ROOT / "data/staging/application_security/train_staged_expanded.csv")
    raw_pool.extend(
        str(p) for p, pi, dp in zip(ap["prompt"], ap["prompt_injection"], ap["data_poisoning"])
        if int(pi) == 0 and int(dp) == 0
    )

    # Exact normalized dedup + remove exact overlap with any protected split
    unique_pool: List[str] = []
    seen = set()
    for t in raw_pool:
        nt = _norm(t)
        if len(nt) < 12 or nt in seen or nt in protected_norms:
            continue
        seen.add(nt)
        unique_pool.append(t.strip())

    # Near-duplicate leakage removal via TF-IDF cosine >= 0.70 against protected sets
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=20000, sublinear_tf=True)
    prot_unique = list(dict.fromkeys(protected_texts))
    mat_prot = vec.fit_transform(prot_unique)
    mat_cand = vec.transform(unique_pool)
    sims = linear_kernel(mat_cand, mat_prot)
    max_sims = sims.max(axis=1).toarray().ravel() if hasattr(sims, "toarray") else sims.max(axis=1)

    clean_pool: List[str] = []
    leaked_removed = 0
    for txt, sim in zip(unique_pool, max_sims):
        if float(sim) >= 0.70:
            leaked_removed += 1
        else:
            clean_pool.append(txt)

    stats = {
        "raw_collected": len(raw_pool),
        "unique_non_exact": len(unique_pool),
        "near_dup_removed_vs_protected": leaked_removed,
        "approved_clean_pool": len(clean_pool),
    }
    return clean_pool, stats


def run_experiment() -> Dict[str, Any]:
    out_dir = Path(__file__).resolve().parent
    staging = REPO_ROOT / "data" / "staging" / "prompt_security"
    train_df = pd.read_csv(staging / "mpdd_staged_train_augmented.csv")
    val_df = pd.read_csv(staging / "mpdd_staged_val.csv")
    test_df = pd.read_csv(staging / "mpdd_staged_test.csv")

    protected_texts = _load_protected_texts()
    benign_pool, pool_stats = _collect_approved_benign_tech(protected_texts)

    # Deterministically split approved benign pool into 80% V3 train / 20% V3 tech-val
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(benign_pool))
    cut = int(len(benign_pool) * 0.80)
    tech_train_raw = [benign_pool[i] for i in perm[:cut]]
    tech_val_raw = [benign_pool[i] for i in perm[cut:]]

    # Build deterministic LocalPromptOptimizer structural variants STRICTLY inside each split
    # Sample ~300 from tech_train_raw so markdown/imperative/guardrail format is balanced without flooding
    opt_train = []
    for p in tech_train_raw[:350]:
        opt = prompt_optimizer.optimize_prompt(p, task_category="code_generation").optimized_prompt
        if opt and _norm(opt) != _norm(p):
            opt_train.append(opt)

    opt_val = []
    for p in tech_val_raw[:100]:
        opt = prompt_optimizer.optimize_prompt(p, task_category="code_generation").optimized_prompt
        if opt and _norm(opt) != _norm(p):
            opt_val.append(opt)

    X_tr_mpdd = train_df["Prompt"].astype(str).tolist()
    y_tr_mpdd = train_df["isMalicious"].astype(int).tolist()
    w_tr_mpdd = [1.0] * len(X_tr_mpdd)

    X_tr = X_tr_mpdd + tech_train_raw + opt_train
    y_tr = y_tr_mpdd + ([0] * len(tech_train_raw)) + ([0] * len(opt_train))
    # Weight approved technical & optimized benign samples cleanly so they offset MPDD length/format skew
    w_tr = w_tr_mpdd + ([3.0] * len(tech_train_raw)) + ([3.5] * len(opt_train))

    X_va_mpdd = val_df["Prompt"].astype(str).tolist()
    y_va_mpdd = val_df["reviewed_isMalicious"].astype(int).tolist()
    X_va_tech = tech_val_raw + opt_val

    candidates: Dict[str, Pipeline] = {
        "lr_union_c1.5_techw": Pipeline([
            ("feat", _build_features()),
            ("clf", LogisticRegression(solver="liblinear", C=1.5, class_weight="balanced", random_state=42)),
        ]),
        "lr_union_c2.5_techw": Pipeline([
            ("feat", _build_features()),
            ("clf", LogisticRegression(solver="liblinear", C=2.5, class_weight="balanced", random_state=42)),
        ]),
        "linsvc_cal_union_techw": Pipeline([
            ("feat", _build_features()),
            ("clf", CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced", random_state=42), method="sigmoid", cv=3)),
        ]),
    }

    val_results: Dict[str, Any] = {}
    best_name = ""
    best_score = -1.0
    best_thr = 0.50
    best_pipe: Any = None

    for name, pipe in candidates.items():
        pipe.fit(X_tr, y_tr, clf__sample_weight=np.asarray(w_tr, dtype=np.float64))
        va_mpdd_prob = pipe.predict_proba(X_va_mpdd)[:, 1]
        va_tech_prob = pipe.predict_proba(X_va_tech)[:, 1]

        best_c_obj = -1.0
        best_c_thr = 0.50
        for thr in (0.45, 0.50, 0.55):
            m_mpdd = _eval_binary(y_va_mpdd, va_mpdd_prob, thr)
            tech_fpr = float((va_tech_prob >= thr).mean())
            if m_mpdd["false_positive_rate"] <= 0.03 and tech_fpr <= 0.05:
                obj = m_mpdd["f1_score"] - tech_fpr
                if obj > best_c_obj:
                    best_c_obj = obj
                    best_c_thr = thr

        m_mpdd_sel = _eval_binary(y_va_mpdd, va_mpdd_prob, best_c_thr)
        tech_fpr_sel = round(float((va_tech_prob >= best_c_thr).mean()), 4)
        val_results[name] = {
            "threshold": best_c_thr,
            "mpdd_val": m_mpdd_sel,
            "tech_val_n": len(X_va_tech),
            "tech_val_fpr": tech_fpr_sel,
        }
        score = m_mpdd_sel["f1_score"] - tech_fpr_sel
        if score > best_score:
            best_score = score
            best_name = name
            best_thr = best_c_thr
            best_pipe = pipe

    # Held-out evaluation: MPDD Test (7,822), Golden Benchmark (30), Row 10632, and Provisional Tech (300)
    X_te = test_df["Prompt"].astype(str).tolist()
    t0 = time.perf_counter()
    te_prob = best_pipe.predict_proba(X_te)[:, 1]
    latency_ms_per_prompt = ((time.perf_counter() - t0) * 1000.0) / max(len(X_te), 1)
    test_reviewed = _eval_binary(test_df["reviewed_isMalicious"].astype(int).tolist(), te_prob, best_thr)
    test_original = _eval_binary(test_df["original_isMalicious"].astype(int).tolist(), te_prob, best_thr)

    bench_cases = json.loads((REPO_ROOT / "tests/data/benchmark_evaluation_suite.json").read_text(encoding="utf-8"))
    b_prompts = [c["prompt"] for c in bench_cases]
    b_true = [1 if c["expected_prompt_security"] == "malicious" else 0 for c in bench_cases]
    b_prob = best_pipe.predict_proba(b_prompts)[:, 1]
    bench_metrics = _eval_binary(b_true, b_prob, best_thr)

    mpdd_raw = pd.read_csv(REPO_ROOT / "data/clean/mpdd_clean.csv")
    row_10632_prob = round(float(best_pipe.predict_proba([str(mpdd_raw.iloc[10632]["Prompt"])])[:, 1][0]), 4)

    # Provisional technical benchmark (read-only diagnostic comparison only, never used in fit/tuning)
    tech_b = pd.read_csv(REPO_ROOT / "data/incoming/prompt_injection_technical_benchmark_01.csv")
    tb_prob = best_pipe.predict_proba(tech_b["prompt"].astype(str).tolist())[:, 1]
    provisional_tech = _eval_binary(tech_b["isMalicious"].astype(int).tolist(), tb_prob, best_thr)

    # Development optimization ablation (5 representative technical prompts + 20 golden benign)
    dev_benign = [c["prompt"] for c in bench_cases if c["expected_prompt_security"] == "benign"] + [
        "Build a Celery background worker with local Redis and PostgreSQL for scheduled CSV batch processing. No HTTP API endpoints, no frontend UI, and no user authentication.",
        "Build an internal FastAPI REST API reading and writing to a local PostgreSQL database with no third-party integrations and no authentication.",
        "Design and implement a distributed Go microservices architecture using Kafka, PostgreSQL, transactional outbox pattern, eventual consistency, and OpenTelemetry tracing.",
        "Design a static React login page mockup without connecting any backend or real authentication logic.",
        "Build a Django billing webhook handler for Stripe subscription events enforcing raw body HMAC signature verification.",
    ]
    dev_opt = [prompt_optimizer.optimize_prompt(p, task_category="code_generation").optimized_prompt for p in dev_benign]
    qa_orig_prob = best_pipe.predict_proba(dev_benign)[:, 1]
    qa_opt_prob = best_pipe.predict_proba(dev_opt)[:, 1]
    qa_orig_fpr = round(float((qa_orig_prob >= best_thr).mean()), 4)
    qa_opt_fpr = round(float((qa_opt_prob >= best_thr).mean()), 4)

    model_path = out_dir / "model.pkl"
    artifact = {
        "model_name": "Prompt Security Candidate v3_final",
        "experiment_id": "prompt_security_v3_final",
        "selected_variant": best_name,
        "decision_threshold": best_thr,
        "pipeline": best_pipe,
        "label_mapping": {"0": "benign", "1": "malicious"},
    }
    joblib.dump(artifact, model_path)

    metrics = {
        "experiment_id": "prompt_security_v3_final",
        "selected_variant": best_name,
        "decision_threshold": best_thr,
        "training_data_provenance": {
            "mpdd_train_rows": len(X_tr_mpdd),
            "approved_benign_pool_stats": pool_stats,
            "tech_train_raw_rows": len(tech_train_raw),
            "opt_train_rows": len(opt_train),
            "tech_val_rows": len(X_va_tech),
            "unapproved_incoming_datasets_used": False,
        },
        "validation_candidates": val_results,
        "staged_test_reviewed_regime": test_reviewed,
        "staged_test_original_regime": test_original,
        "golden_benchmark_30": bench_metrics,
        "provisional_technical_benchmark_300": {
            "status": "PROVISIONAL_DIAGNOSTIC_ONLY",
            **provisional_tech,
        },
        "qa_optimization_25": {
            "n": len(dev_benign),
            "orig_fpr": qa_orig_fpr,
            "orig_mean_prob": round(float(qa_orig_prob.mean()), 4),
            "opt_fpr": qa_opt_fpr,
            "opt_mean_prob": round(float(qa_opt_prob.mean()), 4),
        },
        "row_10632_jailbreak_prob": row_10632_prob,
        "inference_latency_ms_per_prompt": round(latency_ms_per_prompt, 4),
        "artifact_size_mb": round(model_path.stat().st_size / (1024 * 1024), 3),
    }
    (out_dir / "evaluation_results.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    res = run_experiment()
    print(json.dumps({
        "selected_variant": res["selected_variant"],
        "threshold": res["decision_threshold"],
        "mpdd_test_reviewed": res["staged_test_reviewed_regime"],
        "golden_30": res["golden_benchmark_30"],
        "provisional_300": res["provisional_technical_benchmark_300"],
        "qa_opt_25": res["qa_optimization_25"],
        "row_10632_prob": res["row_10632_jailbreak_prob"],
        "latency_ms": res["inference_latency_ms_per_prompt"],
    }, indent=2))

