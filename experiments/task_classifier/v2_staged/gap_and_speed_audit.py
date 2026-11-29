#!/usr/bin/env python3
"""
Guardvane / PromptShield AI — Task Classifier Category Gap & Speed Profiler.
=============================================================================
1. Investigates domain shift, vocabulary overlap, prompt length, imperative styles,
   and TF-IDF feature weights comparing:
   - Original 192 training records
   - 579 newly added Option A synthetic records
   - 48 frozen test records
2. Runs multi-iteration stage-by-stage training & inference speed profiling.

Outputs:
- experiments/task_classifier/v2_staged/gap_analysis_results.json
- experiments/task_classifier/v2_staged/speed_profile_results.json
"""

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.train_task_classifier import TASK_DATASET


def compute_wilson_ci(k: int, n: int, z: float = 1.96) -> Dict[str, float]:
    """Calculate exact Wilson score 95% confidence interval for binomial proportion."""
    p = k / n
    denom = 1 + (z**2) / n
    center = (p + (z**2) / (2 * n)) / denom
    half_width = (z * np.sqrt((p * (1 - p) + (z**2) / (4 * n)) / n)) / denom
    return {
        "k": k,
        "n": n,
        "proportion": round(float(p), 4),
        "ci95_low": round(float(max(0.0, center - half_width)), 4),
        "ci95_high": round(float(min(1.0, center + half_width)), 4),
    }


def analyze_corpus_slice(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute prompt length, prefix patterns, and topic distributions per category."""
    df = df.copy()
    df["char_len"] = df["prompt"].astype(str).str.len()
    df["word_len"] = df["prompt"].astype(str).str.split().str.len()

    out = {}
    for cat, sub in df.groupby("task_category"):
        prefixes = sub["prompt"].astype(str).str.split().str[:2].str.join(" ").value_counts().head(6).to_dict()
        devops_cli = int(
            sub["prompt"]
            .str.contains(
                r"\b(docker|kubernetes|kubectl|wsl2|tmux|systemd|linux|ubuntu|bash|sed|awk|xargs|ssh|prometheus|grafana|yaml|terraform|nginx|cron|cli|pip|npm|uv|conda|tar|curl)\b",
                case=False,
                regex=True,
            )
            .sum()
        )
        nlp_everyday = int(
            sub["prompt"]
            .str.contains(
                r"\b(summarize|translate|proofread|rephrase|bibliography|itinerary|meal prep|meeting|resume|photosynthesis|magna carta|orwell|vaccine|sleep|hiking|water cycle|weather|story|poem|dialogue)\b",
                case=False,
                regex=True,
            )
            .sum()
        )
        tech_docs = int(
            sub["prompt"]
            .str.contains(
                r"\b(documentation|adr|rfc|post-mortem|readme|onboarding|api reference|changelog|faq|prd|whitepaper|sdk|docstring)\b",
                case=False,
                regex=True,
            )
            .sum()
        )
        out[cat] = {
            "count": int(len(sub)),
            "char_len_mean": round(float(sub["char_len"].mean()), 2),
            "char_len_std": round(float(sub["char_len"].std()), 2),
            "char_len_min": int(sub["char_len"].min()),
            "char_len_max": int(sub["char_len"].max()),
            "word_len_mean": round(float(sub["word_len"].mean()), 2),
            "top_2word_prefixes": prefixes,
            "topic_signals": {
                "devops_cli_infra": devops_cli,
                "general_nlp_everyday": nlp_everyday,
                "software_tech_docs": tech_docs,
            },
        }
    return out


def extract_top_model_weights(model_path: Path, top_k: int = 12) -> Dict[str, Any]:
    """Inspect largest positive/negative class weights for key classes."""
    pipe = joblib.load(model_path)["pipeline"]
    vec = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["classifier"]
    names = np.array(vec.get_feature_names_out())
    classes = list(clf.classes_)

    weights = {}
    for idx, cls in enumerate(classes):
        coef = clf.coef_[idx]
        top_pos = np.argsort(coef)[-top_k:][::-1]
        top_neg = np.argsort(coef)[:top_k]
        weights[cls] = {
            "top_positive": [(str(names[i]), round(float(coef[i]), 3)) for i in top_pos],
            "top_negative": [(str(names[i]), round(float(coef[i]), 3)) for i in top_neg],
        }
    return weights


def run_gap_analysis(exp_dir: Path) -> None:
    """Compute uncertainty bounds, corpus shift stats, and feature coefficients."""
    orig_all = pd.DataFrame(TASK_DATASET, columns=["prompt", "task_category"])
    X_orig_tr, X_test, y_orig_tr, y_test = train_test_split(
        orig_all["prompt"],
        orig_all["task_category"],
        test_size=0.20,
        stratify=orig_all["task_category"],
        random_state=42,
    )
    orig_tr_df = pd.DataFrame({"prompt": X_orig_tr, "task_category": y_orig_tr})
    test_df = pd.DataFrame({"prompt": X_test, "task_category": y_test})
    staged_df = pd.read_csv(REPO_ROOT / "data" / "clean" / "staged" / "task_classifier_staged_train.csv")
    synth_df = staged_df.iloc[192:].copy()

    # McNemar-style exact disagreement summary on the 48 frozen test samples
    base_pipe = joblib.load(REPO_ROOT / "models" / "task_classification" / "model.pkl")["pipeline"]
    cand_pipe = joblib.load(exp_dir / "model.pkl")["pipeline"]
    b_correct = base_pipe.predict(X_test) == y_test.values
    c_correct = cand_pipe.predict(X_test) == y_test.values
    n10 = int(np.sum(b_correct & ~c_correct))  # Baseline right, candidate wrong
    n01 = int(np.sum(~b_correct & c_correct))  # Baseline wrong, candidate right
    mcnemar_p = float(stats.binomtest(min(n10, n01), n=n10 + n01, p=0.5).pvalue) if (n10 + n01) > 0 else 1.0

    payload = {
        "statistical_uncertainty_n48": {
            "baseline_acc_wilson_95ci": compute_wilson_ci(int(np.sum(b_correct)), 48),
            "candidate_acc_wilson_95ci": compute_wilson_ci(int(np.sum(c_correct)), 48),
            "per_class_8_samples_1_item_delta": round(1 / 8, 4),
            "per_class_4of8_wilson_95ci": compute_wilson_ci(4, 8),
            "per_class_2of8_wilson_95ci": compute_wilson_ci(2, 8),
            "discordant_pairs_test": {"fixed_n01": n01, "regressed_n10": n10, "exact_mcnemar_pvalue": round(mcnemar_p, 4)},
        },
        "corpus_distributions": {
            "original_train_192": analyze_corpus_slice(orig_tr_df),
            "added_synthetic_579": analyze_corpus_slice(synth_df),
            "frozen_test_48": analyze_corpus_slice(test_df),
        },
        "top_tfidf_weights": {
            "baseline": extract_top_model_weights(REPO_ROOT / "models" / "task_classification" / "model.pkl"),
            "candidate_v2": extract_top_model_weights(exp_dir / "model.pkl"),
        },
    }

    out_path = exp_dir / "gap_analysis_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("Saved gap analysis results to:", out_path)


def summarize_timings(samples_ms: List[float]) -> Dict[str, float]:
    arr = np.array(samples_ms, dtype=float)
    return {
        "median_ms": round(float(np.median(arr)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
        "std_ms": round(float(np.std(arr, ddof=1)), 4) if len(arr) > 1 else 0.0,
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
    }


def run_speed_profiling(exp_dir: Path, iterations: int = 25) -> None:
    """Measure every stage of training and inference latency across 25 warm runs."""
    staged_path = REPO_ROOT / "data" / "clean" / "staged" / "task_classifier_staged_train.csv"
    cand_model_path = exp_dir / "model.pkl"

    # Warmup once
    _ = pd.read_csv(staged_path)
    _ = joblib.load(cand_model_path)

    timings: Dict[str, List[float]] = {
        "1_csv_load_ms": [],
        "2_text_preprocessing_ms": [],
        "3_tfidf_fit_transform_ms": [],
        "4_logreg_fit_ms": [],
        "5_pipeline_fit_only_ms": [],
        "6_joblib_serialize_default_ms": [],
        "7_total_end_to_end_ms": [],
        "8_model_load_ms": [],
        "9_single_prompt_infer_ms": [],
        "10_batch48_infer_ms": [],
    }

    orig_all = pd.DataFrame(TASK_DATASET, columns=["prompt", "task_category"])
    _, X_test, _, _ = train_test_split(
        orig_all["prompt"], orig_all["task_category"], test_size=0.20, stratify=orig_all["task_category"], random_state=42
    )
    sample_prompt = [str(X_test.iloc[0])]
    batch_prompts = X_test.tolist()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_model = Path(tmpdir) / "tmp_model.pkl"

        for _ in range(iterations):
            t_e2e_0 = time.perf_counter()

            # 1. CSV load
            t0 = time.perf_counter()
            df = pd.read_csv(staged_path)
            t1 = time.perf_counter()
            timings["1_csv_load_ms"].append((t1 - t0) * 1000)

            # 2. Text preprocessing & label checks
            t0 = time.perf_counter()
            X_clean = df["prompt"].astype(str).str.strip()
            y_clean = df["task_category"].astype(str).str.strip()
            t1 = time.perf_counter()
            timings["2_text_preprocessing_ms"].append((t1 - t0) * 1000)

            # 3. TF-IDF fit_transform
            vec = TfidfVectorizer(
                lowercase=True, stop_words="english", ngram_range=(1, 2), max_features=6000, sublinear_tf=True
            )
            t0 = time.perf_counter()
            X_vec = vec.fit_transform(X_clean)
            t1 = time.perf_counter()
            timings["3_tfidf_fit_transform_ms"].append((t1 - t0) * 1000)

            # 4. LogisticRegression fit
            clf = LogisticRegression(solver="liblinear", C=1.5, class_weight="balanced", random_state=42)
            t0 = time.perf_counter()
            clf.fit(X_vec, y_clean)
            t1 = time.perf_counter()
            timings["4_logreg_fit_ms"].append((t1 - t0) * 1000)

            # 5. Combined pipeline.fit (what train_exp_v2 measured as 20.395 ms)
            pipe = Pipeline([
                ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), max_features=6000, sublinear_tf=True)),
                ("classifier", LogisticRegression(solver="liblinear", C=1.5, class_weight="balanced", random_state=42)),
            ])
            t0 = time.perf_counter()
            pipe.fit(X_clean, y_clean)
            t1 = time.perf_counter()
            timings["5_pipeline_fit_only_ms"].append((t1 - t0) * 1000)

            # 6. Serialization (joblib.dump)
            t0 = time.perf_counter()
            joblib.dump({"pipeline": pipe, "classes": list(clf.classes_)}, tmp_model)
            t1 = time.perf_counter()
            timings["6_joblib_serialize_default_ms"].append((t1 - t0) * 1000)

            # Total e2e excluding duplicate step 5 (1+2+3+4+6)
            total_ms = (
                timings["1_csv_load_ms"][-1]
                + timings["2_text_preprocessing_ms"][-1]
                + timings["3_tfidf_fit_transform_ms"][-1]
                + timings["4_logreg_fit_ms"][-1]
                + timings["6_joblib_serialize_default_ms"][-1]
            )
            timings["7_total_end_to_end_ms"].append(total_ms)

            # 8. Model load latency
            t0 = time.perf_counter()
            loaded = joblib.load(tmp_model)["pipeline"]
            t1 = time.perf_counter()
            timings["8_model_load_ms"].append((t1 - t0) * 1000)

            # 9. Single prompt inference latency
            t0 = time.perf_counter()
            _ = loaded.predict_proba(sample_prompt)
            t1 = time.perf_counter()
            timings["9_single_prompt_infer_ms"].append((t1 - t0) * 1000)

            # 10. Batch-48 inference latency
            t0 = time.perf_counter()
            _ = loaded.predict_proba(batch_prompts)
            t1 = time.perf_counter()
            timings["10_batch48_infer_ms"].append((t1 - t0) * 1000)

    summary = {
        "iterations": iterations,
        "dataset_rows": 771,
        "artifact_size_bytes": cand_model_path.stat().st_size,
        "stages": {k: summarize_timings(v) for k, v in timings.items()},
    }

    out_path = exp_dir / "speed_profile_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Saved speed profile results to:", out_path)
    for k, s in summary["stages"].items():
        print(f"  {k:<32}: median={s['median_ms']:7.3f} ms | mean={s['mean_ms']:7.3f} ms | std={s['std_ms']:6.3f} ms")


def main() -> None:
    exp_dir = Path(__file__).resolve().parent
    run_gap_analysis(exp_dir)
    run_speed_profiling(exp_dir, iterations=25)


if __name__ == "__main__":
    main()

