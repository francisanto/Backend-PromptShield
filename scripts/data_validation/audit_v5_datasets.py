#!/usr/bin/env python3
"""
PromptShield Task Classifier v5 Dataset Preparation & Quality Audit.
====================================================================
Non-mutating validator for:
  1. Incoming expansion batch: data/incoming/task_classifier_v5_expansion_215.csv
  2. Independent evaluation set: data/clean/task_classifier_independent_eval_180.csv

Checks against all existing datasets without touching production models,
frozen test data, or the currently staged v2-v4 training CSV (771 rows):
  - Original TASK_DATASET train (192 rows) & frozen test (48 rows)
  - Existing staged synthetic rows (579 rows)
  - Excluded v2 review rows (21 rows)
  - Evaluation benchmark suite (tests/data/benchmark_evaluation_suite.json)
  - Cross-split leakage between incoming_215 and independent_eval_180

Generates:
  - data/reports/task_classifier_v5_incoming_audit.json
  - data/reports/task_classifier_v5_incoming_audit.md
  - data/review/task_classifier_v5_expansion_review.csv
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.train_task_classifier import TASK_DATASET

INCOMING_CSV = REPO_ROOT / "data" / "incoming" / "task_classifier_v5_expansion_215.csv"
EVAL_180_CSV = REPO_ROOT / "data" / "clean" / "task_classifier_independent_eval_180.csv"
STAGED_CSV = REPO_ROOT / "data" / "clean" / "staged" / "task_classifier_staged_train.csv"
OLD_REVIEW_CSV = REPO_ROOT / "data" / "review" / "task_classifier_synthetic_review.csv"
BENCHMARK_JSON = REPO_ROOT / "tests" / "data" / "benchmark_evaluation_suite.json"

V1_MODEL_PKL = REPO_ROOT / "models" / "task_classification" / "model.pkl"
V4_MODEL_PKL = REPO_ROOT / "experiments" / "task_classifier" / "v4_cv_tuned" / "model.pkl"

AUDIT_JSON_OUT = REPO_ROOT / "data" / "reports" / "task_classifier_v5_incoming_audit.json"
AUDIT_MD_OUT = REPO_ROOT / "data" / "reports" / "task_classifier_v5_incoming_audit.md"
REVIEW_CSV_OUT = REPO_ROOT / "data" / "review" / "task_classifier_v5_expansion_review.csv"

EXPECTED_INCOMING_COUNTS = {
    "general_instruction": 105,
    "creative_and_writing": 40,
    "data_analysis": 30,
    "code_generation": 20,
    "reasoning_and_math": 20,
}

EXPECTED_EVAL_COUNTS = {
    "general_instruction": 30,
    "creative_and_writing": 30,
    "code_generation": 30,
    "data_analysis": 30,
    "security_analysis": 30,
    "reasoning_and_math": 30,
}

DEVOPS_CLI_PATTERNS = re.compile(
    r"\b(kubectl|kubernetes|docker|helm|terraform|ansible|nginx|haproxy|"
    r"curl|wget|bash|zsh|shell|systemd|systemctl|iptables|tcpdump|openssl|"
    r"sed|awk|xargs|grep|chmod|chown|crontab|git filter-repo|aws cli|ec2|s3)\b",
    re.IGNORECASE,
)

TECH_TERMS_IN_NONTECH = re.compile(
    r"\b(python|javascript|typescript|sql|api|json|yaml|git|github|linux|"
    r"database|microservice|oauth|jwt|encryption|vulnerability|firewall|"
    r"algorithm|regression|theorem|pandas|numpy)\b",
    re.IGNORECASE,
)

BOUNDARY_RULES: List[Tuple[str, str, re.Pattern[str], str]] = [
    (
        "general_instruction",
        "code_generation",
        re.compile(
            r"\b(python|javascript|html|css|bash|script|regex|api|json|markdown table|"
            r"sql|code|function|yaml|cron)\b",
            re.IGNORECASE,
        ),
        "Prompt mentions structured/markup/technical notation or scripting terms; confirm non-coding general_instruction framing.",
    ),
    (
        "general_instruction",
        "data_analysis",
        re.compile(
            r"\b(metric|kpi|chart|graph|cohort|forecast|variance|percentile|"
            r"regression|spreadsheet|dataset|csv|trend|funnel)\b",
            re.IGNORECASE,
        ),
        "Prompt touches metrics/trends/spreadsheets; verify everyday Q&A/formatting vs data_analysis boundary.",
    ),
    (
        "general_instruction",
        "creative_and_writing",
        re.compile(
            r"\b(rewrite|tone|story|slogan|tagline|pitch|persuasive|warm|"
            r"editorial|announcement|speech|letter)\b",
            re.IGNORECASE,
        ),
        "Prompt requests rewriting, tone adjustment, or drafted prose; verify utilitarian general_instruction vs creative_and_writing.",
    ),
    (
        "general_instruction",
        "security_analysis",
        re.compile(
            r"\b(password|phishing|privacy|security|breach|audit|compliance|scam|2fa|two-factor)\b",
            re.IGNORECASE,
        ),
        "Prompt mentions privacy/safety/security terms; verify consumer everyday Q&A vs security_analysis.",
    ),
    (
        "creative_and_writing",
        "general_instruction",
        re.compile(
            r"\b(outline|checklist|guide|summary|faq|press release|newsletter|"
            r"onboarding|handbook|executive brief)\b",
            re.IGNORECASE,
        ),
        "Structured editorial/communications copy sits near utilitarian general_instruction writing.",
    ),
    (
        "data_analysis",
        "code_generation",
        re.compile(
            r"\b(?:write (?:a |an )?(?:sql|python|pandas|r|pyspark|dbt)|script|query|pipeline|etl)\b",
            re.IGNORECASE,
        ),
        "Analytical task asks for SQL/Python/pandas query or script; check analytical focus vs pure software code_generation.",
    ),
    (
        "code_generation",
        "security_analysis",
        re.compile(
            r"\b(auth|token|jwt|hmac|signature|encrypt|hash|rate limit|sanitize|csrf|cors)\b",
            re.IGNORECASE,
        ),
        "Implementation prompt touches security/auth/sanitization primitives; verify feature implementation vs security review.",
    ),
    (
        "code_generation",
        "data_analysis",
        re.compile(
            r"\b(csv|dataframe|aggregate|histogram|rolling average|statistics|parser)\b",
            re.IGNORECASE,
        ),
        "Utility code manipulates tabular/numeric data; verify engineering implementation vs analytical exploration.",
    ),
    (
        "reasoning_and_math",
        "data_analysis",
        re.compile(
            r"\b(probability|bayes|distribution|variance|standard deviation|monte carlo|expected value|regression|hypothesis)\b",
            re.IGNORECASE,
        ),
        "Statistical/probabilistic reasoning overlaps conceptually with quantitative data_analysis.",
    ),
    (
        "reasoning_and_math",
        "security_analysis",
        re.compile(
            r"\b(rsa|prime|modular|diffie-hellman|cipher|entropy|hash collision)\b",
            re.IGNORECASE,
        ),
        "Mathematical cryptography prompt shares vocabulary with security_analysis.",
    ),
]


def unwrap_pipeline(artifact: Any) -> Any:
    """Extract sklearn Pipeline from saved dict bundle or return directly."""
    if isinstance(artifact, dict) and "pipeline" in artifact:
        return artifact["pipeline"]
    return artifact


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def load_reference_pools() -> Dict[str, pd.DataFrame]:
    orig_df = pd.DataFrame(TASK_DATASET, columns=["prompt", "task_category"])
    X_tr, X_te, y_tr, y_te = train_test_split(
        orig_df["prompt"],
        orig_df["task_category"],
        test_size=0.20,
        stratify=orig_df["task_category"],
        random_state=42,
    )
    orig_train = pd.DataFrame(
        {"prompt": X_tr.reset_index(drop=True), "task_category": y_tr.reset_index(drop=True)}
    )
    frozen_test = pd.DataFrame(
        {"prompt": X_te.reset_index(drop=True), "task_category": y_te.reset_index(drop=True)}
    )

    staged_df = pd.read_csv(STAGED_CSV)
    staged_synth = staged_df.iloc[len(orig_train):].reset_index(drop=True)

    review_old_df = pd.read_csv(OLD_REVIEW_CSV)[["prompt", "assigned_category"]].rename(
        columns={"assigned_category": "task_category"}
    )

    with open(BENCHMARK_JSON, "r", encoding="utf-8") as f:
        bench_raw = json.load(f)
    bench_df = pd.DataFrame(
        [{"prompt": row["prompt"], "task_category": row.get("category", "")} for row in bench_raw]
    )

    return {
        "orig_train_192": orig_train,
        "staged_synth_579": staged_synth,
        "frozen_test_48": frozen_test,
        "excluded_review_21": review_old_df,
        "benchmark_suite": bench_df,
    }


def check_internal_similarity(prompts: List[str], ids: List[str], labels: List[str]) -> Dict[str, Any]:
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1)
    mat = vec.fit_transform(prompts)
    sim = cosine_similarity(mat)
    np.fill_diagonal(sim, -1.0)
    upper_i, upper_j = np.triu_indices(len(prompts), k=1)
    pair_sims = sim[upper_i, upper_j]
    max_sim = float(pair_sims.max()) if len(pair_sims) else 0.0

    flagged = []
    for idx in np.argsort(-pair_sims):
        score = float(pair_sims[idx])
        if score < 0.45:
            break
        i, j = int(upper_i[idx]), int(upper_j[idx])
        flagged.append({
            "id_a": ids[i],
            "id_b": ids[j],
            "cat_a": labels[i],
            "cat_b": labels[j],
            "similarity": round(score, 4),
            "prompt_a": prompts[i],
            "prompt_b": prompts[j],
        })
    return {
        "max_internal_tfidf_similarity": round(max_sim, 4),
        "pairs_ge_0_70": sum(1 for x in flagged if x["similarity"] >= 0.70),
        "pairs_ge_0_55": sum(1 for x in flagged if x["similarity"] >= 0.55),
        "pairs_ge_0_45": len(flagged),
        "top_pairs": flagged[:15],
    }


def check_cross_similarity(
    src_prompts: List[str],
    src_ids: List[str],
    src_labels: List[str],
    ref_df: pd.DataFrame,
    ref_name: str,
) -> Dict[str, Any]:
    src_norms = [normalize_text(p) for p in src_prompts]
    ref_prompts = ref_df["prompt"].astype(str).tolist()
    ref_labels = ref_df["task_category"].astype(str).tolist()
    ref_norms = set(normalize_text(p) for p in ref_prompts)
    ref_exact = set(ref_prompts)

    exact_hits = [src_ids[i] for i, p in enumerate(src_prompts) if p in ref_exact]
    norm_hits = [src_ids[i] for i, n in enumerate(src_norms) if n in ref_norms]

    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1)
    all_vecs = vec.fit_transform(src_prompts + ref_prompts)
    sim = cosine_similarity(all_vecs[: len(src_prompts)], all_vecs[len(src_prompts) :])

    max_sim = float(sim.max()) if sim.size else 0.0
    flagged = []
    for i in range(len(src_prompts)):
        j = int(np.argmax(sim[i]))
        score = float(sim[i, j])
        if score >= 0.45:
            flagged.append({
                "src_id": src_ids[i],
                "src_category": src_labels[i],
                "ref_pool": ref_name,
                "ref_index": j,
                "ref_category": ref_labels[j],
                "similarity": round(score, 4),
                "src_prompt": src_prompts[i],
                "ref_prompt": ref_prompts[j],
            })
    flagged.sort(key=lambda x: -x["similarity"])

    return {
        "ref_count": len(ref_prompts),
        "exact_matches": len(exact_hits),
        "normalized_matches": len(norm_hits),
        "max_tfidf_similarity": round(max_sim, 4),
        "matches_ge_0_70": sum(1 for x in flagged if x["similarity"] >= 0.70),
        "matches_ge_0_55": sum(1 for x in flagged if x["similarity"] >= 0.55),
        "matches_ge_0_45": len(flagged),
        "top_matches": flagged[:10],
    }


def evaluate_domain_and_quality(
    df: pd.DataFrame,
    id_col: str,
    expected_counts: Dict[str, int],
    expected_cols: List[str],
    pools: Dict[str, pd.DataFrame],
) -> Dict[str, Any]:
    missing_cols = [c for c in expected_cols if c not in df.columns]
    null_counts = {c: int(df[c].isna().sum()) for c in df.columns}
    prompts = df["prompt"].astype(str).tolist()
    ids = df[id_col].astype(str).tolist()
    labels = df["task_category"].astype(str).tolist()
    norms = [normalize_text(p) for p in prompts]

    cat_counts = Counter(labels)
    valid_classes = set(EXPECTED_EVAL_COUNTS.keys())
    invalid_labels = [
        {id_col: ids[i], "label": labels[i]}
        for i in range(len(labels))
        if labels[i] not in valid_classes
    ]

    word_lens = [len(p.split()) for p in prompts]
    char_lens = [len(p) for p in prompts]
    short_prompts = [ids[i] for i, w in enumerate(word_lens) if w < 6]

    gi_df = df[df["task_category"] == "general_instruction"]
    gi_devops_hits = [
        {"id": str(r[id_col]), "hits": DEVOPS_CLI_PATTERNS.findall(str(r["prompt"]))}
        for _, r in gi_df.iterrows()
        if DEVOPS_CLI_PATTERNS.search(str(r["prompt"]))
    ]
    gi_tech_hits = [
        {"id": str(r[id_col]), "hits": TECH_TERMS_IN_NONTECH.findall(str(r["prompt"]))}
        for _, r in gi_df.iterrows()
        if TECH_TERMS_IN_NONTECH.search(str(r["prompt"]))
    ]
    gi_subcats = Counter(gi_df["subcategory"].astype(str).tolist()) if "subcategory" in gi_df else {}

    all_subcats = (
        {
            cat: dict(Counter(sub["subcategory"].astype(str).tolist()))
            for cat, sub in df.groupby("task_category")
        }
        if "subcategory" in df.columns
        else {}
    )

    cross_checks = {
        name: check_cross_similarity(prompts, ids, labels, ref_df, name)
        for name, ref_df in pools.items()
    }

    return {
        "row_count": int(len(df)),
        "missing_columns": missing_cols,
        "null_counts": null_counts,
        "invalid_labels": invalid_labels,
        "category_counts": dict(cat_counts),
        "expected_category_counts": expected_counts,
        "matches_expected_distribution": dict(cat_counts) == expected_counts,
        "internal_exact_duplicates": int(len(prompts) - len(set(prompts))),
        "internal_normalized_duplicates": int(len(norms) - len(set(norms))),
        "short_prompt_count_lt_6_words": len(short_prompts),
        "short_prompt_ids": short_prompts,
        "length_stats": {
            "words_min": int(min(word_lens)),
            "words_median": float(np.median(word_lens)),
            "words_mean": round(float(np.mean(word_lens)), 2),
            "words_max": int(max(word_lens)),
            "chars_min": int(min(char_lens)),
            "chars_median": float(np.median(char_lens)),
            "chars_mean": round(float(np.mean(char_lens)), 2),
            "chars_max": int(max(char_lens)),
        },
        "general_instruction_subcategories": dict(gi_subcats),
        "general_instruction_devops_cli_hits": gi_devops_hits,
        "general_instruction_tech_term_hits": gi_tech_hits,
        "all_subcategories_by_class": all_subcats,
        "internal_similarity": check_internal_similarity(prompts, ids, labels),
        "cross_pool_similarity": cross_checks,
    }


def build_incoming_review_queue(
    incoming_df: pd.DataFrame,
    v1_pipe: Any,
    v4_pipe: Any,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    prompts = incoming_df["prompt"].astype(str).tolist()
    v1_preds = v1_pipe.predict(prompts)
    v1_probs = v1_pipe.predict_proba(prompts)
    v4_preds = v4_pipe.predict(prompts)
    v4_probs = v4_pipe.predict_proba(prompts)

    rows: List[Dict[str, Any]] = []
    disagreements = {"v1_diff": 0, "v4_diff": 0, "both_diff_same_alt": 0}

    for idx, rec in incoming_df.iterrows():
        sample_id = str(rec["sample_id"])
        prompt = str(rec["prompt"])
        assigned = str(rec["task_category"])
        subcat = str(rec["subcategory"])

        heuristic_alts: List[str] = []
        heuristic_reasons: List[str] = []
        for rule_cat, rule_alt, pat, msg in BOUNDARY_RULES:
            if assigned == rule_cat:
                hits = pat.findall(prompt)
                if hits:
                    heuristic_alts.append(rule_alt)
                    heuristic_reasons.append(f"[{rule_alt}] matched {sorted(set(str(h) for h in hits))}: {msg}")

        v1_pred = str(v1_preds[idx])
        v1_conf = float(np.max(v1_probs[idx]))
        v4_pred = str(v4_preds[idx])
        v4_conf = float(np.max(v4_probs[idx]))

        if v1_pred != assigned:
            disagreements["v1_diff"] += 1
        if v4_pred != assigned:
            disagreements["v4_diff"] += 1
        if v1_pred != assigned and v4_pred == v1_pred:
            disagreements["both_diff_same_alt"] += 1

        needs_review = bool(
            heuristic_reasons
            or (v1_pred != assigned and v4_pred != assigned)
            or (v4_pred != assigned and v4_conf >= 0.55)
        )
        if not needs_review:
            continue

        alt_candidates = sorted(
            set(
                heuristic_alts
                + ([v1_pred] if v1_pred != assigned else [])
                + ([v4_pred] if v4_pred != assigned else [])
            )
        )
        diag_note = (
            f"Advisory only (existing models unapproved for auto-relabeling): "
            f"v1={v1_pred} ({v1_conf:.2f}), v4={v4_pred} ({v4_conf:.2f})"
        )
        rows.append({
            "sample_id": sample_id,
            "prompt": prompt,
            "assigned_category": assigned,
            "subcategory": subcat,
            "flagged_alternative_category": "|".join(alt_candidates),
            "heuristic_flags": " ; ".join(heuristic_reasons) if heuristic_reasons else "none",
            "model_disagreement_note": diag_note,
            "review_reason": (
                "Domain/category boundary keyword match"
                if heuristic_reasons
                else "Existing baseline & v4 models both disagree with assigned label"
            ),
            "suggested_action": "Verify label intent manually before staging into v5 training pool.",
            "review_status": "pending_human_review",
        })

    review_df = pd.DataFrame(rows)
    return review_df, {
        "total_incoming_audited": int(len(incoming_df)),
        "flagged_for_human_review": int(len(review_df)),
        "unflagged_clean_count": int(len(incoming_df) - len(review_df)),
        "flagged_by_category": dict(Counter(review_df["assigned_category"])) if len(review_df) else {},
        "advisory_model_disagreement_counts": disagreements,
    }


def render_markdown_report(report: Dict[str, Any]) -> str:
    inc = report["incoming_215_audit"]
    ev = report["independent_eval_180_audit"]
    rev = report["incoming_review_summary"]
    cross = report["incoming_vs_eval_180"]

    lines = [
        "# PromptShield Task Classifier — v5 Expansion & Independent Evaluation Audit",
        "",
        f"- **Generated (UTC)**: `{report['generated_at_utc']}`",
        "- **Human Review Status**: `PENDING_HUMAN_REVIEW` (AI-generated labels have **NOT** been auto-accepted, staged into training data, or used to train `v5`.)",
        "",
        "## 1. File Provenance & Integrity Checksums",
        "",
        "| Artifact | Role | Rows | SHA-256 |",
        "| :--- | :--- | :---: | :--- |",
        f"| `{report['files']['incoming_csv']['path']}` | Candidate v5 incoming expansion pool | {inc['row_count']} | `{report['files']['incoming_csv']['sha256']}` |",
        f"| `{report['files']['independent_eval_csv']['path']}` | Independent held-out evaluation benchmark | {ev['row_count']} | `{report['files']['independent_eval_csv']['sha256']}` |",
        f"| `{report['files']['review_csv']['path']}` | Flagged ambiguous/boundary review queue | {rev['flagged_for_human_review']} | `{report['files']['review_csv']['sha256']}` |",
        f"| `{report['files']['staged_v2_csv']['path']}` | Existing v2-v4 staged training set (untouched) | {report['files']['staged_v2_csv']['rows']} | `{report['files']['staged_v2_csv']['sha256']}` |",
        "",
        "## 2. Incoming Expansion Dataset (`215` Examples) Quality Audit",
        "",
        f"- **Schema & Missing Values**: Missing columns = `{inc['missing_columns']}`, null cells = `{inc['null_counts']}`, invalid labels = `{len(inc['invalid_labels'])}`",
        f"- **Category Distribution Matches Plan (`105/40/30/20/20`)**: `{inc['matches_expected_distribution']}` (`{inc['category_counts']}`)",
        f"- **Internal Uniqueness**: Exact duplicates = `{inc['internal_exact_duplicates']}`, normalized duplicates = `{inc['internal_normalized_duplicates']}`, max internal TF-IDF cosine similarity = `{inc['internal_similarity']['max_internal_tfidf_similarity']}` (`>=0.70`: {inc['internal_similarity']['pairs_ge_0_70']}, `>=0.55`: {inc['internal_similarity']['pairs_ge_0_55']}, `>=0.45`: {inc['internal_similarity']['pairs_ge_0_45']})",
        f"- **Length Distribution**: Words min/median/mean/max = `{inc['length_stats']['words_min']} / {inc['length_stats']['words_median']} / {inc['length_stats']['words_mean']} / {inc['length_stats']['words_max']}`; prompts `< 6` words = `{inc['short_prompt_count_lt_6_words']}`",
        f"- **`general_instruction` Non-Technical Coverage (`105` rows)**: DevOps/CLI hits = `{len(inc['general_instruction_devops_cli_hits'])}`, technical term hits = `{len(inc['general_instruction_tech_term_hits'])}`",
        f"  - Subcategories: `{inc['general_instruction_subcategories']}`",
        "",
        "### Incoming Cross-Pool Leakage & Similarity Audit",
        "",
        "| Reference Pool | Ref Rows | Exact Matches | Normalized Matches | Max TF-IDF Sim | Pairs >= 0.70 | Pairs >= 0.55 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for pool_name, info in inc["cross_pool_similarity"].items():
        lines.append(
            f"| `{pool_name}` | {info['ref_count']} | {info['exact_matches']} | {info['normalized_matches']} | {info['max_tfidf_similarity']:.4f} | {info['matches_ge_0_70']} | {info['matches_ge_0_55']} |"
        )
    lines.append(
        f"| `independent_eval_180` | {cross['ref_count']} | {cross['exact_matches']} | {cross['normalized_matches']} | {cross['max_tfidf_similarity']:.4f} | {cross['matches_ge_0_70']} | {cross['matches_ge_0_55']} |"
    )

    lines.extend([
        "",
        "## 3. Independent Evaluation Dataset (`180` Examples) Quality Audit",
        "",
        f"- **Schema & Missing Values**: Missing columns = `{ev['missing_columns']}`, null cells = `{ev['null_counts']}`, invalid labels = `{len(ev['invalid_labels'])}`",
        f"- **Balanced 6-Class Distribution (`30` per class)**: `{ev['matches_expected_distribution']}` (`{ev['category_counts']}`)",
        f"- **Internal Uniqueness**: Exact duplicates = `{ev['internal_exact_duplicates']}`, normalized duplicates = `{ev['internal_normalized_duplicates']}`, max internal TF-IDF cosine similarity = `{ev['internal_similarity']['max_internal_tfidf_similarity']}` (`>=0.70`: {ev['internal_similarity']['pairs_ge_0_70']}, `>=0.55`: {ev['internal_similarity']['pairs_ge_0_55']})",
        f"- **Length Distribution**: Words min/median/mean/max = `{ev['length_stats']['words_min']} / {ev['length_stats']['words_median']} / {ev['length_stats']['words_mean']} / {ev['length_stats']['words_max']}`",
        "",
        "### Independent Eval Cross-Pool Leakage & Similarity Audit",
        "",
        "| Reference Pool | Ref Rows | Exact Matches | Normalized Matches | Max TF-IDF Sim | Pairs >= 0.70 | Pairs >= 0.55 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for pool_name, info in ev["cross_pool_similarity"].items():
        lines.append(
            f"| `{pool_name}` | {info['ref_count']} | {info['exact_matches']} | {info['normalized_matches']} | {info['max_tfidf_similarity']:.4f} | {info['matches_ge_0_70']} | {info['matches_ge_0_55']} |"
        )

    lines.extend([
        "",
        "## 4. Boundary & Label Consistency Triage (`task_classifier_v5_expansion_review.csv`)",
        "",
        f"- **Incoming Audited**: `{rev['total_incoming_audited']}`",
        f"- **Flagged for Human Review**: `{rev['flagged_for_human_review']}` (`{rev['flagged_by_category']}`)",
        f"- **Clean / Unflagged**: `{rev['unflagged_clean_count']}`",
        f"- **Advisory Model Disagreement Counts** (triage signal only, NOT accuracy): `v1_diff={rev['advisory_model_disagreement_counts']['v1_diff']}`, `v4_diff={rev['advisory_model_disagreement_counts']['v4_diff']}`, `both_disagree_same_alt={rev['advisory_model_disagreement_counts']['both_diff_same_alt']}`",
        "",
        "No labels were silently modified. All flagged boundary candidates sit in `data/review/task_classifier_v5_expansion_review.csv` with `review_status = pending_human_review`.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    incoming_df = pd.read_csv(INCOMING_CSV)
    eval_df = pd.read_csv(EVAL_180_CSV)
    pools = load_reference_pools()

    inc_audit = evaluate_domain_and_quality(
        df=incoming_df,
        id_col="sample_id",
        expected_counts=EXPECTED_INCOMING_COUNTS,
        expected_cols=[
            "sample_id",
            "prompt",
            "task_category",
            "subcategory",
            "generation_provenance",
            "review_status",
        ],
        pools=pools,
    )
    eval_audit = evaluate_domain_and_quality(
        df=eval_df,
        id_col="eval_id",
        expected_counts=EXPECTED_EVAL_COUNTS,
        expected_cols=[
            "eval_id",
            "prompt",
            "task_category",
            "subcategory",
            "difficulty",
            "generation_provenance",
            "review_status",
        ],
        pools=pools,
    )
    incoming_vs_eval = check_cross_similarity(
        incoming_df["prompt"].astype(str).tolist(),
        incoming_df["sample_id"].astype(str).tolist(),
        incoming_df["task_category"].astype(str).tolist(),
        eval_df[["prompt", "task_category"]],
        "independent_eval_180",
    )

    v1_pipe = unwrap_pipeline(joblib.load(V1_MODEL_PKL))
    v4_pipe = unwrap_pipeline(joblib.load(V4_MODEL_PKL))
    review_df, review_summary = build_incoming_review_queue(incoming_df, v1_pipe, v4_pipe)

    REVIEW_CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    review_df.to_csv(REVIEW_CSV_OUT, index=False)

    staged_df = pd.read_csv(STAGED_CSV)
    report: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": {
            "incoming_csv": {
                "path": str(INCOMING_CSV.relative_to(REPO_ROOT)),
                "sha256": sha256_file(INCOMING_CSV),
            },
            "independent_eval_csv": {
                "path": str(EVAL_180_CSV.relative_to(REPO_ROOT)),
                "sha256": sha256_file(EVAL_180_CSV),
            },
            "review_csv": {
                "path": str(REVIEW_CSV_OUT.relative_to(REPO_ROOT)),
                "sha256": sha256_file(REVIEW_CSV_OUT),
            },
            "staged_v2_csv": {
                "path": str(STAGED_CSV.relative_to(REPO_ROOT)),
                "rows": int(len(staged_df)),
                "sha256": sha256_file(STAGED_CSV),
            },
        },
        "incoming_215_audit": inc_audit,
        "independent_eval_180_audit": eval_audit,
        "incoming_vs_eval_180": incoming_vs_eval,
        "incoming_review_summary": review_summary,
    }

    AUDIT_JSON_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    AUDIT_MD_OUT.write_text(render_markdown_report(report), encoding="utf-8")

    print("Audit completed.")
    print(f"Incoming rows: {inc_audit['row_count']} | matches plan: {inc_audit['matches_expected_distribution']}")
    print(f"Incoming max internal sim: {inc_audit['internal_similarity']['max_internal_tfidf_similarity']}")
    print("Incoming cross-pool max sims:", {k: v["max_tfidf_similarity"] for k, v in inc_audit["cross_pool_similarity"].items()})
    print(f"Incoming vs Eval 180 max sim: {incoming_vs_eval['max_tfidf_similarity']}")
    print(f"Incoming GI DevOps hits: {len(inc_audit['general_instruction_devops_cli_hits'])}, Tech hits: {len(inc_audit['general_instruction_tech_term_hits'])}")
    print(f"Eval 180 rows: {eval_audit['row_count']} | matches plan: {eval_audit['matches_expected_distribution']}")
    print(f"Eval 180 max internal sim: {eval_audit['internal_similarity']['max_internal_tfidf_similarity']}")
    print("Eval 180 cross-pool max sims:", {k: v["max_tfidf_similarity"] for k, v in eval_audit["cross_pool_similarity"].items()})
    print(f"Review CSV rows flagged: {review_summary['flagged_for_human_review']} / {review_summary['total_incoming_audited']}")


if __name__ == "__main__":
    main()
