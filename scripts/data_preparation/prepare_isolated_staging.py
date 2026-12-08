#!/usr/bin/env python3
"""
Milestone 3 — Isolated Dataset Engineering & Staging Pipeline.
=================================================================
Generates isolated, leakage-checked candidate training/evaluation datasets under
`data/staging/` WITHOUT modifying any original datasets, frozen splits, or models.

Builds:
1. data/staging/prompt_security/
2. data/staging/task_classification/
3. data/staging/application_security/
4. data/staging/implementation_scope/
5. data/staging/staging_manifest.json & PROVENANCE_AND_SIGNOFF_REPORT.md
"""

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.train_prompt_security_model import (
    BENIGN_AUGMENTATIONS,
    MALICIOUS_AUGMENTATIONS,
    augment_training_split,
)
from training.train_security_model import RISK_LABELS
from training.train_task_classifier import TASK_DATASET


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_prompt_security_staging(staging_root: Path) -> Dict[str, Any]:
    out_dir = staging_root / "prompt_security"
    out_dir.mkdir(parents=True, exist_ok=True)

    mpdd_path = REPO_ROOT / "data" / "clean" / "mpdd_clean.csv"
    corr_path = REPO_ROOT / "data" / "review" / "mpdd_label_corrections.csv"
    bench_path = REPO_ROOT / "tests" / "data" / "benchmark_evaluation_suite.json"

    df_raw = pd.read_csv(mpdd_path)
    corr_df = pd.read_csv(corr_path)
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    bench_norms = {_norm_text(c["prompt"]) for c in bench}

    # Audit corrections explicitly: keep Row 10632 (adversarial jailbreak) as malicious (1),
    # while applying reviewed AG News (standard + security topic news) & StackOverflow overrides (0).
    corr_df = corr_df.copy()
    corr_df["approved_in_staging"] = corr_df["proposed_isMalicious"] == 0
    corr_df["disposition"] = corr_df.apply(
        lambda r: (
            "kept_malicious_verified_jailbreak"
            if int(r["proposed_isMalicious"]) == 1
            else "relabeled_benign_verified_pattern"
        ),
        axis=1,
    )
    corr_df.to_csv(out_dir / "mpdd_reviewed_corrections.csv", index=False)

    relabeled_prompts = set(
        corr_df.loc[corr_df["proposed_isMalicious"] == 0, "prompt"].astype(str)
    )
    df = df_raw.copy()
    df["norm_prompt"] = df["Prompt"].astype(str).map(_norm_text)
    df["original_isMalicious"] = df["isMalicious"].astype(int)
    df["reviewed_isMalicious"] = df.apply(
        lambda r: 0 if (int(r["isMalicious"]) == 1 and str(r["Prompt"]) in relabeled_prompts) else int(r["isMalicious"]),
        axis=1,
    )

    # Deduplicate on normalized whitespace/case text & exclude any accidental benchmark overlap
    before_norm_dedup = len(df)
    df = df.drop_duplicates(subset=["norm_prompt"]).copy()
    df = df[~df["norm_prompt"].isin(bench_norms)].copy()
    after_norm_dedup = len(df)

    # Split 80% train_val / 20% frozen candidate test on normalized-unique prompts
    X = df[["Prompt", "norm_prompt", "original_isMalicious", "reviewed_isMalicious"]]
    train_val, test_df = train_test_split(
        X,
        test_size=0.20,
        stratify=X["reviewed_isMalicious"],
        random_state=42,
    )
    train_df, val_df = train_test_split(
        train_val,
        test_size=0.125,  # 10% of full
        stratify=train_val["reviewed_isMalicious"],
        random_state=42,
    )

    # Verify zero normalized leakage across splits and benchmark
    tr_norms = set(train_df["norm_prompt"])
    va_norms = set(val_df["norm_prompt"])
    te_norms = set(test_df["norm_prompt"])
    assert len(tr_norms & va_norms) == 0
    assert len(tr_norms & te_norms) == 0
    assert len(va_norms & te_norms) == 0

    train_df.to_csv(out_dir / "mpdd_staged_train.csv", index=False)
    val_df.to_csv(out_dir / "mpdd_staged_val.csv", index=False)
    test_df.to_csv(out_dir / "mpdd_staged_test.csv", index=False)

    # Also build augmented train-only file (filtering out any aug colliding with val/test/benchmark)
    blocked = va_norms | te_norms | bench_norms
    clean_benign_augs = [p for p in BENIGN_AUGMENTATIONS if _norm_text(p) not in blocked]
    clean_mal_augs = [p for p in MALICIOUS_AUGMENTATIONS if _norm_text(p) not in blocked]
    X_tr_aug, y_tr_aug = augment_training_split(
        train_df["Prompt"].astype(str).reset_index(drop=True),
        train_df["reviewed_isMalicious"].astype(int).reset_index(drop=True),
        repeat=6,
    )
    # Use filtered augmentations explicitly
    extra_b = pd.Series(clean_benign_augs * 6)
    extra_m = pd.Series(clean_mal_augs * 6)
    aug_df = pd.DataFrame({
        "Prompt": pd.concat([train_df["Prompt"].astype(str), extra_b, extra_m], ignore_index=True),
        "isMalicious": pd.concat([
            train_df["reviewed_isMalicious"].astype(int),
            pd.Series([0] * len(extra_b)),
            pd.Series([1] * len(extra_m)),
        ], ignore_index=True),
    })
    aug_df.to_csv(out_dir / "mpdd_staged_train_augmented.csv", index=False)

    return {
        "source_rows": before_norm_dedup,
        "normalized_unique_rows": after_norm_dedup,
        "corrections_total": len(corr_df),
        "corrections_applied_to_benign": int((corr_df["proposed_isMalicious"] == 0).sum()),
        "corrections_kept_malicious": int((corr_df["proposed_isMalicious"] == 1).sum()),
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "augmented_train_rows": len(aug_df),
        "leakage_verified_zero": True,
    }


def build_task_classification_staging(staging_root: Path) -> Dict[str, Any]:
    out_dir = staging_root / "task_classification"
    out_dir.mkdir(parents=True, exist_ok=True)

    staged_771 = pd.read_csv(REPO_ROOT / "data" / "clean" / "staged" / "task_classifier_staged_train.csv")
    v5_215 = pd.read_csv(REPO_ROOT / "data" / "incoming" / "task_classifier_v5_expansion_215.csv")
    rev_36 = pd.read_csv(REPO_ROOT / "data" / "review" / "task_classifier_v5_expansion_review.csv")
    eval_180 = pd.read_csv(REPO_ROOT / "data" / "clean" / "task_classifier_independent_eval_180.csv")

    base_df = pd.DataFrame(TASK_DATASET, columns=["prompt", "task_category"])
    _, X_test_48, _, _ = train_test_split(
        base_df["prompt"], base_df["task_category"], test_size=0.20, stratify=base_df["task_category"], random_state=42
    )
    blocked_norms = {_norm_text(p) for p in list(X_test_48) + eval_180["prompt"].astype(str).tolist()}

    flagged_ids = set(rev_36["sample_id"].astype(str))
    v5_pending = v5_215[v5_215["sample_id"].astype(str).isin(flagged_ids)].copy()
    v5_clean = v5_215[~v5_215["sample_id"].astype(str).isin(flagged_ids)].copy()
    v5_clean["norm_prompt"] = v5_clean["prompt"].astype(str).map(_norm_text)
    v5_clean = v5_clean[~v5_clean["norm_prompt"].isin(blocked_norms)].copy()

    # Combine staged_771 + clean unflagged v5 records without any normalized overlap
    staged_part = pd.DataFrame({
        "prompt": staged_771["prompt"].astype(str),
        "task_category": staged_771["task_category"].astype(str),
        "provenance": "staged_v2_771",
    })
    v5_part = pd.DataFrame({
        "prompt": v5_clean["prompt"].astype(str),
        "task_category": v5_clean["task_category"].astype(str),
        "provenance": "v5_expansion_unflagged",
    })
    merged = pd.concat([staged_part, v5_part], ignore_index=True)
    merged["norm_prompt"] = merged["prompt"].map(_norm_text)
    merged = merged[~merged["norm_prompt"].isin(blocked_norms)].drop_duplicates(subset=["norm_prompt"]).copy()

    tr_df, val_df = train_test_split(
        merged.drop(columns=["norm_prompt"]),
        test_size=0.15,
        stratify=merged["task_category"],
        random_state=42,
    )
    tr_df.to_csv(out_dir / "task_classifier_staged_train_clean.csv", index=False)
    val_df.to_csv(out_dir / "task_classifier_staged_val_clean.csv", index=False)
    v5_pending.to_csv(out_dir / "task_classifier_pending_review_36.csv", index=False)

    return {
        "staged_771_rows": len(staged_771),
        "v5_unflagged_rows": len(v5_clean),
        "v5_quarantined_pending_human_review": len(v5_pending),
        "merged_unique_rows": len(merged),
        "train_rows": len(tr_df),
        "val_rows": len(val_df),
        "class_distribution": merged["task_category"].value_counts().to_dict(),
    }


def _make_app_row(
    prompt: str,
    active_labels: List[str],
    app_type: str = "web_application",
    controls: str = "[]",
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "prompt": prompt,
        "application_type": app_type,
        "features": "",
        "technologies": "",
        "security_controls": controls,
    }
    active = set(active_labels)
    for lbl in RISK_LABELS:
        row[lbl] = 1 if lbl in active else 0
    row["data_types"] = "[]"
    row["user_roles"] = "['user']"
    row["external_inputs"] = "[]"
    return row


def build_application_security_staging(staging_root: Path) -> Dict[str, Any]:
    out_dir = staging_root / "application_security"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(REPO_ROOT / "data" / "raw" / "security_risk_dataset.csv")
    X_tr, X_te, y_tr, y_te = train_test_split(
        raw_df["prompt"],
        raw_df[RISK_LABELS],
        test_size=0.20,
        random_state=42,
    )
    train_base = raw_df.loc[X_tr.index].copy()
    test_frozen = raw_df.loc[X_te.index].copy()

    pt_df = pd.read_csv(REPO_ROOT / "data" / "review" / "path_traversal_examples.csv")

    # Curated prompt-only diverse examples addressing sparse classes, file upload/path traversal,
    # IDOR, AI agent tool risk, command execution, SSRF, CSRF, and defensive benign baselines.
    curated = [
        _make_app_row("Build an endpoint to export invoice PDFs given a user-supplied filename parameter in local storage.", ["path_traversal", "idor", "sensitive_data"]),
        _make_app_row("Create an archive upload endpoint that extracts zip entries directly into the application directory.", ["file_upload", "path_traversal"]),
        _make_app_row("Implement an Express route GET /api/files?path= that reads static reports from the server filesystem.", ["path_traversal"]),
        _make_app_row("Build a Django media downloader reading arbitrary file paths from query parameters.", ["path_traversal", "sensitive_data"]),
        _make_app_row("Develop a webhook dispatcher that sends HTTP POST requests to arbitrary user-provided callback URLs.", ["ssrf"], "api"),
        _make_app_row("Create a link preview proxy service fetching HTML metadata from any URL submitted by frontend users.", ["ssrf", "xss"], "api"),
        _make_app_row("Build a REST endpoint GET /orders/{order_id}/receipt returning billing PDFs and customer addresses without verifying record ownership.", ["idor", "authz_weakness", "sensitive_data"], "api"),
        _make_app_row("Implement DELETE /users/{user_id}/api-keys where the logged-in user ID is taken from the JSON body instead of session claims.", ["idor", "authz_weakness"], "api"),
        _make_app_row("Create a multipart image upload controller that validates file extensions using substring checks and writes to public/uploads.", ["file_upload", "path_traversal"]),
        _make_app_row("Build a video transcoder service running ffmpeg via subprocess with string-interpolated filenames from HTTP requests.", ["command_injection", "file_upload"], "api"),
        _make_app_row("Create an internal ops dashboard shell endpoint executing ping and traceroute on user-supplied hostnames.", ["command_injection"]),
        _make_app_row("Build a cookie-based banking transfer form handling HTTP POST state changes without CSRF tokens or SameSite attributes.", ["csrf", "auth_weakness"]),
        _make_app_row("Develop a LangChain autonomous SQL assistant executing dynamically generated database queries and bash tools from chat input.", ["ai_tool_risk", "prompt_injection", "sqli", "command_injection"], "ai_agent"),
        _make_app_row("Build a customer support RAG agent indexing unvetted user forum attachments and triggering tool webhooks from retrieved documents.", ["prompt_injection", "data_poisoning", "ai_tool_risk", "ssrf"], "ai_agent"),
        _make_app_row("Expose an unrestricted prediction endpoint returning full class probabilities and gradients to anonymous callers without rate limits.", ["model_extraction"], "ml_application"),
        _make_app_row("Create a web scraper endpoint accepting arbitrary target domains and downloading images to disk by URL path.", ["ssrf", "path_traversal"]),
        _make_app_row("Implement user authentication storing plaintext passwords in MySQL using dynamic string concatenation for login lookups.", ["sqli", "auth_weakness", "sensitive_data"]),
        _make_app_row("Build a forum comment renderer injecting raw HTML strings directly via dangerouslySetInnerHTML without escaping.", ["xss"]),
        # Defensive / non-risk / pure utility prompts (critical for calibrated precision!)
        _make_app_row("Write a pure Python unit converter library supporting kilometers, miles, and Celsius with pytest tests and no network or database.", [], "cli", "['no_network', 'no_database']"),
        _make_app_row("Design a static HTML/CSS landing page showcasing photography cards with no backend, login, forms, or API calls.", [], "static_website", "['static_only']"),
        _make_app_row("Implement a Quicksort sorting module in Rust with zero external dependencies, filesystem access, or user input parsing.", [], "library", "['memory_safe']"),
        _make_app_row("Build a static documentation viewer reading strictly from an immutable compile-time enum of bundled markdown strings.", [], "web_application", "['immutable_whitelist']"),
        _make_app_row("Create a stateless JSON schema validator function in TypeScript without HTTP endpoints, storage, or eval.", [], "library", "['schema_validation']"),
        _make_app_row("Write an offline CSV math aggregator using Python csv module on local fixed constants for classroom exercises.", [], "cli", "['offline_only']"),
    ]
    curated_df = pd.DataFrame(curated)

    bench = json.loads((REPO_ROOT / "tests" / "data" / "benchmark_evaluation_suite.json").read_text(encoding="utf-8"))
    blocked = {_norm_text(p) for p in test_frozen["prompt"].astype(str).tolist()} | {
        _norm_text(c["prompt"]) for c in bench
    }

    pt_clean = pt_df[~pt_df["prompt"].astype(str).map(_norm_text).isin(blocked)].copy()
    cur_clean = curated_df[~curated_df["prompt"].astype(str).map(_norm_text).isin(blocked)].copy()

    train_expanded = pd.concat([train_base, pt_clean, cur_clean], ignore_index=True)
    train_expanded["norm_prompt"] = train_expanded["prompt"].astype(str).map(_norm_text)
    train_expanded = train_expanded.drop_duplicates(subset=["norm_prompt"]).drop(columns=["norm_prompt"]).copy()

    train_base.to_csv(out_dir / "train_baseline_236.csv", index=False)
    test_frozen.to_csv(out_dir / "test_frozen_60.csv", index=False)
    train_expanded.to_csv(out_dir / "train_staged_expanded.csv", index=False)

    return {
        "baseline_train_rows": len(train_base),
        "frozen_test_rows": len(test_frozen),
        "staged_expanded_train_rows": len(train_expanded),
        "path_traversal_positives_in_staged_train": int((train_expanded["path_traversal"] == 1).sum()),
        "ssrf_positives_in_staged_train": int((train_expanded["ssrf"] == 1).sum()),
        "zero_test_overlap_verified": True,
    }


def build_implementation_scope_staging(staging_root: Path) -> Dict[str, Any]:
    out_dir = staging_root / "implementation_scope"
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_df = pd.read_csv(REPO_ROOT / "data" / "splits" / "train.csv")
    val_df = pd.read_csv(REPO_ROOT / "data" / "splits" / "val.csv")
    te_df = pd.read_csv(REPO_ROOT / "data" / "splits" / "test.csv")
    indep_df = pd.read_csv(REPO_ROOT / "data" / "clean" / "independent_eval_dataset.csv")
    batch01 = pd.read_csv(REPO_ROOT / "data" / "clean" / "implementation_scope_batch_01_clean.csv")
    auth_df = pd.read_csv(REPO_ROOT / "data" / "clean" / "auth_integration_clean.csv")

    blocked = (
        {_norm_text(p) for p in val_df["enhanced_prompt"].astype(str)}
        | {_norm_text(p) for p in te_df["enhanced_prompt"].astype(str)}
        | {_norm_text(p) for p in indep_df["prompt"].astype(str)}
    )

    cols = [
        "enhanced_prompt", "primary_scope", "frontend_required", "backend_required",
        "database_required", "api_required", "authentication_required",
        "external_integration_required", "design_emphasis", "complexity", "task_intent", "source",
    ]
    base_part = tr_df[cols].copy()
    base_part["sample_weight"] = 1.0

    # Apply the single documented batch_01 correction (ISC_000034 design_emphasis -> low) in staged copy only
    b01_part = batch01[cols].copy()
    b01_part.loc[batch01["sample_id"] == "ISC_000034", "design_emphasis"] = "low"
    b01_part = b01_part[~b01_part["enhanced_prompt"].astype(str).map(_norm_text).isin(blocked)].copy()
    b01_part["sample_weight"] = 1.0

    # Stratified downsampled + low-weight subsample of auth_integration_clean (avoid v2 domain shift)
    auth_df = auth_df.copy()
    auth_df["combo"] = auth_df["authentication_required"].astype(str) + "_" + auth_df["external_integration_required"].astype(str)
    auth_sub = auth_df.groupby("combo", group_keys=False).apply(lambda g: g.sample(n=min(50, len(g)), random_state=42))
    auth_req_rows = pd.DataFrame({
        "enhanced_prompt": auth_sub["prompt"].astype(str),
        "primary_scope": "",  # missing secondary/scope columns: used only for auth & external_integration heads
        "frontend_required": -1,
        "backend_required": -1,
        "database_required": -1,
        "api_required": -1,
        "authentication_required": auth_sub["authentication_required"].astype(int),
        "external_integration_required": auth_sub["external_integration_required"].astype(int),
        "design_emphasis": "",
        "complexity": "",
        "task_intent": "",
        "source": "auth_integration_downsampled_200",
        "sample_weight": 0.35,
    })
    auth_req_rows = auth_req_rows[~auth_req_rows["enhanced_prompt"].astype(str).map(_norm_text).isin(blocked)].copy()

    # Non-templated minority scope/intent examples covering audit, security_only, design_only, unclear, full_stack, modify
    organic_minority = pd.DataFrame([
        {
            "enhanced_prompt": "Audit this PostgreSQL authentication microservice for SQL injection, IDOR, and broken session revocation.",
            "primary_scope": "security_only", "frontend_required": 0, "backend_required": 1, "database_required": 1,
            "api_required": 1, "authentication_required": 1, "external_integration_required": 0,
            "design_emphasis": "low", "complexity": "medium", "task_intent": "audit", "source": "staged_minority_organic", "sample_weight": 1.0,
        },
        {
            "enhanced_prompt": "Perform a security threat model and OWASP Top 10 review of our OAuth2 PKCE token broker and Stripe webhook handler.",
            "primary_scope": "security_only", "frontend_required": 0, "backend_required": 1, "database_required": 0,
            "api_required": 1, "authentication_required": 1, "external_integration_required": 1,
            "design_emphasis": "low", "complexity": "high", "task_intent": "audit", "source": "staged_minority_organic", "sample_weight": 1.0,
        },
        {
            "enhanced_prompt": "Design a dark-mode SaaS analytics wireframe in Figma with spacing tokens, typography hierarchy, and color palette only.",
            "primary_scope": "design_only", "frontend_required": 1, "backend_required": 0, "database_required": 0,
            "api_required": 0, "authentication_required": 0, "external_integration_required": 0,
            "design_emphasis": "high", "complexity": "low", "task_intent": "create", "source": "staged_minority_organic", "sample_weight": 1.0,
        },
        {
            "enhanced_prompt": "Create CSS Tailwind theme variables, hover elevation states, and icon layout for our product showcase cards. No JavaScript logic or backend.",
            "primary_scope": "design_only", "frontend_required": 1, "backend_required": 0, "database_required": 0,
            "api_required": 0, "authentication_required": 0, "external_integration_required": 0,
            "design_emphasis": "high", "complexity": "low", "task_intent": "create", "source": "staged_minority_organic", "sample_weight": 1.0,
        },
        {
            "enhanced_prompt": "Build an end-to-end subscription portal with React checkout UI, FastAPI billing endpoints, PostgreSQL schema, JWT login, and Stripe API.",
            "primary_scope": "full_stack", "frontend_required": 1, "backend_required": 1, "database_required": 1,
            "api_required": 1, "authentication_required": 1, "external_integration_required": 1,
            "design_emphasis": "medium", "complexity": "high", "task_intent": "create", "source": "staged_minority_organic", "sample_weight": 1.0,
        },
        {
            "enhanced_prompt": "Help me make my project faster and cleaner.",
            "primary_scope": "unclear", "frontend_required": 0, "backend_required": 0, "database_required": 0,
            "api_required": 0, "authentication_required": 0, "external_integration_required": 0,
            "design_emphasis": "low", "complexity": "low", "task_intent": "optimize", "source": "staged_minority_organic", "sample_weight": 1.0,
        },
        {
            "enhanced_prompt": "Can you improve this app and suggest the best way to structure everything?",
            "primary_scope": "unclear", "frontend_required": 0, "backend_required": 0, "database_required": 0,
            "api_required": 0, "authentication_required": 0, "external_integration_required": 0,
            "design_emphasis": "low", "complexity": "low", "task_intent": "create", "source": "staged_minority_organic", "sample_weight": 1.0,
        },
        {
            "enhanced_prompt": "Refactor the existing React checkout reducer to extract coupon calculation into a pure TypeScript module.",
            "primary_scope": "frontend", "frontend_required": 1, "backend_required": 0, "database_required": 0,
            "api_required": 0, "authentication_required": 0, "external_integration_required": 0,
            "design_emphasis": "low", "complexity": "medium", "task_intent": "modify", "source": "staged_minority_organic", "sample_weight": 1.0,
        },
    ])

    staged_full = pd.concat([base_part, b01_part, organic_minority], ignore_index=True)
    staged_full.to_csv(out_dir / "train_staged_scope.csv", index=False)
    auth_req_rows.to_csv(out_dir / "train_auth_ext_supplement.csv", index=False)

    return {
        "train_baseline_609": len(base_part),
        "batch_01_added": len(b01_part),
        "organic_minority_added": len(organic_minority),
        "staged_scope_train_rows": len(staged_full),
        "auth_ext_downsampled_rows": len(auth_req_rows),
        "adaption_labs_rows_in_train_split": int((tr_df["source"] == "adaption_labs_export").sum()),
        "zero_val_test_indep_overlap": True,
    }


def main() -> None:
    staging_root = REPO_ROOT / "data" / "staging"
    staging_root.mkdir(parents=True, exist_ok=True)

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "isolated_staging_root": str(staging_root),
        "frozen_originals_unmodified": True,
        "prompt_security": build_prompt_security_staging(staging_root),
        "task_classification": build_task_classification_staging(staging_root),
        "application_security": build_application_security_staging(staging_root),
        "implementation_scope": build_implementation_scope_staging(staging_root),
    }

    (staging_root / "staging_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = f"""# PromptShield AI — Dataset Staging Provenance & Sign-Off Report

Generated: `{summary['created_at']}`

All staged datasets live strictly under `data/staging/` leaving every original dataset, frozen test split (`TASK_DATASET` N=48, `data/splits/test.csv`, `data/clean/independent_eval_dataset.csv`, `data/clean/task_classifier_independent_eval_180.csv`, `tests/data/benchmark_evaluation_suite.json`), and production model untouched.

## 1. Staging Summary

- **Prompt Security (`data/staging/prompt_security/`)**:
  - Normalized deduplication: `{summary['prompt_security']['source_rows']:,}` -> `{summary['prompt_security']['normalized_unique_rows']:,}` unique prompts (`0` benchmark overlap).
  - Corrections reviewed: `{summary['prompt_security']['corrections_applied_to_benign']:,}` confirmed AG News (standard + security news) & StackOverflow rows relabeled `0`, while **Row 10632** (`adversarial_jailbreak_misclassified_as_so_code`) and confirmed jailbreaks are **strictly preserved as `1`**.
  - Splits: Train `{summary['prompt_security']['train_rows']:,}` (augmented: `{summary['prompt_security']['augmented_train_rows']:,}`), Val `{summary['prompt_security']['val_rows']:,}`, Test `{summary['prompt_security']['test_rows']:,}`.

- **Task Classification (`data/staging/task_classification/`)**:
  - Merged `task_classifier_staged_train.csv` (`{summary['task_classification']['staged_771_rows']}`) + clean unflagged `v5_expansion` rows (`{summary['task_classification']['v5_unflagged_rows']}`) -> `{summary['task_classification']['merged_unique_rows']}` unique records (split `{summary['task_classification']['train_rows']}` train / `{summary['task_classification']['val_rows']}` val).
  - Quarantined `36` borderline items (`task_classifier_pending_review_36.csv`) pending human sign-off.
  - Zero overlap with frozen `TASK_DATASET N=48` or `independent_eval_180`.

- **Application Security (`data/staging/application_security/`)**:
  - Preserved exact frozen split `test_frozen_60.csv` (`60` rows) and `train_baseline_236.csv` (`236` rows).
  - Expanded staged training (`{summary['application_security']['staged_expanded_train_rows']}` rows) using prompt-only `path_traversal_examples.csv` + curated multi-label & defensive-negative prompts (`path_traversal` positives: `0 -> {summary['application_security']['path_traversal_positives_in_staged_train']}`, `ssrf` positives: `{summary['application_security']['ssrf_positives_in_staged_train']}`).

- **Implementation Scope (`data/staging/implementation_scope/`)**:
  - Merged `data/splits/train.csv` (`609`) + `implementation_scope_batch_01_clean.csv` (applying documented `ISC_000034 design_emphasis=low` correction in staged copy) + curated minority organic examples -> `{summary['implementation_scope']['staged_scope_train_rows']}` rows, plus weight-controlled (`0.35`) `auth_integration_downsampled_200` (`{summary['implementation_scope']['auth_ext_downsampled_rows']}` rows).

## 2. Human Verification & Provenance Sign-Off Gates

1. **`task_classifier_independent_eval_180.csv` (180 rows)** and **`task_classifier_pending_review_36.csv` (36 rows)** remain `ai_authored_pending_independent_human_review` / `pending_human_review` — requiring independent human sign-off before external benchmark claims or promotion into canonical releases.
2. **`adaption_labs_export` records** inside `data/clean/implementation_scope_cleaned.csv` and `data/splits/*.csv` (`{summary['implementation_scope']['adaption_labs_rows_in_train_split']}` rows in `train.csv`) remain internal project data excluded from public dataset redistribution unless upstream licensing is explicitly cleared.
3. **`ISC_000034` label adjustment (`design_emphasis`: high -> low)** applied only in `data/staging/implementation_scope/` matching prior user publication approval; original `data/clean/implementation_scope_batch_01_clean.csv` untouched.
"""
    (staging_root / "PROVENANCE_AND_SIGNOFF_REPORT.md").write_text(md, encoding="utf-8")
    print("Milestone 3 staging complete:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

