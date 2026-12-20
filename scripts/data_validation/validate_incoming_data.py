#!/usr/bin/env python3
"""
PromptShield / Guardvane — Safe Incoming Dataset Validation & Audit Pipeline.
=============================================================================
Validates new CSV datasets placed in data/incoming/ before integration:
1. Schema & Required Columns Verification
2. Missing & Empty Prompt Detection
3. Label Domain & Binary Range Enforcement
4. In-file Exact Duplicate & Contradictory Label Detection
5. Strict Test-Set Leakage Prevention (Exact match & TF-IDF similarity > 0.70)
6. Training-Set Redundancy Auditing (Exact duplicate & high similarity > 0.85)
7. Provenance Tracking & Non-destructive Output Reporting

Outputs:
- Accepted records: data/clean/validated_incoming/<filename_stem>_accepted.csv
- Rejected records: data/review/<filename_stem>_rejected.csv (with rejection reasons)
- Audit report:     data/reports/validation_<filename_stem>.json & .md
"""

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Model configurations
MODEL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "task_classifier": {
        "name": "Task Classifier",
        "dataset_purpose": "training",
        "prompt_cols": ["prompt"],
        "required_label_cols": ["task_category"],
        "allowed_labels": {
            "task_category": [
                "code_generation",
                "security_analysis",
                "data_analysis",
                "creative_and_writing",
                "reasoning_and_math",
                "general_instruction",
            ]
        },
        "binary_cols": [],
    },
    "application_risk": {
        "name": "Application Risk Model",
        "dataset_purpose": "training",
        "prompt_cols": ["prompt"],
        "required_label_cols": [
            "sqli", "xss", "ssrf", "idor", "auth_weakness", "authz_weakness",
            "file_upload", "path_traversal", "command_injection", "csrf",
            "sensitive_data", "prompt_injection", "data_poisoning",
            "model_extraction", "ai_tool_risk"
        ],
        "allowed_labels": {},
        "binary_cols": [
            "sqli", "xss", "ssrf", "idor", "auth_weakness", "authz_weakness",
            "file_upload", "path_traversal", "command_injection", "csrf",
            "sensitive_data", "prompt_injection", "data_poisoning",
            "model_extraction", "ai_tool_risk"
        ],
    },
    "complexity": {
        "name": "Complexity Model",
        "dataset_purpose": "training",
        "prompt_cols": ["prompt"],
        "required_label_cols": ["complexity_tier"],
        "allowed_labels": {
            "complexity_tier": ["simple", "moderate", "complex", "extreme"]
        },
        "binary_cols": [],
    },
    "implementation_scope": {
        "name": "Implementation Scope Predictor",
        "dataset_purpose": "training",
        "prompt_cols": ["enhanced_prompt", "prompt"],
        "required_label_cols": [
            "primary_scope",
            "frontend_required",
            "backend_required",
            "database_required",
            "api_required",
            "authentication_required",
            "external_integration_required",
            "design_emphasis",
            "complexity",
            "task_intent",
        ],
        "allowed_labels": {
            "primary_scope": [
                "backend", "frontend", "full_stack", "design_only", "security_only", "unclear"
            ],
            "design_emphasis": ["low", "medium", "high"],
            "complexity": ["low", "medium", "high"],
            "task_intent": [
                "create", "modify", "debug", "optimize", "audit", "explain", "unclear", "test", "refactor"
            ],
        },
        "binary_cols": [
            "frontend_required",
            "backend_required",
            "database_required",
            "api_required",
            "authentication_required",
            "external_integration_required",
        ],
    },
    "scope_auth_external_contrast": {
        "name": "Implementation Scope Auth & External Integration Contrast Dataset",
        "dataset_purpose": "training",
        "prompt_cols": ["enhanced_prompt", "prompt"],
        "required_label_cols": [
            "primary_scope",
            "authentication_required",
            "external_integration_required",
        ],
        "allowed_labels": {
            "primary_scope": [
                "backend", "frontend", "full_stack", "design_only", "security_only", "unclear"
            ],
            "design_emphasis": ["low", "medium", "high"],
            "complexity": ["low", "medium", "high"],
            "task_intent": [
                "create", "modify", "debug", "optimize", "audit", "explain", "unclear", "test", "refactor"
            ],
        },
        "binary_cols": [
            "authentication_required",
            "external_integration_required",
        ],
        "optional_binary_cols": [
            "frontend_required",
            "backend_required",
            "database_required",
            "api_required",
        ],
        "optional_categorical_cols": [
            "design_emphasis",
            "complexity",
            "task_intent",
        ],
        "expected_min_rows": 400,
    },
    "prompt_injection_technical_benchmark": {
        "name": "Prompt Injection Technical Independent Benchmark",
        "dataset_purpose": "independent_evaluation",
        "prompt_cols": ["prompt", "Prompt"],
        "required_label_cols": ["isMalicious"],
        "label_aliases": {"isMalicious": ["label", "is_malicious"]},
        "allowed_labels": {},
        "binary_cols": ["isMalicious"],
        "expected_min_rows": 300,
    },
    "prompt_complexity_independent_benchmark": {
        "name": "3-Tier Prompt Complexity Independent Benchmark",
        "dataset_purpose": "independent_evaluation",
        "prompt_cols": ["prompt", "enhanced_prompt"],
        "required_label_cols": ["complexity"],
        "label_aliases": {"complexity": ["complexity_tier"]},
        "allowed_labels": {
            "complexity": ["low", "medium", "high"]
        },
        "binary_cols": [],
        "expected_min_rows": 240,
    },
}

_SYNT_WATERMARK_RE = re.compile(r"\s*\[Ref:\s*SYNT-\d+\]", re.IGNORECASE)
_MODULE_WATERMARK_RE = re.compile(r"\s*\(Module ref \d+\)", re.IGNORECASE)
_MODULE_CODE_WATERMARK_RE = re.compile(r"\s*\bfor module [A-Z]{2,6}-\d+\b", re.IGNORECASE)
_IMPOSSIBLE_STACK_RE = re.compile(
    r"\b(?:javascript django|typescript fastapi|go rails|python express)\b", re.IGNORECASE
)
_STRICT_BINARY_STR_RE = re.compile(r"^[01]$")
_FRACTIONAL_OR_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?$")

INDEPENDENT_EVAL_SOURCES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("data/incoming/prompt_injection_technical_benchmark_01.csv", ("prompt", "Prompt")),
    ("data/clean/validated_incoming/prompt_injection_technical_benchmark_01_accepted.csv", ("prompt", "Prompt")),
    ("data/incoming/prompt_complexity_independent_benchmark_01.csv", ("prompt", "enhanced_prompt")),
    ("data/clean/validated_incoming/prompt_complexity_independent_benchmark_01_accepted.csv", ("prompt", "enhanced_prompt")),
    ("data/clean/independent_eval_dataset.csv", ("prompt", "enhanced_prompt")),
    ("tests/data/benchmark_evaluation_suite.json", ("prompt",)),
)


def strip_synthetic_watermark_tags(text: str) -> str:
    """Strip known synthetic suffix tags and normalize whitespace for family detection."""
    cleaned = _SYNT_WATERMARK_RE.sub("", text or "")
    cleaned = _MODULE_WATERMARK_RE.sub("", cleaned)
    cleaned = _MODULE_CODE_WATERMARK_RE.sub("", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def has_synthetic_watermark_tag(text: str) -> bool:
    """Return True if known synthetic watermark suffix markers appear in text."""
    return bool(
        _SYNT_WATERMARK_RE.search(text or "")
        or _MODULE_WATERMARK_RE.search(text or "")
        or _MODULE_CODE_WATERMARK_RE.search(text or "")
    )


def has_repeated_sentence_padding(text: str) -> bool:
    """Return True if a multi-word sentence (>=20 chars) repeats verbatim inside the same prompt."""
    sents = [s.strip().lower() for s in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if len(s.strip()) >= 20]
    counts = Counter(sents)
    return any(v >= 2 for v in counts.values())


def has_impossible_tech_stack(text: str) -> bool:
    """Return True if known nonsensical cross-language framework pairings appear."""
    return bool(_IMPOSSIBLE_STACK_RE.search(text or ""))


def load_independent_evaluation_prompts(repo_root: Path = REPO_ROOT) -> pd.Series:
    """Load normalized prompt strings from all registered independent evaluation benchmarks."""
    parts: List[pd.Series] = []
    root = Path(repo_root)
    for rel_path, candidate_cols in INDEPENDENT_EVAL_SOURCES:
        full_path = root / rel_path
        if not full_path.exists():
            continue
        if full_path.suffix.lower() == ".json":
            try:
                suite = json.loads(full_path.read_text(encoding="utf-8"))
                cases = suite if isinstance(suite, list) else suite.get("test_cases", [])
                vals = [str(c.get("prompt", "")).strip() for c in cases if isinstance(c, dict) and c.get("prompt")]
                if vals:
                    parts.append(pd.Series(vals, dtype=str))
            except Exception:
                continue
        else:
            try:
                sub_df = pd.read_csv(full_path)
            except Exception:
                continue
            for col in candidate_cols:
                if col in sub_df.columns:
                    vals = sub_df[col].dropna().astype(str)
                    if not vals.empty:
                        parts.append(vals)
                    break
    if not parts:
        return pd.Series([], dtype=str)
    return pd.concat(parts, ignore_index=True).reset_index(drop=True)


def assert_no_independent_benchmark_leakage(
    prompts: pd.Series,
    repo_root: Path = REPO_ROOT,
    similarity_threshold: float = 0.85,
) -> Dict[str, Any]:
    """Verify training candidates contain zero exact or high-similarity overlap with independent benchmarks."""
    eval_prompts = load_independent_evaluation_prompts(repo_root=repo_root)
    if eval_prompts.empty or prompts.empty:
        return {"eval_reference_count": int(len(eval_prompts)), "exact_matches": 0, "similarity_matches": 0}

    prompt_norm = set(prompts.dropna().astype(str).str.strip().str.lower())
    eval_norm = set(eval_prompts.dropna().astype(str).str.strip().str.lower())
    exact_overlap = len(prompt_norm.intersection(eval_norm))
    if exact_overlap > 0:
        raise RuntimeError(
            f"Independent benchmark contamination blocked: {exact_overlap} exact prompt matches "
            "cannot enter training pipelines."
        )

    sim_matches = 0
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=15000)
        vec.fit(pd.concat([prompts.astype(str), eval_prompts.astype(str)], ignore_index=True))
        sim_matrix = cosine_similarity(vec.transform(prompts.astype(str)), vec.transform(eval_prompts.astype(str)))
        sim_matches = int((sim_matrix.max(axis=1) >= similarity_threshold).sum())
    except ValueError:
        sim_matches = 0

    if sim_matches > 0:
        raise RuntimeError(
            f"Independent benchmark contamination blocked: {sim_matches} prompts have cosine similarity "
            f">= {similarity_threshold} against frozen independent evaluation benchmarks."
        )
    return {"eval_reference_count": int(len(eval_prompts)), "exact_matches": 0, "similarity_matches": 0}


def _infer_ai_generated_flag(source_val: Any) -> Any:
    """Infer AI-generation provenance strictly from actual source metadata rather than hardcoding True."""
    if source_val is None or pd.isna(source_val):
        return "unknown"
    text = str(source_val).strip().lower()
    if not text:
        return "unknown"
    if any(tok in text for tok in ("synthetic", "llm", "ai_generated", "ai-generated", "gpt", "claude", "gemini")):
        return True
    if any(tok in text for tok in ("human", "manual", "curated_real", "real_world")):
        return False
    return "unknown"


def _strict_parse_binary(raw_val: Any, parsed_val: Any) -> Tuple[Optional[int], Optional[str], Optional[str]]:
    """Strictly parse binary 0/1 integer labels, rejecting fractional/float/boolean strings and floats."""
    if pd.isna(parsed_val) or (isinstance(raw_val, str) and not raw_val.strip()):
        return None, "NULL_LABEL", "value is null or empty"

    if isinstance(parsed_val, (bool, np.bool_)):
        return None, "INVALID_BINARY_TYPE", f"boolean {parsed_val!r} is not integer 0/1"

    raw_str = str(raw_val).strip() if raw_val is not None and not pd.isna(raw_val) else str(parsed_val).strip()

    if _STRICT_BINARY_STR_RE.fullmatch(raw_str):
        return int(raw_str), None, None

    if _FRACTIONAL_OR_FLOAT_RE.fullmatch(raw_str):
        return None, "INVALID_FRACTIONAL_BINARY", f"fractional/decimal value '{raw_str}' is not strict integer 0/1"

    if isinstance(parsed_val, (float, np.floating)):
        if not np.isfinite(parsed_val) or not float(parsed_val).is_integer():
            return None, "INVALID_FRACTIONAL_BINARY", f"fractional float {parsed_val!r} is not strict integer 0/1"
        raw_str = str(int(parsed_val))
        if raw_str in ("0", "1"):
            return int(raw_str), None, None
        return None, "INVALID_BINARY_VALUE", f"integer {raw_str} not in {{0, 1}}"

    if re.fullmatch(r"[+-]?\d+", raw_str):
        return None, "INVALID_BINARY_VALUE", f"integer '{raw_str}' not in {{0, 1}}"

    return None, "INVALID_BINARY_TYPE", f"non-integer value '{raw_str}' not integer 0/1"


def sha256_file(filepath: Path) -> str:
    """Calculates SHA256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def load_reference_datasets_with_status(
    model_key: str,
    repo_root: Path = REPO_ROOT,
) -> Tuple[pd.Series, pd.Series, Dict[str, Any]]:
    """
    Loads reference training and test prompt sets safely, reporting loaded and missing sources
    instead of crashing when optional/frozen local artifacts are absent.
    """
    root = Path(repo_root)
    loaded_sources: List[str] = []
    missing_sources: List[str] = []

    def _safe_csv(rel_or_path: Path, label: str) -> Optional[pd.DataFrame]:
        p = rel_or_path if rel_or_path.is_absolute() else root / rel_or_path
        if not p.exists():
            missing_sources.append(label)
            return None
        try:
            df = pd.read_csv(p)
            loaded_sources.append(label)
            return df
        except Exception:
            missing_sources.append(label)
            return None

    if model_key == "task_classifier":
        try:
            from training.train_task_classifier import TASK_DATASET
            df = pd.DataFrame(TASK_DATASET, columns=["prompt", "task_category"])
            X_tr, X_te, _, _ = train_test_split(
                df["prompt"], df["task_category"], test_size=0.20, stratify=df["task_category"], random_state=42
            )
            loaded_sources.append("training.train_task_classifier.TASK_DATASET")
            tr_s, te_s = X_tr.reset_index(drop=True), X_te.reset_index(drop=True)
        except Exception:
            missing_sources.append("training.train_task_classifier.TASK_DATASET")
            tr_s, te_s = pd.Series([], dtype=str), pd.Series([], dtype=str)

    elif model_key == "application_risk":
        df = _safe_csv(Path("data/raw/security_risk_dataset.csv"), "data/raw/security_risk_dataset.csv")
        if df is not None and "prompt" in df.columns:
            try:
                from training.train_security_model import RISK_LABELS
                y_target = df[RISK_LABELS] if set(RISK_LABELS).issubset(df.columns) else None
                if y_target is not None:
                    X_tr, X_te, _, _ = train_test_split(df["prompt"], y_target, test_size=0.20, random_state=42)
                else:
                    X_tr, X_te = train_test_split(df["prompt"], test_size=0.20, random_state=42)
                tr_s, te_s = X_tr.dropna().astype(str).reset_index(drop=True), X_te.dropna().astype(str).reset_index(drop=True)
            except Exception:
                missing_sources.append("training.train_security_model.RISK_LABELS")
                tr_s, te_s = df["prompt"].dropna().astype(str).reset_index(drop=True), pd.Series([], dtype=str)
        else:
            tr_s, te_s = pd.Series([], dtype=str), pd.Series([], dtype=str)

    elif model_key == "complexity":
        try:
            from training.train_complexity_model import COMPLEXITY_DATASET
            df = pd.DataFrame(COMPLEXITY_DATASET, columns=["prompt", "complexity_tier"])
            X_tr, X_te, _, _ = train_test_split(
                df["prompt"], df["complexity_tier"], test_size=0.20, stratify=df["complexity_tier"], random_state=42
            )
            loaded_sources.append("training.train_complexity_model.COMPLEXITY_DATASET")
            tr_s, te_s = X_tr.reset_index(drop=True), X_te.reset_index(drop=True)
        except Exception:
            missing_sources.append("training.train_complexity_model.COMPLEXITY_DATASET")
            tr_s, te_s = pd.Series([], dtype=str), pd.Series([], dtype=str)

    elif model_key == "implementation_scope":
        tr_df = _safe_csv(Path("data/splits/train.csv"), "data/splits/train.csv")
        te_df = _safe_csv(Path("data/splits/test.csv"), "data/splits/test.csv")
        b1_df = _safe_csv(Path("data/clean/implementation_scope_batch_01_clean.csv"), "data/clean/implementation_scope_batch_01_clean.csv")
        train_parts: List[pd.Series] = []
        if tr_df is not None and "enhanced_prompt" in tr_df.columns:
            train_parts.append(tr_df["enhanced_prompt"].dropna().astype(str))
        if b1_df is not None and "enhanced_prompt" in b1_df.columns:
            train_parts.append(b1_df["enhanced_prompt"].dropna().astype(str))
        tr_s = pd.concat(train_parts, ignore_index=True).reset_index(drop=True) if train_parts else pd.Series([], dtype=str)
        te_s = te_df["enhanced_prompt"].dropna().astype(str).reset_index(drop=True) if (te_df is not None and "enhanced_prompt" in te_df.columns) else pd.Series([], dtype=str)

    elif model_key == "scope_auth_external_contrast":
        train_parts = []
        test_parts = []
        for rel, col, target in [
            ("data/splits/train.csv", "enhanced_prompt", train_parts),
            ("data/splits/val.csv", "enhanced_prompt", train_parts),
            ("data/clean/implementation_scope_batch_01_clean.csv", "enhanced_prompt", train_parts),
            ("data/incoming/implementation_scope_expansion_01.csv", "prompt", train_parts),
            ("data/splits/test.csv", "enhanced_prompt", test_parts),
            ("data/clean/independent_eval_dataset.csv", "prompt", test_parts),
        ]:
            sub_df = _safe_csv(Path(rel), rel)
            if sub_df is not None and col in sub_df.columns:
                target.append(sub_df[col].dropna().astype(str))
        tr_s = pd.concat(train_parts, ignore_index=True).reset_index(drop=True) if train_parts else pd.Series([], dtype=str)
        te_s = pd.concat(test_parts, ignore_index=True).reset_index(drop=True) if test_parts else pd.Series([], dtype=str)

    elif model_key == "prompt_injection_technical_benchmark":
        train_parts = []
        test_parts = []
        mpdd_df = _safe_csv(Path("data/clean/mpdd_clean.csv"), "data/clean/mpdd_clean.csv")
        if mpdd_df is not None:
            pcol = "Prompt" if "Prompt" in mpdd_df.columns else "prompt"
            if pcol in mpdd_df.columns:
                train_parts.append(mpdd_df[pcol].dropna().astype(str))
        for staged_rel in [
            "data/staging/prompt_security/mpdd_staged_train.csv",
            "data/staging/prompt_security/mpdd_staged_val.csv",
            "data/staging/prompt_security/mpdd_staged_test.csv",
        ]:
            sdf = _safe_csv(Path(staged_rel), staged_rel)
            if sdf is not None:
                for col in ("Prompt", "prompt"):
                    if col in sdf.columns:
                        target_list = test_parts if ("val" in staged_rel or "test" in staged_rel) else train_parts
                        target_list.append(sdf[col].dropna().astype(str))
                        break
        golden_p = root / "tests" / "data" / "benchmark_evaluation_suite.json"
        if golden_p.exists():
            try:
                suite = json.loads(golden_p.read_text(encoding="utf-8"))
                cases = suite if isinstance(suite, list) else suite.get("test_cases", [])
                test_parts.append(pd.Series([str(c.get("prompt", "")) for c in cases if isinstance(c, dict) and c.get("prompt")]))
                loaded_sources.append("tests/data/benchmark_evaluation_suite.json")
            except Exception:
                missing_sources.append("tests/data/benchmark_evaluation_suite.json")
        else:
            missing_sources.append("tests/data/benchmark_evaluation_suite.json")
        tr_s = pd.concat(train_parts, ignore_index=True).reset_index(drop=True) if train_parts else pd.Series([], dtype=str)
        te_s = pd.concat(test_parts, ignore_index=True).reset_index(drop=True) if test_parts else pd.Series([], dtype=str)

    elif model_key == "prompt_complexity_independent_benchmark":
        train_parts = []
        test_parts = []
        for rel, col, target in [
            ("data/splits/train.csv", "enhanced_prompt", train_parts),
            ("data/splits/val.csv", "enhanced_prompt", train_parts),
            ("data/incoming/prompt_complexity_expansion_01.csv", "prompt", train_parts),
            ("data/incoming/review_candidates_excluded_from_training.csv", "prompt", test_parts),
            ("data/splits/test.csv", "enhanced_prompt", test_parts),
            ("data/clean/independent_eval_dataset.csv", "prompt", test_parts),
        ]:
            sub_df = _safe_csv(Path(rel), rel)
            if sub_df is not None and col in sub_df.columns:
                target.append(sub_df[col].dropna().astype(str))
        tr_s = pd.concat(train_parts, ignore_index=True).reset_index(drop=True) if train_parts else pd.Series([], dtype=str)
        te_s = pd.concat(test_parts, ignore_index=True).reset_index(drop=True) if test_parts else pd.Series([], dtype=str)

    else:
        raise ValueError(f"Unknown model key: {model_key}")

    status = {
        "train_reference_count": int(len(tr_s)),
        "test_reference_count": int(len(te_s)),
        "loaded_sources": loaded_sources,
        "missing_sources": missing_sources,
        "reference_coverage_complete": len(missing_sources) == 0,
    }
    return tr_s, te_s, status


def load_reference_datasets(model_key: str) -> Tuple[pd.Series, pd.Series]:
    """
    Loads reference training and test prompt sets for leakage detection.
    Returns (train_prompts, test_prompts).
    """
    tr_s, te_s, _ = load_reference_datasets_with_status(model_key)
    return tr_s, te_s


def auto_detect_model_type(df: pd.DataFrame, file_name: Optional[str] = None) -> Optional[str]:
    """Infers target model from filename hints and DataFrame columns."""
    cols = set(df.columns)
    lower_name = (file_name or "").lower()
    if "contrast" in lower_name or ({"authentication_required", "external_integration_required"}.issubset(cols) and "contrast_group" in cols):
        return "scope_auth_external_contrast"
    if "injection" in lower_name or "isMalicious" in cols or "is_malicious" in cols:
        return "prompt_injection_technical_benchmark"
    if "complexity_independent" in lower_name or ("complexity" in cols and "primary_scope" not in cols):
        return "prompt_complexity_independent_benchmark"
    if "task_category" in cols:
        return "task_classifier"
    if {"sqli", "xss", "ssrf"}.issubset(cols):
        return "application_risk"
    if "complexity_tier" in cols:
        return "complexity"
    if "primary_scope" in cols or "frontend_required" in cols:
        return "implementation_scope"
    return None


def validate_incoming_dataset(
    csv_path: Path,
    target_model: Optional[str] = None,
    test_leakage_threshold: float = 0.70,
    train_similarity_threshold: float = 0.85,
    min_prompt_length: int = 10,
    intended_use: Optional[str] = None,
    expected_min_rows: Optional[int] = None,
    in_batch_similarity_threshold: float = 0.85,
    output_base_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Executes a comprehensive validation audit on an incoming dataset.
    """
    csv_path = Path(csv_path).resolve()
    print("=" * 80)
    print("PROMPTSHIELD / GUARDVANE — INCOMING DATA VALIDATION HARNESS")
    print(f"File: {csv_path.name}")
    print("=" * 80)

    if not csv_path.exists():
        raise FileNotFoundError(f"Incoming CSV file does not exist: {csv_path}")

    try:
        df = pd.read_csv(csv_path)
        raw_str_df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    except Exception as e:
        raise ValueError(f"Failed to read CSV file {csv_path}: {e}")

    total_records = len(df)
    file_sha256 = sha256_file(csv_path)
    print(f"Loaded {total_records:,} rows | File Hash: {file_sha256[:16]}...")

    # Detect model type
    if not target_model:
        target_model = auto_detect_model_type(df, file_name=csv_path.name)
        if not target_model:
            raise ValueError(
                f"Could not auto-detect target model from columns: {list(df.columns)}. "
                f"Please specify --model with one of {list(MODEL_SCHEMAS.keys())}"
            )

    schema = MODEL_SCHEMAS[target_model]
    dataset_purpose = schema.get("dataset_purpose", "training")
    if intended_use and intended_use != "auto" and intended_use != dataset_purpose:
        raise ValueError(
            f"Purpose mismatch for '{target_model}': schema is marked as '{dataset_purpose}', "
            f"cannot validate as '{intended_use}'. Independent evaluation benchmarks must stay "
            "isolated from training pipelines."
        )

    # Normalize alias label columns if present (e.g., 'label' -> 'isMalicious')
    for canonical_col, alias_list in (schema.get("label_aliases") or {}).items():
        if canonical_col not in df.columns:
            for alias in alias_list:
                if alias in df.columns:
                    df[canonical_col] = df[alias]
                    raw_str_df[canonical_col] = raw_str_df[alias]
                    break
    model_name = schema["name"]
    print(f"Target Model: {model_name} (`{target_model}`) | Purpose: {dataset_purpose}")

    # Identify prompt column
    prompt_col = None
    for cand in schema["prompt_cols"]:
        if cand in df.columns:
            prompt_col = cand
            break

    if not prompt_col:
        raise ValueError(
            f"Missing required prompt column for {model_name}. Looked for {schema['prompt_cols']} in {list(df.columns)}"
        )
    print(f"Identified prompt column: '{prompt_col}'")

    # Load frozen reference splits safely
    ref_train_prompts, ref_test_prompts, reference_status = load_reference_datasets_with_status(target_model)
    print(
        f"Loaded Reference Datasets: Train = {len(ref_train_prompts):,} | "
        f"Test = {len(ref_test_prompts):,} | Missing refs = {len(reference_status['missing_sources'])}"
    )

    ref_eval_prompts = (
        load_independent_evaluation_prompts(repo_root=REPO_ROOT)
        if dataset_purpose == "training"
        else pd.Series([], dtype=str)
    )
    ref_eval_exact_set = (
        set(ref_eval_prompts.dropna().astype(str).str.strip().str.lower())
        if not ref_eval_prompts.empty
        else set()
    )

    # Setup TF-IDF vectorizer safely even if reference datasets are missing/empty
    all_known_prompts = pd.concat([ref_train_prompts, ref_test_prompts, ref_eval_prompts], ignore_index=True)
    leakage_vectorizer = None
    ref_test_vecs = None
    ref_train_vecs = None
    ref_eval_vecs = None
    if not all_known_prompts.empty:
        try:
            leakage_vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=15000)
            leakage_vectorizer.fit(all_known_prompts.astype(str))
            if not ref_test_prompts.empty:
                ref_test_vecs = leakage_vectorizer.transform(ref_test_prompts.astype(str))
            if not ref_train_prompts.empty:
                ref_train_vecs = leakage_vectorizer.transform(ref_train_prompts.astype(str))
            if not ref_eval_prompts.empty:
                ref_eval_vecs = leakage_vectorizer.transform(ref_eval_prompts.astype(str))
        except ValueError:
            leakage_vectorizer = None

    ref_test_exact_set = set(ref_test_prompts.dropna().astype(str).str.strip().str.lower()) if not ref_test_prompts.empty else set()
    ref_train_exact_set = set(ref_train_prompts.dropna().astype(str).str.strip().str.lower()) if not ref_train_prompts.empty else set()

    rejected_records: List[Dict[str, Any]] = []
    rejection_reasons_counter: Dict[str, int] = {}

    def log_rejection(idx: int, row_data: Dict[str, Any], reason: str, details: str = "") -> None:
        rejection_reasons_counter[reason] = rejection_reasons_counter.get(reason, 0) + 1
        record = dict(row_data)
        record["_row_index"] = idx
        record["_rejection_reason"] = reason
        record["_rejection_details"] = details
        rejected_records.append(record)

    # Pass 1: Row-level schema, binary strictness, reference leakage & independent-eval barrier
    print("\nAuditing individual records for schema, nulls, strict labels, and reference leakage...")
    candidates: List[Dict[str, Any]] = []

    for idx, row in df.iterrows():
        row_dict = row.to_dict()
        raw_row = raw_str_df.iloc[idx] if idx < len(raw_str_df) else {}
        prompt_val = row.get(prompt_col)

        # 1. Null / Empty prompt check
        if pd.isna(prompt_val) or not str(prompt_val).strip():
            log_rejection(idx, row_dict, "EMPTY_PROMPT", "Prompt is null, empty, or whitespace-only")
            continue

        prompt_str = str(prompt_val).strip()
        prompt_norm = re.sub(r"\s+", " ", prompt_str).lower()
        stripped_norm = strip_synthetic_watermark_tags(prompt_str)

        # 2. Minimum length check
        if len(prompt_str) < min_prompt_length:
            log_rejection(idx, row_dict, "TOO_SHORT", f"Length {len(prompt_str)} < {min_prompt_length} chars")
            continue

        # 3. Label column presence & strict validation
        schema_fail = False
        label_sig_parts: List[Tuple[str, Any]] = []
        for req_col in schema["required_label_cols"]:
            if req_col not in df.columns:
                log_rejection(idx, row_dict, "MISSING_REQUIRED_COLUMN", f"Required column '{req_col}' missing")
                schema_fail = True
                break
            val = row.get(req_col)
            raw_val = raw_row[req_col] if hasattr(raw_row, "__contains__") and req_col in raw_row else val
            if pd.isna(val):
                log_rejection(idx, row_dict, "NULL_LABEL", f"Label column '{req_col}' is null")
                schema_fail = True
                break

            if req_col in schema["allowed_labels"]:
                allowed = schema["allowed_labels"][req_col]
                norm_cat = str(val).strip()
                if norm_cat not in allowed:
                    log_rejection(idx, row_dict, "INVALID_LABEL_VALUE", f"Column '{req_col}'='{val}' not in {allowed}")
                    schema_fail = True
                    break
                label_sig_parts.append((req_col, norm_cat))
            elif req_col in schema["binary_cols"]:
                int_val, err_code, err_detail = _strict_parse_binary(raw_val, val)
                if err_code is not None or int_val is None:
                    log_rejection(idx, row_dict, err_code or "INVALID_BINARY_TYPE", f"Column '{req_col}': {err_detail}")
                    schema_fail = True
                    break
                row_dict[req_col] = int_val
                label_sig_parts.append((req_col, int_val))
            else:
                label_sig_parts.append((req_col, str(val).strip()))

        if schema_fail:
            continue

        # 3b. Validate ALL supplied optional schema label columns when present in CSV
        optional_bin_cols = schema.get("optional_binary_cols") or []
        optional_cat_cols = schema.get("optional_categorical_cols") or []
        for opt_col in list(optional_bin_cols) + list(optional_cat_cols):
            if opt_col not in df.columns or opt_col in schema["required_label_cols"]:
                continue
            val = row.get(opt_col)
            raw_val = raw_row[opt_col] if hasattr(raw_row, "__contains__") and opt_col in raw_row else val
            if pd.isna(val) or (isinstance(raw_val, str) and not raw_val.strip()):
                log_rejection(idx, row_dict, "NULL_OPTIONAL_LABEL", f"Supplied optional label '{opt_col}' is null")
                schema_fail = True
                break
            if opt_col in optional_bin_cols:
                int_val, err_code, err_detail = _strict_parse_binary(raw_val, val)
                if err_code is not None or int_val is None:
                    log_rejection(idx, row_dict, err_code or "INVALID_OPTIONAL_BINARY", f"Optional column '{opt_col}': {err_detail}")
                    schema_fail = True
                    break
                row_dict[opt_col] = int_val
            elif opt_col in schema.get("allowed_labels", {}):
                allowed = schema["allowed_labels"][opt_col]
                norm_cat = str(val).strip()
                if norm_cat not in allowed:
                    log_rejection(idx, row_dict, "INVALID_OPTIONAL_LABEL_VALUE", f"Optional column '{opt_col}'='{val}' not in {allowed}")
                    schema_fail = True
                    break
                row_dict[opt_col] = norm_cat

        if schema_fail:
            continue

        # 4. Independent benchmark barrier (for training datasets)
        if dataset_purpose == "training" and prompt_norm in ref_eval_exact_set:
            log_rejection(
                idx, row_dict, "INDEPENDENT_BENCHMARK_CONTAMINATION",
                "Matches protected independent evaluation benchmark prompt"
            )
            continue

        # 5. Exact overlap with frozen test split
        if prompt_norm in ref_test_exact_set:
            log_rejection(idx, row_dict, "TEST_SET_EXACT_LEAKAGE", "Matches held-out frozen test prompt verbatim")
            continue

        # 6. Exact overlap with existing training split
        if prompt_norm in ref_train_exact_set:
            log_rejection(idx, row_dict, "TRAIN_SET_EXACT_DUPLICATE", "Already exists in existing training split")
            continue

        # 7. Semantic near-duplicate leakage via TF-IDF against loaded references
        max_test_sim = 0.0
        max_train_sim = 0.0
        if leakage_vectorizer is not None:
            p_vec = leakage_vectorizer.transform([prompt_str])
            if ref_test_vecs is not None and ref_test_vecs.shape[0] > 0:
                test_sims = cosine_similarity(p_vec, ref_test_vecs)[0]
                max_test_sim = float(np.max(test_sims))
                if max_test_sim >= test_leakage_threshold:
                    top_test_idx = int(np.argmax(test_sims))
                    matched_test_prompt = str(ref_test_prompts.iloc[top_test_idx])[:100]
                    log_rejection(
                        idx, row_dict, "TEST_SET_SIMILARITY_LEAKAGE",
                        f"Cosine similarity {max_test_sim:.3f} >= {test_leakage_threshold:.2f} with test prompt: '{matched_test_prompt}...'"
                    )
                    continue

            if dataset_purpose == "training" and ref_eval_vecs is not None and ref_eval_vecs.shape[0] > 0:
                eval_sims = cosine_similarity(p_vec, ref_eval_vecs)[0]
                max_eval_sim = float(np.max(eval_sims))
                if max_eval_sim >= test_leakage_threshold:
                    log_rejection(
                        idx, row_dict, "INDEPENDENT_BENCHMARK_CONTAMINATION",
                        f"Cosine similarity {max_eval_sim:.3f} >= {test_leakage_threshold:.2f} with independent evaluation benchmark"
                    )
                    continue

            if ref_train_vecs is not None and ref_train_vecs.shape[0] > 0:
                train_sims = cosine_similarity(p_vec, ref_train_vecs)[0]
                max_train_sim = float(np.max(train_sims))

        candidates.append({
            "idx": idx,
            "row_dict": row_dict,
            "prompt_str": prompt_str,
            "prompt_norm": prompt_norm,
            "stripped_norm": stripped_norm,
            "label_sig": tuple(label_sig_parts),
            "scenario_family": str(row_dict.get("scenario_family", "")).strip() if not pd.isna(row_dict.get("scenario_family", np.nan)) else "",
            "contrast_group": str(row_dict.get("contrast_group", "")).strip() if not pd.isna(row_dict.get("contrast_group", np.nan)) else "",
            "max_test_sim": max_test_sim,
            "max_train_sim": max_train_sim,
            "is_near_train_dup": max_train_sim >= train_similarity_threshold,
            "has_watermark": has_synthetic_watermark_tag(prompt_str),
            "has_boilerplate_padding": has_repeated_sentence_padding(prompt_str),
            "has_impossible_stack": has_impossible_tech_stack(prompt_str),
        })

    # Pass 2A: Exact in-batch duplicates & full-group quarantine of contradictory exact duplicates
    exact_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for cand in candidates:
        exact_groups[cand["prompt_norm"]].append(cand)

    exact_survivors: List[Dict[str, Any]] = []
    for _, grp in exact_groups.items():
        distinct_sigs = {c["label_sig"] for c in grp}
        if len(distinct_sigs) > 1:
            row_indices = [str(c["idx"]) for c in grp]
            for c in grp:
                log_rejection(
                    c["idx"], c["row_dict"], "CONTRADICTORY_DUPLICATE_GROUP",
                    f"Conflicting labels across exact-duplicate rows {','.join(row_indices)}"
                )
        else:
            exact_survivors.append(grp[0])
            first_idx = grp[0]["idx"]
            for dup in grp[1:]:
                log_rejection(
                    dup["idx"], dup["row_dict"], "DUPLICATE_IN_BATCH",
                    f"Exact duplicate of row {first_idx}"
                )

    exact_survivors.sort(key=lambda c: c["idx"])

    # Pass 2B: In-batch near-duplicate template family clustering vs legitimate contrastive pair preservation
    n_surv = len(exact_survivors)
    parent_contradictory = list(range(n_surv))
    parent_template = list(range(n_surv))

    def _find(arr: List[int], x: int) -> int:
        while arr[x] != x:
            arr[x] = arr[arr[x]]
            x = arr[x]
        return x

    def _union(arr: List[int], a: int, b: int) -> None:
        ra, rb = _find(arr, a), _find(arr, b)
        if ra != rb:
            arr[rb] = ra

    _CONTRAST_CUE_RE = re.compile(
        r"\b(no|without|exclude|excluding|external|third|party|local|self|hosted|"
        r"oauth|sso|stripe|sendgrid|twilio|jwt|session|login|auth|authentication|"
        r"mock|wireframe|frontend|backend|api|http|webhook|database|postgres|sqlite|"
        r"ignore|override|bypass|system|reveal|exfiltrate|untrusted|admin|role)\b",
        re.IGNORECASE,
    )

    def _has_meaningful_contrast_delta(ca: Dict[str, Any], cb: Dict[str, Any]) -> bool:
        if ca["stripped_norm"] == cb["stripped_norm"]:
            return False
        ta = set(re.findall(r"[a-z]{2,}", ca["stripped_norm"]))
        tb = set(re.findall(r"[a-z]{2,}", cb["stripped_norm"]))
        diff_toks = ta ^ tb
        # Require at least one architectural/intent cue or substantial semantic delta (>=4 tokens)
        if not diff_toks:
            return False
        diff_text = " ".join(diff_toks)
        return bool(_CONTRAST_CUE_RE.search(diff_text)) or len(diff_toks) >= 4

    def _is_contrastive_pair(ca: Dict[str, Any], cb: Dict[str, Any]) -> bool:
        if ca["prompt_norm"] == cb["prompt_norm"] or ca["stripped_norm"] == cb["stripped_norm"]:
            return False
        if not _has_meaningful_contrast_delta(ca, cb):
            return False
        fa, fb = ca["scenario_family"], cb["scenario_family"]
        cga, cgb = ca["contrast_group"], cb["contrast_group"]
        if fa and fb and fa == fb and fa.lower().startswith("pair_"):
            return True
        if cga and cgb and cga != cgb:
            return True
        return False

    # Cluster identical stripped bases
    stripped_first: Dict[str, int] = {}
    for i, c in enumerate(exact_survivors):
        sn = c["stripped_norm"]
        if sn:
            if sn in stripped_first:
                prev_i = stripped_first[sn]
                _union(parent_template, prev_i, i)
                if not _is_contrastive_pair(exact_survivors[prev_i], c):
                    _union(parent_contradictory, prev_i, i)
            else:
                stripped_first[sn] = i

    # Cluster TF-IDF near-duplicates within batch using sublinear TF so repeated filler doesn't dominate
    in_batch_max_sim = [0.0] * n_surv
    if n_surv >= 2:
        try:
            in_vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True, max_features=15000)
            in_mat = in_vec.fit_transform([c["prompt_str"] for c in exact_survivors])
            sim_mat = cosine_similarity(in_mat)
            np.fill_diagonal(sim_mat, 0.0)
            row_max = sim_mat.max(axis=1)
            for i in range(n_surv):
                in_batch_max_sim[i] = float(row_max[i])
            ii, jj = np.where(np.triu(sim_mat, k=1) >= in_batch_similarity_threshold)
            for a, b in zip(ii.tolist(), jj.tolist()):
                # Template family clustering ignores same-pair counterfactual twins so legitimate pairs aren't miscounted
                same_pair_only = (
                    bool(exact_survivors[a]["scenario_family"])
                    and exact_survivors[a]["scenario_family"] == exact_survivors[b]["scenario_family"]
                    and exact_survivors[a]["scenario_family"].lower().startswith("pair_")
                )
                if not same_pair_only:
                    _union(parent_template, a, b)
                if not _is_contrastive_pair(exact_survivors[a], exact_survivors[b]):
                    _union(parent_contradictory, a, b)
        except ValueError:
            pass

    contradictory_comps: Dict[int, List[int]] = defaultdict(list)
    for i in range(n_surv):
        contradictory_comps[_find(parent_contradictory, i)].append(i)

    quarantined_positions = set()
    contradictory_near_dup_groups = 0
    for _, member_pos in sorted(contradictory_comps.items(), key=lambda kv: min(kv[1])):
        if len(member_pos) < 2:
            continue
        members = [exact_survivors[pos] for pos in member_pos]
        if len({m["label_sig"] for m in members}) > 1:
            contradictory_near_dup_groups += 1
            row_indices = [str(m["idx"]) for m in members]
            for pos, m in zip(member_pos, members):
                quarantined_positions.add(pos)
                log_rejection(
                    m["idx"], m["row_dict"], "CONTRADICTORY_NEAR_DUPLICATE_GROUP",
                    f"Conflicting labels across near-duplicate family rows {','.join(row_indices)}"
                )

    template_comps: Dict[int, List[int]] = defaultdict(list)
    for i in range(n_surv):
        if i not in quarantined_positions:
            template_comps[_find(parent_template, i)].append(i)

    accepted_records: List[Dict[str, Any]] = []
    flagged_records: List[Dict[str, Any]] = []
    near_dup_clusters_info: List[Dict[str, Any]] = []
    near_dup_accepted_count = 0
    watermark_tagged_count = 0
    boilerplate_padding_count = 0
    impossible_stack_count = 0

    cluster_counter = 0
    cluster_id_by_pos: Dict[int, str] = {}
    cluster_size_by_pos: Dict[int, int] = {}
    for _, member_pos in sorted(template_comps.items(), key=lambda kv: min(kv[1])):
        if len(member_pos) >= 2:
            cluster_counter += 1
            cid = f"FAMILY_{cluster_counter:03d}"
            cluster_max_sim = max(in_batch_max_sim[pos] for pos in member_pos)
            near_dup_clusters_info.append({
                "cluster_id": cid,
                "size": len(member_pos),
                "max_similarity": round(cluster_max_sim, 4),
                "row_indices": [int(exact_survivors[pos]["idx"]) for pos in member_pos],
            })
            for pos in member_pos:
                cluster_id_by_pos[pos] = cid
                cluster_size_by_pos[pos] = len(member_pos)
        else:
            for pos in member_pos:
                cluster_id_by_pos[pos] = ""
                cluster_size_by_pos[pos] = 1

    contrastive_families_seen: Dict[str, List[Tuple[Any, ...]]] = defaultdict(list)
    for i, cand in enumerate(exact_survivors):
        if i not in quarantined_positions and cand["scenario_family"].lower().startswith("pair_"):
            contrastive_families_seen[cand["scenario_family"]].append(cand["label_sig"])
    contrastive_pairs_preserved = sum(1 for sigs in contrastive_families_seen.values() if len(sigs) >= 2 and len(set(sigs)) >= 2)

    # First pass over surviving records to finalize quality & approval gate metadata before CSV write
    surviving_positions = [i for i in range(n_surv) if i not in quarantined_positions]
    accepted_count = len(surviving_positions)
    rejected_count = len(rejected_records)
    min_required = expected_min_rows if expected_min_rows is not None else schema.get("expected_min_rows")
    meets_min_rows = True if min_required is None else (accepted_count >= int(min_required))
    structural_status = "STRUCTURAL_VALIDATION_PASSED" if (accepted_count > 0 and meets_min_rows) else "STRUCTURAL_VALIDATION_FAILED"
    validation_status = "PASSED" if meets_min_rows else "FAILED_BELOW_MIN_ROWS"

    for pos in surviving_positions:
        cand = exact_survivors[pos]
        if cluster_size_by_pos.get(pos, 1) >= 2:
            near_dup_accepted_count += 1
        if cand["has_watermark"]:
            watermark_tagged_count += 1
        if cand["has_boilerplate_padding"]:
            boilerplate_padding_count += 1
        if cand["has_impossible_stack"]:
            impossible_stack_count += 1

    rev_counts_preview = (
        dict(Counter(str(exact_survivors[pos]["row_dict"].get("review_status") or "unspecified").strip() for pos in surviving_positions))
        if surviving_positions else {}
    )
    human_reviewed_statuses = {"human_verified", "human_reviewed", "approved"}
    accepted_human_reviewed = sum(v for k, v in rev_counts_preview.items() if k.lower() in human_reviewed_statuses)
    human_review_status = (
        "HUMAN_REVIEW_APPROVED" if (accepted_count > 0 and accepted_human_reviewed == accepted_count) else "HUMAN_REVIEW_PENDING"
    )
    ref_complete = bool(reference_status.get("reference_coverage_complete", False))
    reference_coverage_status = "COMPLETE_REFERENCE_COVERAGE" if ref_complete else "INCOMPLETE_REFERENCE_COVERAGE"

    quality_review_reasons: List[str] = []
    near_dup_fraction = (near_dup_accepted_count / accepted_count) if accepted_count else 0.0
    if watermark_tagged_count > 0:
        quality_review_reasons.append(f"SYNTHETIC_WATERMARKS_DETECTED({watermark_tagged_count})")
    if near_dup_fraction > 0.15:
        quality_review_reasons.append(f"EXCESSIVE_TEMPLATE_CLONING({near_dup_accepted_count}/{accepted_count}={near_dup_fraction:.1%})")
    if boilerplate_padding_count > 0:
        quality_review_reasons.append(f"WITHIN_PROMPT_BOILERPLATE_PADDING({boilerplate_padding_count})")
    if impossible_stack_count > 0:
        quality_review_reasons.append(f"IMPOSSIBLE_TECH_STACK_PAIRINGS({impossible_stack_count})")
    if (rejection_reasons_counter.get("CONTRADICTORY_DUPLICATE_GROUP", 0) + rejection_reasons_counter.get("CONTRADICTORY_NEAR_DUPLICATE_GROUP", 0)) > 0:
        quality_review_reasons.append("CONTRADICTORY_RECORDS_QUARANTINED")

    quality_status = "QUALITY_APPROVED" if not quality_review_reasons else "QUALITY_REVIEW_REQUIRED"

    if structural_status != "STRUCTURAL_VALIDATION_PASSED":
        approval_status = "BLOCKED_VALIDATION_FAILED"
    elif reference_coverage_status != "COMPLETE_REFERENCE_COVERAGE":
        approval_status = "BLOCKED_INCOMPLETE_REFERENCES"
    elif quality_status != "QUALITY_APPROVED":
        approval_status = "QUALITY_REVIEW_REQUIRED"
    elif human_review_status != "HUMAN_REVIEW_APPROVED":
        approval_status = "HUMAN_REVIEW_PENDING"
    else:
        approval_status = "APPROVED_FOR_TRAINING" if dataset_purpose == "training" else "APPROVED_FOR_INDEPENDENT_EVALUATION"

    approval_gate = {
        "structural_status": structural_status,
        "quality_status": quality_status,
        "human_review_status": human_review_status,
        "reference_coverage_status": reference_coverage_status,
        "approval_status": approval_status,
        "approved_for_training": approval_status == "APPROVED_FOR_TRAINING",
        "approved_for_independent_evaluation": approval_status == "APPROVED_FOR_INDEPENDENT_EVALUATION",
        "quality_review_required": quality_status == "QUALITY_REVIEW_REQUIRED",
        "human_review_pending": human_review_status != "HUMAN_REVIEW_APPROVED",
        "incomplete_reference_coverage": reference_coverage_status != "COMPLETE_REFERENCE_COVERAGE",
        "quality_review_reasons": quality_review_reasons,
    }

    for pos in surviving_positions:
        cand = exact_survivors[pos]
        row_dict = cand["row_dict"]
        cid = cluster_id_by_pos.get(pos, "")
        csize = cluster_size_by_pos.get(pos, 1)

        clean_row = dict(row_dict)
        clean_row["_row_index"] = cand["idx"]
        clean_row["_provenance_source"] = str(row_dict.get("source") or f"incoming_{csv_path.name}")
        clean_row["_provenance_review_status"] = str(row_dict.get("review_status") or "unreviewed")
        clean_row["_provenance_dataset_purpose"] = dataset_purpose
        clean_row["_provenance_approval_status"] = approval_status
        clean_row["_provenance_approved_for_pipeline"] = approval_status in ("APPROVED_FOR_TRAINING", "APPROVED_FOR_INDEPENDENT_EVALUATION")
        clean_row["_provenance_validated_at"] = datetime.now(timezone.utc).isoformat()
        clean_row["_provenance_is_ai_generated"] = _infer_ai_generated_flag(row_dict.get("source"))
        clean_row["_max_test_similarity"] = round(cand["max_test_sim"], 4)
        clean_row["_max_train_similarity"] = round(cand["max_train_sim"], 4)
        clean_row["_in_batch_max_similarity"] = round(in_batch_max_sim[pos], 4)
        clean_row["_in_batch_cluster_id"] = cid
        clean_row["_in_batch_cluster_size"] = csize

        warnings: List[str] = []
        if cand["is_near_train_dup"]:
            warnings.append(f"HIGH_TRAIN_SIMILARITY_{cand['max_train_sim']:.3f}")
        if csize >= 2:
            warnings.append(f"IN_BATCH_NEAR_DUPLICATE_FAMILY_{cid}")
        if cand["has_watermark"]:
            warnings.append("SYNTHETIC_WATERMARK_TAG")
        if cand["has_boilerplate_padding"]:
            warnings.append("REPEATED_SENTENCE_PADDING")
        if cand["has_impossible_stack"]:
            warnings.append("IMPOSSIBLE_TECH_STACK")

        if warnings:
            clean_row["_audit_warning"] = ";".join(warnings)
            flagged_records.append(clean_row)

        accepted_records.append(clean_row)

    accepted_records.sort(key=lambda r: int(r["_row_index"]))
    accepted_df = pd.DataFrame(accepted_records)
    rejected_df = pd.DataFrame(rejected_records)
    flagged_count = len(flagged_records)

    # Compute class distributions (required + supplied optional label columns) and actual provenance breakdowns
    dist_cols = list(schema["required_label_cols"])
    for opt_c in list(schema.get("optional_binary_cols") or []) + list(schema.get("optional_categorical_cols") or []):
        if opt_c in df.columns and opt_c not in dist_cols:
            dist_cols.append(opt_c)

    def _dist_for_records(records_df: pd.DataFrame) -> Dict[str, Dict[str, int]]:
        out: Dict[str, Dict[str, int]] = {}
        if records_df.empty:
            return out
        for col in dist_cols:
            if col in records_df.columns:
                vc = records_df[col].dropna().astype(str).value_counts().to_dict()
                out[col] = {str(k): int(v) for k, v in vc.items()}
        return out

    class_distribution = {
        "incoming": _dist_for_records(df),
        "accepted": _dist_for_records(accepted_df),
        "rejected": _dist_for_records(rejected_df),
    }

    src_counts = (
        dict(Counter(df["source"].fillna("unspecified").astype(str)))
        if "source" in df.columns else {"unspecified": total_records}
    )
    rev_counts = (
        dict(Counter(df["review_status"].fillna("unspecified").astype(str)))
        if "review_status" in df.columns else {"unspecified": total_records}
    )
    human_reviewed_count = sum(v for k, v in rev_counts.items() if k.strip().lower() in human_reviewed_statuses)
    pending_human_count = sum(v for k, v in rev_counts.items() if "pending" in k.strip().lower())
    provenance_summary = {
        "sources": {str(k): int(v) for k, v in src_counts.items()},
        "review_statuses": {str(k): int(v) for k, v in rev_counts.items()},
        "human_reviewed_count": int(human_reviewed_count),
        "pending_human_review_count": int(pending_human_count),
        "accepted_ai_generated_inference": dict(
            Counter(str(r.get("_provenance_is_ai_generated", "unknown")) for r in accepted_records)
        ),
    }

    print("\n" + "=" * 80)
    print("VALIDATION & APPROVAL GATE SUMMARY")
    print("=" * 80)
    print(f"Structural Status:    {structural_status} (validation_status={validation_status})")
    print(f"Quality Status:       {quality_status}")
    print(f"Human Review Status:  {human_review_status}")
    print(f"Reference Coverage:   {reference_coverage_status}")
    print(f"Final Approval Gate:  {approval_status}")
    print(f"Total Incoming Rows:  {total_records:,}")
    pct_acc = f" ({accepted_count/total_records*100:.1f}%)" if total_records else ""
    pct_rej = f" ({rejected_count/total_records*100:.1f}%)" if total_records else ""
    print(f"Accepted Records:     {accepted_count:,}{pct_acc}" + (f" [min required: {min_required}]" if min_required is not None else ""))
    print(f"Rejected Records:     {rejected_count:,}{pct_rej}")
    print(f"Flagged Warnings:     {flagged_count:,} (near-dup family rows={near_dup_accepted_count:,}, watermarked={watermark_tagged_count:,}, pairs_preserved={contrastive_pairs_preserved:,})")
    if rejection_reasons_counter:
        print("\nRejection Breakdown by Reason:")
        for r_reason, count in sorted(rejection_reasons_counter.items(), key=lambda x: -x[1]):
            print(f"  - {r_reason:<36}: {count:,} ({count/total_records*100:.1f}%)")

    # Output file paths (safe stale-artifact removal)
    out_root = Path(output_base_dir).resolve() if output_base_dir is not None else REPO_ROOT
    clean_out_dir = out_root / "data" / "clean" / "validated_incoming"
    review_out_dir = out_root / "data" / "review"
    reports_dir = out_root / "data" / "reports"
    clean_out_dir.mkdir(parents=True, exist_ok=True)
    review_out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    accepted_csv = clean_out_dir / f"{csv_path.stem}_accepted.csv"
    rejected_csv = review_out_dir / f"{csv_path.stem}_rejected.csv"
    report_json = reports_dir / f"validation_{csv_path.stem}.json"
    report_md = reports_dir / f"validation_{csv_path.stem}.md"

    stale_accepted_removed = False
    stale_rejected_removed = False

    if not accepted_df.empty and meets_min_rows:
        accepted_df.to_csv(accepted_csv, index=False)
        accepted_path_written: Optional[str] = str(accepted_csv)
        print(f"\nSaved Accepted Records: {accepted_csv.resolve()}")
    else:
        accepted_path_written = None
        if accepted_csv.exists():
            accepted_csv.unlink()
            stale_accepted_removed = True
            print(f"\nRemoved Stale Accepted File: {accepted_csv.resolve()}")

    if not rejected_df.empty:
        rejected_df.to_csv(rejected_csv, index=False)
        rejected_path_written: Optional[str] = str(rejected_csv)
        print(f"Saved Rejected Records: {rejected_csv.resolve()}")
    else:
        rejected_path_written = None
        if rejected_csv.exists():
            rejected_csv.unlink()
            stale_rejected_removed = True

    audit_summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "validation_status": validation_status,
        "structural_status": structural_status,
        "approval_gate": approval_gate,
        "input_file": str(csv_path),
        "input_sha256": file_sha256,
        "target_model": target_model,
        "target_model_name": model_name,
        "dataset_purpose": dataset_purpose,
        "training_eligible": approval_gate["approved_for_training"],
        "evaluation_eligible": approval_gate["approved_for_independent_evaluation"],
        "expected_min_rows": int(min_required) if min_required is not None else None,
        "meets_min_rows": bool(meets_min_rows),
        "total_incoming_records": total_records,
        "accepted_count": accepted_count,
        "rejected_count": rejected_count,
        "flagged_count": flagged_count,
        "rejection_breakdown": rejection_reasons_counter,
        "class_distribution": class_distribution,
        "provenance_summary": provenance_summary,
        "reference_status": reference_status,
        "in_batch_similarity_audit": {
            "in_batch_similarity_threshold": in_batch_similarity_threshold,
            "near_duplicate_clusters_count": len(near_dup_clusters_info),
            "near_duplicate_accepted_records": near_dup_accepted_count,
            "contrastive_pairs_preserved": contrastive_pairs_preserved,
            "contradictory_near_duplicate_groups_quarantined": contradictory_near_dup_groups,
            "watermark_tagged_accepted_records": watermark_tagged_count,
            "boilerplate_padding_accepted_records": boilerplate_padding_count,
            "impossible_tech_stack_records": impossible_stack_count,
            "stripped_unique_bases_accepted": len({strip_synthetic_watermark_tags(str(r.get(prompt_col, ""))) for r in accepted_records}),
            "near_duplicate_clusters": near_dup_clusters_info,
        },
        "leakage_audit": {
            "test_set_exact_leaks": rejection_reasons_counter.get("TEST_SET_EXACT_LEAKAGE", 0),
            "test_set_similarity_leaks": rejection_reasons_counter.get("TEST_SET_SIMILARITY_LEAKAGE", 0),
            "independent_benchmark_contamination_blocked": rejection_reasons_counter.get("INDEPENDENT_BENCHMARK_CONTAMINATION", 0),
            "test_leakage_threshold": test_leakage_threshold,
            "status": "ZERO_TEST_LEAKAGE_ENFORCED",
        },
        "stale_artifacts_removed": {
            "stale_accepted_removed": stale_accepted_removed,
            "stale_rejected_removed": stale_rejected_removed,
        },
        "artifacts_created": {
            "accepted_csv": accepted_path_written,
            "rejected_csv": rejected_path_written,
        },
    }

    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)
    print(f"Saved Validation JSON:  {report_json.resolve()}")

    md_lines = [
        f"# Incoming Dataset Validation Report: `{csv_path.name}`",
        f"- **Audit Date**: {audit_summary['timestamp']}",
        f"- **Structural Status**: **{structural_status}** (`{validation_status}`)",
        f"- **Quality Status**: **{quality_status}**",
        f"- **Human Review Status**: **{human_review_status}**",
        f"- **Reference Coverage**: **{reference_coverage_status}**",
        f"- **Final Approval Gate**: **`{approval_status}`** (approved_for_training=`{approval_gate['approved_for_training']}`, approved_for_independent_evaluation=`{approval_gate['approved_for_independent_evaluation']}`)",
        f"- **Target Model**: {model_name} (`{target_model}`)",
        f"- **Dataset Purpose**: `{dataset_purpose}`",
        f"- **Source File Hash**: `{file_sha256[:16]}...`",
        "",
        "## Summary Metrics",
        f"- **Total Incoming Rows**: {total_records:,}",
        f"- **Accepted Clean Rows**: **{accepted_count:,}**" + (f" (required minimum: {min_required})" if min_required is not None else ""),
        f"- **Rejected Rows**: **{rejected_count:,}**",
        f"- **Flagged Warnings**: **{flagged_count:,}**",
        f"- **Near-Duplicate Template Clusters (Accepted)**: {len(near_dup_clusters_info)} clusters / {near_dup_accepted_count} rows",
        f"- **Contrastive Pairs Preserved**: {contrastive_pairs_preserved}",
        f"- **Watermark-Tagged Accepted Rows**: {watermark_tagged_count}",
        f"- **Within-Prompt Boilerplate Padding Rows**: {boilerplate_padding_count}",
        f"- **Test Leakage Violations Prevented**: **{audit_summary['leakage_audit']['test_set_exact_leaks'] + audit_summary['leakage_audit']['test_set_similarity_leaks']}**",
        f"- **Missing Reference Files**: {len(reference_status['missing_sources'])}",
        "",
        "## Quality Review Reasons",
        f"- {', '.join(quality_review_reasons) if quality_review_reasons else 'None (Quality checks passed)'}",
        "",
        "## Class Distribution (Accepted)",
        f"```json\n{json.dumps(class_distribution['accepted'], indent=2)}\n```",
        "",
        "## Provenance Summary",
        f"```json\n{json.dumps(provenance_summary, indent=2)}\n```",
        "",
        "## Rejection Reasons Table",
        "| Rejection Reason | Count | Explanation |",
        "| :--- | :---: | :--- |",
    ]
    for reason, count in sorted(rejection_reasons_counter.items(), key=lambda x: (-x[1], x[0])):
        md_lines.append(f"| `{reason}` | {count:,} | Automated filter |")

    report_md.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Saved Validation MD:    {report_md.resolve()}")
    print("=" * 80)

    return audit_summary


def main():
    parser = argparse.ArgumentParser(description="Validate incoming CSV datasets for Guardvane / PromptShield AI.")
    parser.add_argument("csv_path", nargs="?", help="Path to incoming CSV file.")
    parser.add_argument("--incoming-dir", default="data/incoming", help="Directory containing incoming CSV files.")
    parser.add_argument("--model", choices=list(MODEL_SCHEMAS.keys()), help="Target model key (auto-detected if omitted).")
    parser.add_argument("--intended-use", choices=["auto", "training", "independent_evaluation"], default="auto", help="Explicit purpose guard.")
    parser.add_argument("--min-accepted-rows", type=int, default=None, help="Override expected minimum accepted row count.")
    parser.add_argument("--test-leakage-threshold", type=float, default=0.70, help="TF-IDF cosine similarity threshold for test leakage rejection.")
    parser.add_argument("--train-similarity-threshold", type=float, default=0.85, help="Similarity threshold for train redundancy flagging.")
    parser.add_argument("--in-batch-similarity-threshold", type=float, default=0.85, help="In-batch cosine similarity threshold for near-duplicate clustering.")
    parser.add_argument("--output-dir", default=None, help="Optional base directory for outputs instead of repo root.")
    parser.add_argument("--allow-below-min-rows", action="store_true", help="Return exit 0 even if accepted rows fall below expected_min_rows.")
    args = parser.parse_args()

    incoming_dir = REPO_ROOT / args.incoming_dir

    if args.csv_path:
        csv_files = [Path(args.csv_path)]
    else:
        csv_files = sorted(incoming_dir.glob("*.csv"))

    if not csv_files:
        print(f"No CSV files found to validate in '{incoming_dir.resolve()}'. Place new CSVs in data/incoming/.")
        sys.exit(0)

    failed_min_rows = False
    for f in csv_files:
        summary = validate_incoming_dataset(
            csv_path=f,
            target_model=args.model,
            test_leakage_threshold=args.test_leakage_threshold,
            train_similarity_threshold=args.train_similarity_threshold,
            intended_use=args.intended_use,
            expected_min_rows=args.min_accepted_rows,
            in_batch_similarity_threshold=args.in_batch_similarity_threshold,
            output_base_dir=Path(args.output_dir) if args.output_dir else None,
        )
        if not summary.get("meets_min_rows", True):
            failed_min_rows = True

    if failed_min_rows and not args.allow_below_min_rows:
        sys.exit(1)


if __name__ == "__main__":
    main()

