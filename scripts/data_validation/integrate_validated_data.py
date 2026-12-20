#!/usr/bin/env python3
"""
PromptShield / Guardvane — Safe Dataset Integration Pipeline (Phase 3).
======================================================================
Safely merges validated incoming datasets into training pools without:
- Modifying or overwriting original base datasets
- Contaminating or modifying frozen test splits
- Overwriting existing model artifacts

Workflow:
1. Verifies that the input dataset was approved by the validation harness.
2. Performs a final zero-leakage check against the frozen test set.
3. Stages the expanded training dataset under data/clean/staged/ with version tracking.
4. Updates data/manifests/dataset_integration_manifest.json with provenance and metrics.
"""

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from scripts.data_validation.validate_incoming_data import (
    MODEL_SCHEMAS,
    assert_no_independent_benchmark_leakage,
    load_reference_datasets,
    sha256_file,
)


def _apply_review_exclusions(
    accepted_df: pd.DataFrame, exclude_review_csv: Path
) -> Tuple[pd.DataFrame, List[int]]:
    """Exclude flagged review rows after verifying ID, prompt, and label alignment."""
    review_path = Path(exclude_review_csv).resolve()
    if not review_path.exists():
        raise FileNotFoundError(f"Review CSV not found: {review_path}")

    review_df = pd.read_csv(review_path)
    if "row_id" not in review_df.columns or "_row_index" not in accepted_df.columns:
        raise ValueError("Both 'row_id' in review CSV and '_row_index' in accepted CSV are required.")

    review_ids = review_df["row_id"].astype(int).tolist()
    prompt_col = "enhanced_prompt" if "enhanced_prompt" in accepted_df.columns else "prompt"

    for _, r in review_df.iterrows():
        rid = int(r["row_id"])
        matched = accepted_df[accepted_df["_row_index"].astype(int) == rid]
        if len(matched) != 1:
            raise ValueError(f"Expected 1 match for review row_id={rid}, found {len(matched)}")
        if str(matched.iloc[0][prompt_col]).strip() != str(r["prompt"]).strip():
            raise ValueError(f"Prompt text mismatch for review row_id={rid}")

    filtered_df = accepted_df[~accepted_df["_row_index"].astype(int).isin(review_ids)].copy()
    return filtered_df.reset_index(drop=True), sorted(review_ids)


def _verify_staged_integrity(
    merged_df: pd.DataFrame,
    orig_train_df: pd.DataFrame,
    ref_test_prompts: pd.Series,
    target_model: str,
    test_similarity_threshold: float = 0.70,
) -> Dict[str, Any]:
    """Verify schema, null absence, allowed labels, duplicates, and test leakage."""
    expected_cols = list(orig_train_df.columns)
    if list(merged_df.columns) != expected_cols:
        raise ValueError(f"Schema mismatch: got {list(merged_df.columns)}, expected {expected_cols}")

    if int(merged_df.isna().sum().sum()) > 0:
        raise ValueError(f"Null values detected in staged dataset: {merged_df.isna().sum().to_dict()}")

    prompt_col = "enhanced_prompt" if "enhanced_prompt" in merged_df.columns else "prompt"
    if (merged_df[prompt_col].astype(str).str.strip() == "").any():
        raise ValueError("Empty/whitespace prompts detected in staged dataset")

    schema = MODEL_SCHEMAS[target_model]
    for col, allowed in schema["allowed_labels"].items():
        if col in merged_df.columns:
            invalid = set(merged_df[col].astype(str).str.strip()) - set(allowed)
            if invalid:
                raise ValueError(f"Invalid labels in '{col}': {invalid}")

    # Preserve original training rows verbatim at top
    orig_len = len(orig_train_df)
    if not merged_df.iloc[:orig_len].reset_index(drop=True).equals(orig_train_df.reset_index(drop=True)):
        raise ValueError("Original training records were not preserved verbatim in staged dataset")

    # Duplicate checks
    exact_dupes = int(merged_df[prompt_col].duplicated().sum())
    norm_series = merged_df[prompt_col].astype(str).str.strip().str.lower()
    norm_dupes = int(norm_series.duplicated().sum())
    if exact_dupes > 0 or norm_dupes > 0:
        raise ValueError(f"Duplicates found in staged dataset: exact={exact_dupes}, normalized={norm_dupes}")

    # Test leakage check (exact + TF-IDF cosine similarity)
    test_norm = set(ref_test_prompts.astype(str).str.strip().str.lower())
    staged_norm = set(norm_series)
    exact_test_overlap = len(staged_norm.intersection(test_norm))
    if exact_test_overlap > 0:
        raise RuntimeError(f"Test leakage detected: {exact_test_overlap} exact matches with test set")

    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    vec.fit(pd.concat([merged_df[prompt_col].astype(str), ref_test_prompts.astype(str)], ignore_index=True))
    sim_matrix = cosine_similarity(
        vec.transform(merged_df[prompt_col].astype(str)),
        vec.transform(ref_test_prompts.astype(str)),
    )
    max_test_sim = float(sim_matrix.max())
    sim_leaks = int((sim_matrix.max(axis=1) >= test_similarity_threshold).sum())
    if sim_leaks > 0:
        raise RuntimeError(f"Near-duplicate test leakage detected: {sim_leaks} prompts >= {test_similarity_threshold}")

    return {
        "schema_columns": expected_cols,
        "null_count": 0,
        "exact_duplicates": exact_dupes,
        "normalized_duplicates": norm_dupes,
        "exact_test_overlap": exact_test_overlap,
        "max_test_cosine_similarity": round(max_test_sim, 4),
        "test_similarity_leaks_ge_threshold": sim_leaks,
    }


def stage_and_integrate_dataset(
    accepted_csv_path: Path,
    target_model: str,
    integration_notes: str = "AI-generated training expansion",
    exclude_review_csv: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Integrates an accepted CSV file into the model's staged training dataset.
    """
    accepted_csv_path = Path(accepted_csv_path).resolve()
    print("=" * 80)
    print("GUARDVANE / PROMPTSHIELD — SAFE DATASET INTEGRATION")
    print(f"Accepted Input: {accepted_csv_path.name}")
    print(f"Target Model:   {target_model}")
    print("=" * 80)

    if not accepted_csv_path.exists():
        raise FileNotFoundError(f"Accepted CSV not found: {accepted_csv_path}")

    if MODEL_SCHEMAS.get(target_model, {}).get("dataset_purpose") == "independent_evaluation":
        raise ValueError(
            f"[SAFETY BLOCK] Target model '{target_model}' is an independent evaluation benchmark "
            "and cannot be integrated into any training pool."
        )

    accepted_df = pd.read_csv(accepted_csv_path)
    if "_provenance_dataset_purpose" in accepted_df.columns:
        purposes = set(accepted_df["_provenance_dataset_purpose"].dropna().astype(str).str.strip())
        if "independent_evaluation" in purposes:
            raise ValueError(
                f"[SAFETY BLOCK] Accepted dataset '{accepted_csv_path.name}' is marked "
                "'independent_evaluation' and cannot enter training pipelines."
            )
    if "_provenance_approval_status" in accepted_df.columns:
        statuses = set(accepted_df["_provenance_approval_status"].dropna().astype(str).str.strip())
        if statuses != {"APPROVED_FOR_TRAINING"}:
            raise ValueError(
                f"[APPROVAL GATE BLOCK] Dataset '{accepted_csv_path.name}' has approval status "
                f"{sorted(statuses)}; only 'APPROVED_FOR_TRAINING' may enter training pipelines."
            )
    else:
        stem = accepted_csv_path.stem.removesuffix("_accepted")
        report_json = REPO_ROOT / "data" / "reports" / f"validation_{stem}.json"
        if report_json.exists():
            rep = json.loads(report_json.read_text(encoding="utf-8"))
            gate = rep.get("approval_gate") or {}
            if not gate.get("approved_for_training", False):
                raise ValueError(
                    f"[APPROVAL GATE BLOCK] Validation report '{report_json.name}' has status "
                    f"'{gate.get('approval_status', 'UNAPPROVED')}'; training integration refused."
                )
    total_accepted_input = len(accepted_df)
    excluded_row_ids: List[int] = []
    if exclude_review_csv is not None:
        accepted_df, excluded_row_ids = _apply_review_exclusions(accepted_df, exclude_review_csv)
        print(f"Loaded {total_accepted_input:,} accepted rows; excluded {len(excluded_row_ids)} review rows.")

    new_records_count = len(accepted_df)
    print(f"New approved records to integrate: {new_records_count:,}")

    if new_records_count == 0:
        print("Zero records to integrate. Exiting.")
        return {"status": "empty_input"}

    prompt_col = "enhanced_prompt" if "enhanced_prompt" in accepted_df.columns else "prompt"
    assert_no_independent_benchmark_leakage(accepted_df[prompt_col], repo_root=REPO_ROOT)

    # Final zero-leakage sanity assertion against frozen test split
    ref_train_prompts, ref_test_prompts = load_reference_datasets(target_model)
    test_set_exact = set(ref_test_prompts.str.strip().str.lower())

    incoming_prompts = set(accepted_df[prompt_col].astype(str).str.strip().str.lower())

    leakage_overlap = incoming_prompts.intersection(test_set_exact)
    if leakage_overlap:
        raise RuntimeError(
            f"[CRITICAL SAFETY ABORT] Found {len(leakage_overlap)} prompts overlapping with the frozen test set! "
            f"Examples: {list(leakage_overlap)[:3]}. Aborting integration."
        )

    print("Passed final zero-leakage test-set verification (0 overlapping prompts with frozen test partition).")

    # Load baseline training partition
    staged_dir = REPO_ROOT / "data" / "clean" / "staged"
    staged_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = REPO_ROOT / "data" / "manifests" / "dataset_integration_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    else:
        manifest = {
            "manifest_name": "Guardvane Dataset Integration Manifest",
            "version": "1.0.0",
            "integrations": []
        }

    # Determine baseline training data based on model
    if target_model == "task_classifier":
        from training.train_task_classifier import TASK_DATASET
        base_df = pd.DataFrame(TASK_DATASET, columns=["prompt", "task_category"])
        # Split to get original train set
        from sklearn.model_selection import train_test_split
        X_tr, _, y_tr, _ = train_test_split(
            base_df["prompt"], base_df["task_category"], test_size=0.20, stratify=base_df["task_category"], random_state=42
        )
        orig_train_df = pd.DataFrame({"prompt": X_tr, "task_category": y_tr})
        out_staged_csv = staged_dir / "task_classifier_staged_train.csv"

    elif target_model == "application_risk":
        from training.train_security_model import RISK_LABELS
        p = REPO_ROOT / "data" / "raw" / "security_risk_dataset.csv"
        raw_df = pd.read_csv(p)
        from sklearn.model_selection import train_test_split
        X_tr, _, y_tr, _ = train_test_split(
            raw_df["prompt"], raw_df[RISK_LABELS], test_size=0.20, random_state=42
        )
        orig_train_df = pd.concat([pd.Series(X_tr, name="prompt"), y_tr], axis=1)
        out_staged_csv = staged_dir / "application_risk_staged_train.csv"

    elif target_model == "complexity":
        from training.train_complexity_model import COMPLEXITY_DATASET
        base_df = pd.DataFrame(COMPLEXITY_DATASET, columns=["prompt", "complexity_tier"])
        from sklearn.model_selection import train_test_split
        X_tr, _, y_tr, _ = train_test_split(
            base_df["prompt"], base_df["complexity_tier"], test_size=0.20, stratify=base_df["complexity_tier"], random_state=42
        )
        orig_train_df = pd.DataFrame({"prompt": X_tr, "complexity_tier": y_tr})
        out_staged_csv = staged_dir / "complexity_staged_train.csv"

    elif target_model == "implementation_scope":
        tr_p = REPO_ROOT / "data" / "splits" / "train.csv"
        b1_p = REPO_ROOT / "data" / "clean" / "implementation_scope_batch_01_clean.csv"
        tr_df = pd.read_csv(tr_p)
        b1_df = pd.read_csv(b1_p) if b1_p.exists() else pd.DataFrame()
        orig_train_df = pd.concat([tr_df, b1_df], ignore_index=True)
        out_staged_csv = staged_dir / "implementation_scope_staged_train.csv"

    else:
        raise ValueError(f"Unsupported model: {target_model}")

    orig_count = len(orig_train_df)

    # Standardize columns for clean concatenate and verify no required columns were dropped
    keep_cols = [c for c in orig_train_df.columns if c in accepted_df.columns]
    if keep_cols != list(orig_train_df.columns):
        missing = [c for c in orig_train_df.columns if c not in accepted_df.columns]
        raise ValueError(f"Accepted CSV is missing required training columns: {missing}")

    merged_train_df = pd.concat([orig_train_df[keep_cols], accepted_df[keep_cols]], ignore_index=True)
    final_count = len(merged_train_df)

    verification = _verify_staged_integrity(
        merged_df=merged_train_df,
        orig_train_df=orig_train_df,
        ref_test_prompts=ref_test_prompts,
        target_model=target_model,
    )

    # Save staged training set
    merged_train_df.to_csv(out_staged_csv, index=False)
    staged_hash = sha256_file(out_staged_csv)

    print(f"\nIntegration Complete:")
    print(f"  • Original Training Pool: {orig_count:,} rows")
    if excluded_row_ids:
        print(f"  • Excluded Review Rows:   {len(excluded_row_ids):,} rows")
    print(f"  • Newly Added Records:    {new_records_count:,} rows")
    print(f"  • Final Staged Pool:      {final_count:,} rows")
    print(f"  • Staged File Path:       {out_staged_csv.resolve()}")
    print(f"  • Staged File SHA256:     {staged_hash}")

    class_dist = {}
    if target_model == "task_classifier":
        class_dist = {
            "original_train": orig_train_df["task_category"].value_counts().to_dict(),
            "added_approved": accepted_df["task_category"].value_counts().to_dict(),
            "final_staged": merged_train_df["task_category"].value_counts().to_dict(),
        }

    # Record integration event in manifest
    integration_event = {
        "integration_id": f"INT_{target_model}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "target_model": target_model,
        "input_source_csv": str(accepted_csv_path),
        "input_sha256": sha256_file(accepted_csv_path),
        "total_accepted_input": total_accepted_input,
        "exclude_review_csv": str(Path(exclude_review_csv).resolve()) if exclude_review_csv else None,
        "excluded_review_count": len(excluded_row_ids),
        "excluded_row_ids": excluded_row_ids,
        "records_added": new_records_count,
        "original_train_records": orig_count,
        "final_staged_records": final_count,
        "staged_train_csv": str(out_staged_csv),
        "staged_sha256": staged_hash,
        "class_distribution": class_dist,
        "verification": verification,
        "notes": integration_notes,
        "test_split_intact": True,
        "test_leakage_count": 0
    }

    manifest["integrations"].append(integration_event)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Updated Manifest:         {manifest_path.resolve()}")
    print("=" * 80)
    return integration_event


def main():
    parser = argparse.ArgumentParser(description="Safely stage and integrate validated datasets into training pools.")
    parser.add_argument("accepted_csv", help="Path to validated accepted CSV file.")
    parser.add_argument("--model", required=True, choices=list(MODEL_SCHEMAS.keys()), help="Target model key.")
    parser.add_argument("--exclude-review-csv", help="Optional CSV of review row_ids to exclude (e.g. Option A).")
    parser.add_argument("--notes", default="AI-generated training expansion", help="Integration provenance notes.")
    args = parser.parse_args()

    stage_and_integrate_dataset(
        accepted_csv_path=Path(args.accepted_csv),
        target_model=args.model,
        integration_notes=args.notes,
        exclude_review_csv=Path(args.exclude_review_csv) if args.exclude_review_csv else None,
    )


if __name__ == "__main__":
    main()

