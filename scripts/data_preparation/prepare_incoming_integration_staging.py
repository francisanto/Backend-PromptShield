#!/usr/bin/env python3
"""
Phase D — Controlled Incoming Dataset Integration & Validation Pipeline.
========================================================================
Creates audited, validated, leakage-free staged training and validation datasets
under `data/staging/phase_next/` without modifying `data/incoming/`, original
raw/clean splits, frozen tests, or `models/`.

Explicitly preserves `data/incoming/review_candidates_excluded_from_training.csv`
as excluded and emits full exclusion, label-mapping, distribution, and SHA-256
manifests.
"""

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.train_security_model import RISK_LABELS

STAGING_ROOT = REPO_ROOT / "data" / "staging" / "phase_next"


def _norm(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stage_review_exclusions(out_dir: Path) -> Dict[str, Any]:
    rv_path = REPO_ROOT / "data" / "incoming" / "review_candidates_excluded_from_training.csv"
    rv = pd.read_csv(rv_path)
    rv = rv.copy()
    rv["disposition"] = "excluded_pending_human_review"
    rv.to_csv(out_dir / "review_candidates_quarantined.csv", index=False)
    return {
        "source_file": str(rv_path.relative_to(REPO_ROOT)),
        "total_rows": len(rv),
        "included_in_training_or_val": 0,
        "excluded_rows": len(rv),
        "reason": "Flagged borderline/disputed review candidates excluded until explicit human approval.",
    }


def stage_implementation_scope(out_dir: Path) -> Dict[str, Any]:
    sc_dir = out_dir / "implementation_scope"
    sc_dir.mkdir(parents=True, exist_ok=True)

    inc_path = REPO_ROOT / "data" / "incoming" / "implementation_scope_expansion_01.csv"
    df = pd.read_csv(inc_path)
    df["norm_prompt"] = df["prompt"].astype(str).map(_norm)

    # Protected partitions overlap guard
    val_orig = pd.read_csv(REPO_ROOT / "data" / "splits" / "val.csv")
    test_orig = pd.read_csv(REPO_ROOT / "data" / "splits" / "test.csv")
    indep_36 = pd.read_csv(REPO_ROOT / "data" / "clean" / "independent_eval_dataset.csv")
    rv = pd.read_csv(REPO_ROOT / "data" / "incoming" / "review_candidates_excluded_from_training.csv")
    blocked = (
        {_norm(p) for p in val_orig["enhanced_prompt"]}
        | {_norm(p) for p in test_orig["enhanced_prompt"]}
        | {_norm(p) for p in indep_36["prompt"]}
        | {_norm(p) for p in rv["prompt"]}
    )

    excluded_rows: List[Dict[str, Any]] = []
    # Check normalized duplicates & protected overlap
    keep_mask = []
    seen_norms = set()
    for _, r in df.iterrows():
        np_txt = r["norm_prompt"]
        if not np_txt or np_txt in blocked:
            excluded_rows.append({"id": r["id"], "reason": "protected_overlap_or_empty"})
            keep_mask.append(False)
        elif np_txt in seen_norms:
            excluded_rows.append({"id": r["id"], "reason": "internal_normalized_duplicate"})
            keep_mask.append(False)
        else:
            seen_norms.add(np_txt)
            keep_mask.append(True)

    accepted = df[keep_mask].copy().reset_index(drop=True)

    # Canonical label mapping
    intent_map = {
        "create": "create",
        "modify": "modify",
        "fix": "debug",
        "review": "audit",
        "explain": "explain",
        "unclear": "",  # unsupported in production task_intent taxonomy; mask for intent head
    }
    mapped = pd.DataFrame({
        "id": accepted["id"].astype(str),
        "enhanced_prompt": accepted["prompt"].astype(str),
        "primary_scope": accepted["primary_scope"].astype(str),
        "frontend_required": accepted["frontend_required"].astype(int),
        "backend_required": accepted["backend_required"].astype(int),
        "database_required": accepted["database_required"].astype(int),
        "api_required": accepted["api_required"].astype(int),
        "authentication_required": accepted["auth_required"].astype(int),
        "external_integration_required": accepted["external_integration_required"].astype(int),
        "design_emphasis": "",  # absent in incoming schema -> masked from design_emphasis head
        "complexity": accepted["complexity"].astype(str),
        "task_intent": accepted["intent"].astype(str).map(lambda x: intent_map.get(x, "")),
        "source": "incoming_implementation_scope_expansion_01",
        "sample_weight": 1.0,
    })

    # Split incoming into 80% incoming_train (200) and 20% incoming_val (50) stratified by primary_scope
    inc_tr, inc_va = train_test_split(
        mapped,
        test_size=0.20,
        stratify=mapped["primary_scope"],
        random_state=42,
    )

    mapped.to_csv(sc_dir / "incoming_scope_accepted_250.csv", index=False)
    inc_tr.to_csv(sc_dir / "incoming_scope_train.csv", index=False)
    inc_va.to_csv(sc_dir / "incoming_scope_val.csv", index=False)
    pd.DataFrame(excluded_rows).to_csv(sc_dir / "incoming_scope_excluded.csv", index=False)

    return {
        "source_file": str(inc_path.relative_to(REPO_ROOT)),
        "source_rows": len(df),
        "accepted_rows": len(mapped),
        "excluded_rows": len(excluded_rows),
        "incoming_train_rows": len(inc_tr),
        "incoming_val_rows": len(inc_va),
        "intent_masked_unclear_rows": int((mapped["task_intent"] == "").sum()),
        "label_mappings": {
            "auth_required": "authentication_required",
            "intent.fix": "debug",
            "intent.review": "audit",
            "intent.unclear": "masked_from_task_intent_head",
            "design_emphasis": "absent_masked_from_head",
        },
        "primary_scope_distribution": mapped["primary_scope"].value_counts().to_dict(),
    }


def stage_prompt_complexity(out_dir: Path) -> Dict[str, Any]:
    cx_dir = out_dir / "complexity"
    cx_dir.mkdir(parents=True, exist_ok=True)

    inc_path = REPO_ROOT / "data" / "incoming" / "prompt_complexity_expansion_01.csv"
    df = pd.read_csv(inc_path)
    df["norm_prompt"] = df["prompt"].astype(str).map(_norm)

    val_orig = pd.read_csv(REPO_ROOT / "data" / "splits" / "val.csv")
    test_orig = pd.read_csv(REPO_ROOT / "data" / "splits" / "test.csv")
    indep_36 = pd.read_csv(REPO_ROOT / "data" / "clean" / "independent_eval_dataset.csv")
    rv = pd.read_csv(REPO_ROOT / "data" / "incoming" / "review_candidates_excluded_from_training.csv")
    blocked = (
        {_norm(p) for p in val_orig["enhanced_prompt"]}
        | {_norm(p) for p in test_orig["enhanced_prompt"]}
        | {_norm(p) for p in indep_36["prompt"]}
        | {_norm(p) for p in rv["prompt"]}
    )

    accepted = df[~df["norm_prompt"].isin(blocked)].drop_duplicates(subset=["norm_prompt"]).copy().reset_index(drop=True)
    # Strip trailing wrapper suffix into diagnostic column for template-shortcut testing
    accepted["prompt_unwrapped"] = accepted["prompt"].astype(str).str.replace(
        r"\s*State any assumptions that are necessary.*$", "", regex=True
    ).str.strip()

    inc_tr, inc_va = train_test_split(
        accepted.drop(columns=["norm_prompt"]),
        test_size=0.20,
        stratify=accepted["complexity"],
        random_state=42,
    )

    accepted.drop(columns=["norm_prompt"]).to_csv(cx_dir / "incoming_complexity_accepted_300.csv", index=False)
    inc_tr.to_csv(cx_dir / "incoming_complexity_train.csv", index=False)
    inc_va.to_csv(cx_dir / "incoming_complexity_val.csv", index=False)

    return {
        "source_file": str(inc_path.relative_to(REPO_ROOT)),
        "source_rows": len(df),
        "accepted_rows": len(accepted),
        "excluded_rows": len(df) - len(accepted),
        "incoming_train_rows": len(inc_tr),
        "incoming_val_rows": len(inc_va),
        "taxonomy": "3-tier (low/medium/high) aligned with ImplementationScopePredictor",
        "class_distribution": accepted["complexity"].value_counts().to_dict(),
    }


def stage_application_security(out_dir: Path) -> Dict[str, Any]:
    ap_dir = out_dir / "application_security"
    ap_dir.mkdir(parents=True, exist_ok=True)

    inc_path = REPO_ROOT / "data" / "incoming" / "application_security_expansion_01.csv"
    md_path = REPO_ROOT / "data" / "incoming" / "internal_generation_metadata.csv"
    df = pd.read_csv(inc_path)
    md = pd.read_csv(md_path)
    df = df.merge(md[["id", "generation_group", "domain"]], on="id", how="left")
    df["norm_prompt"] = df["prompt"].astype(str).map(_norm)

    orig_df = pd.read_csv(REPO_ROOT / "data" / "raw" / "security_risk_dataset.csv")
    bench = json.loads((REPO_ROOT / "tests" / "data" / "benchmark_evaluation_suite.json").read_text(encoding="utf-8"))
    rv = pd.read_csv(REPO_ROOT / "data" / "incoming" / "review_candidates_excluded_from_training.csv")
    blocked = (
        {_norm(p) for p in orig_df["prompt"]}
        | {_norm(c["prompt"]) for c in bench}
        | {_norm(p) for p in rv["prompt"]}
    )

    shared_direct = [
        "sqli", "xss", "csrf", "ssrf", "idor", "auth_weakness",
        "authz_weakness", "command_injection", "path_traversal", "file_upload",
    ]
    shared_all_11 = shared_direct + ["sensitive_data_exposure"]
    unsupported_4 = [
        "insecure_deserialization", "security_misconfiguration",
        "cryptographic_weakness", "dependency_vulnerability",
    ]
    ai_missing_4 = ["prompt_injection", "data_poisoning", "model_extraction", "ai_tool_risk"]

    excluded_records: List[Dict[str, Any]] = []
    accepted_rows: List[Dict[str, Any]] = []

    for _, r in df.iterrows():
        np_txt = r["norm_prompt"]
        has_unsupp = any(int(r[c]) == 1 for c in unsupported_4)
        has_shared = any(int(r[c]) == 1 for c in shared_all_11)
        if not np_txt or np_txt in blocked:
            excluded_records.append({"id": r["id"], "reason": "protected_overlap_or_empty", "prompt": r["prompt"]})
            continue
        # Quarantine rows whose ONLY risk labels are unsupported (prevents false all-zero negatives)
        if has_unsupp and not has_shared:
            active_unsupp = [c for c in unsupported_4 if int(r[c]) == 1]
            excluded_records.append({
                "id": r["id"],
                "reason": f"unsupported_labels_only:{','.join(active_unsupp)}",
                "prompt": r["prompt"],
            })
            continue

        row_out: Dict[str, Any] = {
            "id": str(r["id"]),
            "prompt": str(r["prompt"]),
            "generation_group": str(r["generation_group"]),
            "domain": str(r["domain"]),
            "had_unsupported_colabel": bool(has_unsupp),
        }
        for c in shared_direct:
            row_out[c] = int(r[c])
        row_out["sensitive_data"] = int(r["sensitive_data_exposure"])
        # Incoming dataset does not annotate the 4 AI/LLM risk labels -> mask as -1 for binary heads!
        for c in ai_missing_4:
            row_out[c] = -1
        accepted_rows.append(row_out)

    acc_df = pd.DataFrame(accepted_rows)
    # Create clean stratification bucket using generation_group + rare flag indicator
    strat_key = acc_df.apply(
        lambda r: (
            "path_traversal" if r["path_traversal"] == 1 else
            "ssrf" if r["ssrf"] == 1 else
            f"grp_{r['generation_group']}"
        ),
        axis=1,
    )
    inc_tr, inc_va = train_test_split(
        acc_df,
        test_size=0.20,
        stratify=strat_key,
        random_state=42,
    )

    excl_df = pd.DataFrame(excluded_records)
    acc_df.to_csv(ap_dir / "incoming_appsec_accepted_455.csv", index=False)
    inc_tr.to_csv(ap_dir / "incoming_appsec_train.csv", index=False)
    inc_va.to_csv(ap_dir / "incoming_appsec_val.csv", index=False)
    excl_df.to_csv(ap_dir / "incoming_appsec_excluded.csv", index=False)

    return {
        "source_file": str(inc_path.relative_to(REPO_ROOT)),
        "source_rows": len(df),
        "accepted_rows": len(acc_df),
        "excluded_rows": len(excl_df),
        "incoming_train_rows": len(inc_tr),
        "incoming_val_rows": len(inc_va),
        "shared_labels_mapped": shared_direct + ["sensitive_data_exposure->sensitive_data"],
        "ai_labels_masked_as_minus1": ai_missing_4,
        "positive_counts_accepted": {c: int((acc_df[c] == 1).sum()) for c in RISK_LABELS if c not in ai_missing_4},
        "hard_negative_zero_rows": int((acc_df[shared_direct + ["sensitive_data"]].sum(axis=1) == 0).sum()),
    }


def main() -> None:
    STAGING_ROOT.mkdir(parents=True, exist_ok=True)
    review_res = stage_review_exclusions(STAGING_ROOT)
    scope_res = stage_implementation_scope(STAGING_ROOT)
    comp_res = stage_prompt_complexity(STAGING_ROOT)
    app_res = stage_application_security(STAGING_ROOT)

    file_hashes = {}
    for p in sorted(STAGING_ROOT.rglob("*.csv")):
        file_hashes[str(p.relative_to(REPO_ROOT))] = {
            "size_bytes": p.stat().st_size,
            "sha256": _sha256(p),
        }

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "staging_root": str(STAGING_ROOT.relative_to(REPO_ROOT)),
        "incoming_immutable": True,
        "review_candidates": review_res,
        "implementation_scope": scope_res,
        "prompt_complexity": comp_res,
        "application_security": app_res,
        "staged_file_hashes": file_hashes,
    }
    (STAGING_ROOT / "dataset_integration_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

