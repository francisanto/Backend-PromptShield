#!/usr/bin/env python3
"""
PromptShield Task Classifier — v5 Gated Dataset Expansion Experiment.
=====================================================================
Strictly GATED behind explicit human review and approval:
  - Refuses to train or promote unless BOTH `--human-review-approved` is supplied
    AND every row in `--approved-incoming-csv` and `--approved-eval-csv` has
    `review_status == "approved"`.
  - Never modifies production artifacts (`artifacts/`, `models/`), frozen 48-row
    test split, or the v2-v4 staged dataset (`data/clean/staged/task_classifier_staged_train.csv`).
  - Fits TF-IDF and class/domain weights strictly inside 5-fold Stratified CV
    before evaluating v1..v5 side-by-side on both the frozen 48-row test split
    and the approved 180-row independent evaluation benchmark.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.task_classifier.v2_staged.gap_and_speed_audit import (  # noqa: E402
    summarize_timings,
)
from experiments.task_classifier.v2_staged.train_exp_v2 import (  # noqa: E402
    evaluate_on_split,
    sha256_file,
)
from experiments.task_classifier.v4_cv_tuned.run_v4_cv_tuned import (  # noqa: E402
    ORIG_DOMAIN_WEIGHT,
    build_v4_pipeline,
    run_weighted_cv,
)
from ml.train_task_classifier import TASK_DATASET  # noqa: E402

STAGED_V2_CSV = REPO_ROOT / "data" / "clean" / "staged" / "task_classifier_staged_train.csv"
DEFAULT_INCOMING_CSV = REPO_ROOT / "data" / "incoming" / "task_classifier_v5_expansion_215.csv"
DEFAULT_EVAL_180_CSV = REPO_ROOT / "data" / "clean" / "task_classifier_independent_eval_180.csv"

MODEL_ARTIFACTS = {
    "v1_baseline": REPO_ROOT / "artifacts" / "task_classifier" / "model.pkl",
    "v2_staged": REPO_ROOT / "experiments" / "task_classifier" / "v2_staged" / "model.pkl",
    "v3_speed_opt": REPO_ROOT / "experiments" / "task_classifier" / "v3_speed_opt" / "model.pkl",
    "v4_cv_tuned": REPO_ROOT / "experiments" / "task_classifier" / "v4_cv_tuned" / "model.pkl",
}


def verify_human_approval(
    csv_path: Path,
    role_name: str,
    required_status: str = "approved",
) -> pd.DataFrame:
    """Enforce that every record in a candidate dataset is human-approved."""
    if not csv_path.exists():
        raise SystemExit(f"[GATE BLOCKED] Missing {role_name} CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    if "review_status" not in df.columns:
        raise SystemExit(f"[GATE BLOCKED] {role_name} CSV lacks required 'review_status' column.")
    statuses = set(df["review_status"].astype(str).str.strip().str.lower().unique())
    if statuses != {required_status}:
        counts = df["review_status"].value_counts().to_dict()
        raise SystemExit(
            f"[GATE BLOCKED] {role_name} ({csv_path.name}) is not fully human-approved. "
            f"Found review_status counts: {counts}. Required every row == '{required_status}'."
        )
    return df


def unwrap_pipeline(path: Path) -> Any:
    art = joblib.load(path)
    return art["pipeline"] if isinstance(art, dict) and "pipeline" in art else art


def evaluate_suite(
    pipelines: Dict[str, Any],
    X: pd.Series,
    y: pd.Series,
    classes: List[str],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, pipe in pipelines.items():
        metrics = evaluate_on_split(pipe, X, y, classes)
        y_pred = pipe.predict(X)
        cm = confusion_matrix(y, y_pred, labels=classes)
        metrics["confusion_matrix"] = cm.tolist()
        out[name] = metrics
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run gated Task Classifier v5 experiment.")
    parser.add_argument(
        "--approved-incoming-csv",
        type=Path,
        default=DEFAULT_INCOMING_CSV,
        help="Path to human-approved v5 expansion CSV.",
    )
    parser.add_argument(
        "--approved-eval-csv",
        type=Path,
        default=DEFAULT_EVAL_180_CSV,
        help="Path to human-approved 180-record independent evaluation CSV.",
    )
    parser.add_argument(
        "--human-review-approved",
        action="store_true",
        help="Explicit confirmation that human review of incoming and eval sets completed.",
    )
    parser.add_argument(
        "--orig-domain-weight",
        type=float,
        default=ORIG_DOMAIN_WEIGHT,
        help="Sample weight applied to original 192 training records (default: 3.0).",
    )
    args = parser.parse_args()

    if not args.human_review_approved:
        raise SystemExit(
            "[GATE BLOCKED] v5 training requires explicit `--human-review-approved` flag "
            "after manual inspection of data/review/task_classifier_v5_expansion_review.csv "
            "and human approval of both incoming and independent evaluation datasets."
        )

    incoming_df = verify_human_approval(args.approved_incoming_csv, "approved incoming expansion")
    eval_180_df = verify_human_approval(args.approved_eval_csv, "approved independent evaluation")

    exp_dir = Path(__file__).resolve().parent
    staged_v2_df = pd.read_csv(STAGED_V2_CSV)

    orig_all = pd.DataFrame(TASK_DATASET, columns=["prompt", "task_category"])
    X_orig_tr, X_test, y_orig_tr, y_test = train_test_split(
        orig_all["prompt"],
        orig_all["task_category"],
        test_size=0.20,
        stratify=orig_all["task_category"],
        random_state=42,
    )
    orig_tr_df = pd.DataFrame(
        {"prompt": X_orig_tr.reset_index(drop=True), "task_category": y_orig_tr.reset_index(drop=True)}
    )
    staged_synth_df = staged_v2_df.iloc[len(orig_tr_df):].reset_index(drop=True)
    classes = sorted(orig_tr_df["task_category"].unique().tolist())

    # Guard against accidental test/eval leakage in approved incoming set
    forbidden_prompts = set(X_test.astype(str)) | set(eval_180_df["prompt"].astype(str))
    overlap = set(incoming_df["prompt"].astype(str)) & forbidden_prompts
    if overlap:
        raise SystemExit(f"[LEAKAGE BLOCKED] {len(overlap)} approved incoming prompts overlap test/eval sets!")

    v5_train_df = pd.concat(
        [
            staged_v2_df[["prompt", "task_category"]],
            incoming_df[["prompt", "task_category"]],
        ],
        ignore_index=True,
    )
    v5_staged_csv = exp_dir / "v5_train_staged.csv"
    v5_train_df.to_csv(v5_staged_csv, index=False)

    non_orig_df = pd.concat(
        [staged_synth_df[["prompt", "task_category"]], incoming_df[["prompt", "task_category"]]],
        ignore_index=True,
    )
    full_weights = np.array(
        [args.orig_domain_weight] * len(orig_tr_df) + [1.0] * len(non_orig_df)
    )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    b_specs = [
        (
            v5_train_df["prompt"].iloc[tr],
            v5_train_df["task_category"].iloc[tr],
            full_weights[tr],
            v5_train_df["prompt"].iloc[va],
            v5_train_df["task_category"].iloc[va],
        )
        for tr, va in skf.split(v5_train_df["prompt"], v5_train_df["task_category"])
    ]
    cv_protocol_b = run_weighted_cv(b_specs, classes)

    c_specs = [
        (
            pd.concat([orig_tr_df["prompt"].iloc[tr], non_orig_df["prompt"]], ignore_index=True),
            pd.concat([orig_tr_df["task_category"].iloc[tr], non_orig_df["task_category"]], ignore_index=True),
            np.array([args.orig_domain_weight] * len(tr) + [1.0] * len(non_orig_df)),
            orig_tr_df["prompt"].iloc[va],
            orig_tr_df["task_category"].iloc[va],
        )
        for tr, va in skf.split(orig_tr_df["prompt"], orig_tr_df["task_category"])
    ]
    cv_protocol_c = run_weighted_cv(c_specs, classes)

    fit_ms, dump_ms, e2e_ms, load_ms, inf_ms = [], [], [], [], []
    final_pipe = None
    exp_model_path = exp_dir / "model.pkl"
    single_prompt = [str(X_test.iloc[0])]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_pkl = Path(tmpdir) / "v5_tmp.pkl"
        for _ in range(25):
            t0 = time.perf_counter()
            df = pd.read_csv(v5_staged_csv)
            prompts = [str(p).strip() for p in df["prompt"].tolist()]
            labels = df["task_category"].tolist()

            t_fit0 = time.perf_counter()
            pipe = build_v4_pipeline()
            pipe.fit(prompts, labels, classifier__sample_weight=full_weights)
            t_fit1 = time.perf_counter()

            art = {"model_name": "PromptShield Task Classifier (v5_dataset_expansion)", "pipeline": pipe, "classes": classes}
            t_dump0 = time.perf_counter()
            with open(tmp_pkl, "wb") as f:
                pickle.dump(art, f, protocol=pickle.HIGHEST_PROTOCOL)
            t_dump1 = time.perf_counter()

            fit_ms.append((t_fit1 - t_fit0) * 1000)
            dump_ms.append((t_dump1 - t_dump0) * 1000)
            e2e_ms.append((t_dump1 - t0) * 1000)

            t_l0 = time.perf_counter()
            loaded = joblib.load(tmp_pkl)["pipeline"]
            t_l1 = time.perf_counter()
            load_ms.append((t_l1 - t_l0) * 1000)

            t_i0 = time.perf_counter()
            _ = loaded.predict_proba(single_prompt)
            t_i1 = time.perf_counter()
            inf_ms.append((t_i1 - t_i0) * 1000)
            final_pipe = pipe

    v5_artifact = {
        "model_name": "PromptShield Task Classifier (v5_dataset_expansion)",
        "experiment_id": "v5_dataset_expansion",
        "pipeline": final_pipe,
        "classes": classes,
        "orig_domain_sample_weight": args.orig_domain_weight,
    }
    with open(exp_model_path, "wb") as f:
        pickle.dump(v5_artifact, f, protocol=pickle.HIGHEST_PROTOCOL)

    pipelines = {name: unwrap_pipeline(path) for name, path in MODEL_ARTIFACTS.items()}
    pipelines["v5_dataset_expansion"] = joblib.load(exp_model_path)["pipeline"]

    results = {
        "experiment_id": "v5_dataset_expansion",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_rows": int(len(v5_train_df)),
        "train_class_counts": v5_train_df["task_category"].value_counts().to_dict(),
        "approved_incoming_csv": str(args.approved_incoming_csv),
        "approved_eval_csv": str(args.approved_eval_csv),
        "v5_staged_csv_sha256": sha256_file(v5_staged_csv),
        "artifact_sha256": sha256_file(exp_model_path),
        "artifact_size_bytes": exp_model_path.stat().st_size,
        "speed_profile_25_runs": {
            "pipeline_fit_ms": summarize_timings(fit_ms),
            "serialize_ms": summarize_timings(dump_ms),
            "total_end_to_end_ms": summarize_timings(e2e_ms),
            "joblib_load_ms": summarize_timings(load_ms),
            "single_prompt_infer_ms": summarize_timings(inf_ms),
        },
        "cv_results": {
            "protocol_B_expanded_cv": {"aggregate": cv_protocol_b["aggregate"], "per_class": cv_protocol_b["per_class"]},
            "protocol_C_orig_val_folds_cv": {"aggregate": cv_protocol_c["aggregate"], "per_class": cv_protocol_c["per_class"]},
        },
        "frozen_test_48_comparison": evaluate_suite(pipelines, X_test, y_test, classes),
        "independent_eval_180_comparison": evaluate_suite(
            pipelines, eval_180_df["prompt"], eval_180_df["task_category"], classes
        ),
    }

    (exp_dir / "evaluation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Completed v5_dataset_expansion training on {len(v5_train_df)} rows.")


if __name__ == "__main__":
    main()

