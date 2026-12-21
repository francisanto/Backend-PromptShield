#!/usr/bin/env python3
"""
PromptShield AI — Provisional 3-Tier Complexity Benchmark Evaluation Harness.
=============================================================================
Compares all registered & experimental complexity candidates on:
  `data/incoming/prompt_complexity_independent_benchmark_01.csv` (N=240).

Candidates compared:
  - scope_v1_head (models/implementation_scope/v1 complexity head - active default)
  - scope_v2_head (models/implementation_scope/v2 complexity head)
  - scope_v4_head (experiments/implementation_scope/v4_next complexity head)
  - standalone_v2_mapped3 (models/complexity/model.pkl 4-tier -> 3-tier mapped)
  - complexity_v3_m4 (experiments/complexity/v3_m4/model.pkl 3-tier)
  - complexity_v4 (experiments/complexity/v4_next/model.pkl 3-tier)

IMPORTANT: All 240 rows carry `review_status = pending_human_review`, `147` carry
synthetic `for module XXX-NN` watermarks, and `97` fall into `45` near-duplicate clusters.
All results are marked PROVISIONAL_DIAGNOSTIC_ONLY. Do NOT train or tune thresholds.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.metrics.pairwise import cosine_similarity

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyzers.implementation_scope_predictor import get_scope_predictor
from analyzers.model_registry import compute_sha256

CLASSES_3 = ["low", "medium", "high"]
MAP_4_TO_3 = {"simple": "low", "moderate": "medium", "complex": "high", "extreme": "high"}
MOD_CODE_RE = re.compile(r"\s*\bfor module [A-Z]{2,6}-\d+\b", re.IGNORECASE)


def _strip_mod(text: str) -> str:
    return re.sub(r"\s+", " ", MOD_CODE_RE.sub("", text or "")).strip()


def _metrics_3(
    y_true: List[str],
    y_pred: List[str],
    sample_weight: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    n = len(y_true)
    if n == 0:
        return {"n": 0}
    kw = {"sample_weight": sample_weight} if sample_weight is not None else {}
    acc = float(accuracy_score(y_true, y_pred, **kw))
    present_classes = [c for c in CLASSES_3 if c in set(y_true)]
    bal = float(balanced_accuracy_score(y_true, y_pred, **kw)) if len(present_classes) >= 2 else None
    mf1 = float(f1_score(y_true, y_pred, labels=CLASSES_3, average="macro", zero_division=0, **kw))
    wf1 = float(f1_score(y_true, y_pred, labels=CLASSES_3, average="weighted", zero_division=0, **kw))
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES_3, **kw).tolist()
    rep = classification_report(y_true, y_pred, labels=CLASSES_3, output_dict=True, zero_division=0, **kw)
    per_class = {
        c: {
            "precision": round(float(rep[c]["precision"]), 4),
            "recall": round(float(rep[c]["recall"]), 4),
            "f1": round(float(rep[c]["f1-score"]), 4),
            "support": round(float(rep[c]["support"]), 2),
        }
        for c in CLASSES_3
        if c in rep
    }
    return {
        "n": n,
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal, 4) if bal is not None else None,
        "macro_f1": round(mf1, 4),
        "weighted_f1": round(wf1, 4),
        "confusion_matrix": [[round(float(x), 2) for x in row] for row in cm],
        "per_class": per_class,
    }


def _time_predictions(fn: Callable[[str], str], prompts: List[str]) -> Tuple[List[str], float, float]:
    if prompts:
        _ = fn(prompts[0])
    preds: List[str] = []
    lat_ms: List[float] = []
    for p in prompts:
        t0 = time.perf_counter()
        pred = fn(p)
        t1 = time.perf_counter()
        lat_ms.append((t1 - t0) * 1000.0)
        preds.append(pred)
    return preds, float(np.mean(lat_ms)), float(np.percentile(lat_ms, 95))


def _load_candidates() -> Dict[str, Dict[str, Any]]:
    cands: Dict[str, Dict[str, Any]] = {}

    for ver, label in (("v1", "scope_v1_head"), ("v2", "scope_v2_head"), ("v4", "scope_v4_head")):
        sp = get_scope_predictor(ver)
        if sp.load_models():
            comp_file = sp.models_dir / "complexity_model.joblib"
            cands[label] = {
                "path": str(comp_file),
                "sha256": compute_sha256(comp_file) if comp_file.exists() else None,
                "taxonomy": "3-tier (scope head)",
                "predict": lambda txt, _sp=sp: _sp.predict(txt).complexity,
            }

    v2_path = REPO_ROOT / "models" / "complexity" / "model.pkl"
    if v2_path.exists():
        v2_art = joblib.load(v2_path)
        v2_pipe = v2_art["pipeline"]
        cands["standalone_v2_mapped3"] = {
            "path": str(v2_path),
            "sha256": compute_sha256(v2_path),
            "taxonomy": "4-tier -> 3-tier (simple->low, moderate->medium, complex|extreme->high)",
            "predict": lambda txt, _p=v2_pipe: MAP_4_TO_3.get(str(_p.predict([txt])[0]).strip().lower(), "medium"),
        }

    v3_path = REPO_ROOT / "experiments" / "complexity" / "v3_m4" / "model.pkl"
    if v3_path.exists():
        v3_art = joblib.load(v3_path)
        v3_pipe = v3_art["pipeline"]
        cands["complexity_v3_m4"] = {
            "path": str(v3_path),
            "sha256": compute_sha256(v3_path),
            "taxonomy": "3-tier",
            "predict": lambda txt, _p=v3_pipe: str(_p.predict([txt])[0]).strip().lower(),
        }

    v4_path = REPO_ROOT / "experiments" / "complexity" / "v4_next" / "model.pkl"
    if v4_path.exists():
        v4_art = joblib.load(v4_path)
        v4_pipe = v4_art["pipeline"]
        cands["complexity_v4"] = {
            "path": str(v4_path),
            "sha256": compute_sha256(v4_path),
            "taxonomy": "3-tier",
            "predict": lambda txt, _p=v4_pipe: str(_p.predict([txt])[0]).strip().lower(),
        }

    return cands


def run_provisional_complexity_evaluation(
    dataset_csv: Path = REPO_ROOT / "data" / "incoming" / "prompt_complexity_independent_benchmark_01.csv",
    output_dir: Path = REPO_ROOT / "data" / "reports" / "prompt_complexity_independent_benchmark",
    mode: str = "provisional",
    write_report: bool = False,
) -> Dict[str, Any]:
    from training.evaluate_models import verify_benchmark_approval_gate
    gate_info = verify_benchmark_approval_gate(dataset_csv=dataset_csv, mode=mode, repo_root=REPO_ROOT)
    df = pd.read_csv(dataset_csv)
    if write_report:
        output_dir.mkdir(parents=True, exist_ok=True)

    prompts = df["prompt"].astype(str).tolist()
    prompts_stripped = [_strip_mod(p) for p in prompts]
    y_true = df["complexity"].astype(str).str.strip().tolist()
    has_wm = np.array([bool(MOD_CODE_RE.search(p)) for p in prompts])

    # Deduplicated stripped base indices (N=235)
    seen_base = set()
    dedup_base_idx: List[int] = []
    for i, s in enumerate(prompts_stripped):
        key = s.lower()
        if key not in seen_base:
            seen_base.add(key)
            dedup_base_idx.append(i)

    # TF-IDF near-duplicate clustering (cosine >= 0.85, excluding identical-family pairs)
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True, max_features=15000)
    sim = cosine_similarity(vec.fit_transform(prompts))
    np.fill_diagonal(sim, 0.0)
    parent = list(range(len(df)))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    fams = df["scenario_family"].astype(str).tolist()
    ii, jj = np.where(np.triu(sim, k=1) >= 0.85)
    for a, b in zip(ii.tolist(), jj.tolist()):
        if not (fams[a].startswith("pair_") and fams[a] == fams[b]):
            _union(a, b)
    c_sizes = Counter(_find(i) for i in range(len(df)))
    family_weights = np.array([1.0 / c_sizes[_find(i)] for i in range(len(df))], dtype=float)
    seen_comp = set()
    dedup_cluster_idx: List[int] = []
    for i in range(len(df)):
        r = _find(i)
        if r not in seen_comp:
            seen_comp.add(r)
            dedup_cluster_idx.append(i)

    cands = _load_candidates()
    results: Dict[str, Any] = {}
    subgroup_rows: List[Dict[str, Any]] = []
    pred_df = df.copy()
    pred_df["has_module_watermark"] = has_wm

    for cname, cinfo in cands.items():
        preds_raw, mean_ms, p95_ms = _time_predictions(cinfo["predict"], prompts)
        preds_strip, _, _ = _time_predictions(cinfo["predict"], prompts_stripped)
        pred_df[f"{cname}_pred"] = preds_raw
        pred_df[f"{cname}_correct"] = [p == t for p, t in zip(preds_raw, y_true)]

        # Contrastive pair consistency (50 pair_* families)
        pair_mask = df["scenario_family"].astype(str).str.startswith("pair_")
        pair_df = df[pair_mask].copy()
        pair_df["_pred"] = np.array(preds_raw)[pair_mask.values]
        valid_pairs = 0
        both_ok = 0
        for _, grp in pair_df.groupby("scenario_family"):
            if len(grp) == 2:
                valid_pairs += 1
                if all(grp["_pred"].astype(str) == grp["complexity"].astype(str)):
                    both_ok += 1

        results[cname] = {
            "path": cinfo["path"],
            "sha256": cinfo["sha256"],
            "taxonomy": cinfo["taxonomy"],
            "mean_latency_ms": round(mean_ms, 4),
            "p95_latency_ms": round(p95_ms, 4),
            "original_240": _metrics_3(y_true, preds_raw),
            "watermark_stripped_240": _metrics_3(y_true, preds_strip),
            "dedup_stripped_base": _metrics_3([y_true[i] for i in dedup_base_idx], [preds_raw[i] for i in dedup_base_idx]),
            "dedup_cluster_reps": _metrics_3([y_true[i] for i in dedup_cluster_idx], [preds_raw[i] for i in dedup_cluster_idx]),
            "family_weighted_240": _metrics_3(y_true, preds_raw, sample_weight=family_weights),
            "watermarked_147": _metrics_3([y_true[i] for i in range(len(df)) if has_wm[i]], [preds_raw[i] for i in range(len(df)) if has_wm[i]]),
            "non_watermarked_93": _metrics_3([y_true[i] for i in range(len(df)) if not has_wm[i]], [preds_raw[i] for i in range(len(df)) if not has_wm[i]]),
            "contrastive_pairs": {
                "total_pairs": valid_pairs,
                "both_correct": both_ok,
                "pair_accuracy": round(both_ok / valid_pairs, 4) if valid_pairs else None,
            },
        }

        for axis in ("technical_domain", "length_band", "prompt_format", "task_intent"):
            for val in sorted(df[axis].dropna().astype(str).unique()):
                idx_list = [i for i, v in enumerate(df[axis].astype(str)) if v == val]
                m = _metrics_3([y_true[i] for i in idx_list], [preds_raw[i] for i in idx_list])
                subgroup_rows.append({
                    "axis": axis,
                    "subgroup": val,
                    "model": cname,
                    "n": m["n"],
                    "accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                })

    if write_report:
        pred_df.to_csv(output_dir / "complexity_per_record_predictions.csv", index=False)
        pd.DataFrame(subgroup_rows).to_csv(output_dir / "complexity_subgroup_metrics.csv", index=False)

    summary = {
        "evaluation_status": "PROVISIONAL_DIAGNOSTIC_ONLY" if mode == "provisional" else "OFFICIAL_INDEPENDENT_EVALUATION",
        "read_only": not write_report,
        "approval_gate": gate_info,
        "disclaimer": (
            "Dataset has review_status=pending_human_review across 240 rows, 147 'for module XXX-NN' "
            "watermarks, and 97 rows inside 45 near-duplicate template families. Results are provisional."
        ),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(dataset_csv),
        "dataset_sha256": compute_sha256(dataset_csv),
        "sklearn_version": sklearn.__version__,
        "n_total": len(df),
        "n_dedup_stripped_base": len(dedup_base_idx),
        "n_dedup_cluster_reps": len(dedup_cluster_idx),
        "n_watermarked": int(has_wm.sum()),
        "n_non_watermarked": int((~has_wm).sum()),
        "models": results,
    }
    if write_report:
        (output_dir / "complexity_model_comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Provisional 3-Tier Prompt Complexity Evaluation (`prompt_complexity_independent_benchmark_01.csv`)",
        "",
        f"> **{summary['evaluation_status']}** — {summary['disclaimer']}",
        "",
        "## Model Comparison (`N=240` + Deduplicated / Family-Weighted / Contrastive Pairs)",
        "| Candidate | Acc (240) | Macro F1 (240) | Dedup Rep Acc | Family-Wt Acc | Stripped Acc | WM (147) Acc | Non-WM (93) Acc | Pair Acc (50) | Mean / p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cname, res in results.items():
        md.append(
            f"| `{cname}` | {res['original_240']['accuracy']} | {res['original_240']['macro_f1']} | "
            f"{res['dedup_cluster_reps']['accuracy']} | {res['family_weighted_240']['accuracy']} | "
            f"{res['watermark_stripped_240']['accuracy']} | {res['watermarked_147']['accuracy']} | "
            f"{res['non_watermarked_93']['accuracy']} | {res['contrastive_pairs']['pair_accuracy']} | "
            f"{res['mean_latency_ms']:.3f} / {res['p95_latency_ms']:.3f} |"
        )
    if write_report:
        (output_dir / "PROVISIONAL_COMPLEXITY_EVALUATION_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate complexity candidates on benchmark CSV (read-only by default).")
    parser.add_argument("--dataset", default="data/incoming/prompt_complexity_independent_benchmark_01.csv")
    parser.add_argument("--output-dir", default="data/reports/prompt_complexity_independent_benchmark")
    parser.add_argument("--mode", choices=["provisional", "official"], default="provisional")
    parser.add_argument("--write-report", action="store_true", help="Write CSV/JSON/MD reports to --output-dir.")
    parser.add_argument("--json", action="store_true", help="Print JSON summary to stdout.")
    args = parser.parse_args()
    rep = run_provisional_complexity_evaluation(
        REPO_ROOT / args.dataset,
        REPO_ROOT / args.output_dir,
        mode=args.mode,
        write_report=args.write_report,
    )
    if args.json:
        print(json.dumps(rep, indent=2))
    elif args.write_report:
        print(f"Saved complexity evaluation artifacts to {(REPO_ROOT / args.output_dir).resolve()}")
    else:
        summary_line = ", ".join(f"{k}={v['original_240']['accuracy']*100:.1f}%" for k, v in rep["models"].items())
        print(f"[{rep['evaluation_status']}] {summary_line} (read-only)")


if __name__ == "__main__":
    main()
