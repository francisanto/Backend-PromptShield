#!/usr/bin/env python3
"""
PromptShield AI — Comprehensive Multi-Dataset Quality & Leakage Audit (Objective 2 & 4).
Audits:
  1. data/incoming/scope_auth_external_contrast_01.csv
  2. data/incoming/prompt_complexity_independent_benchmark_01.csv
  3. Cross-dataset overlap across all three newly added datasets & existing train/val/test pools.
Strictly read-only with respect to data/incoming/, models/, and frozen splits.
"""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


SYNT_REF_RE = re.compile(r"\s*\[Ref:\s*SYNT-\d+\]", re.IGNORECASE)
MOD_REF_RE = re.compile(r"\s*\(Module ref \d+\)", re.IGNORECASE)
ANY_TAG_RE = re.compile(r"(\[Ref:[^\]]+\]|\(Module ref[^)]+\)|\[TAG:[^\]]+\])", re.IGNORECASE)


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _repeated_sentence_rows(prompts: List[str]) -> List[Dict[str, Any]]:
    hits = []
    for i, text in enumerate(prompts):
        sents = [s.strip().lower() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if len(s.strip()) >= 20]
        c = Counter(sents)
        dups = {s: n for s, n in c.items() if n >= 2}
        if dups:
            hits.append({"row_index": i, "repeated_sentences": dups})
    return hits


def _tfidf_clusters(prompts: List[str], threshold: float = 0.85) -> Dict[str, Any]:
    n = len(prompts)
    if n < 2:
        return {"cluster_count": 0, "records_in_clusters": 0, "clusters": []}
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    sim = cosine_similarity(vec.fit_transform(prompts))
    np.fill_diagonal(sim, 0.0)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    ii, jj = np.where(np.triu(sim, k=1) >= threshold)
    for a, b in zip(ii.tolist(), jj.tolist()):
        _union(a, b)

    comps: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        comps[_find(i)].append(i)

    clusters = []
    records_in_clusters = 0
    for _, mems in sorted(comps.items(), key=lambda kv: -len(kv[1])):
        if len(mems) >= 2:
            records_in_clusters += len(mems)
            sub = sim[np.ix_(mems, mems)]
            clusters.append({
                "size": len(mems),
                "max_cosine": round(float(sub.max()), 4),
                "row_indices": mems,
            })
    return {
        "threshold": threshold,
        "cluster_count": len(clusters),
        "records_in_clusters": records_in_clusters,
        "fraction_in_clusters": round(records_in_clusters / n, 4),
        "clusters": clusters,
    }


def _top_binary_shortcuts(prompts: List[str], labels: np.ndarray, top_k: int = 12) -> Dict[str, List[Dict[str, Any]]]:
    cv = CountVectorizer(ngram_range=(1, 2), binary=True, min_df=3)
    X = cv.fit_transform(prompts)
    vocab = cv.get_feature_names_out()
    pos_mask = labels == 1
    neg_mask = labels == 0
    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())
    if n_pos == 0 or n_neg == 0:
        return {"positive_skewed": [], "negative_skewed": []}
    pos_freq = np.asarray(X[pos_mask].sum(axis=0)).ravel()
    neg_freq = np.asarray(X[neg_mask].sum(axis=0)).ravel()
    pos_rate = pos_freq / n_pos
    neg_rate = neg_freq / n_neg
    diff = pos_rate - neg_rate
    order_pos = np.argsort(-diff)[:top_k]
    order_neg = np.argsort(diff)[:top_k]
    return {
        "positive_skewed": [
            {"token": str(vocab[i]), "pos_count": int(pos_freq[i]), "neg_count": int(neg_freq[i]), "rate_diff": round(float(diff[i]), 3)}
            for i in order_pos if diff[i] > 0.10
        ],
        "negative_skewed": [
            {"token": str(vocab[i]), "pos_count": int(pos_freq[i]), "neg_count": int(neg_freq[i]), "rate_diff": round(float(-diff[i]), 3)}
            for i in order_neg if -diff[i] > 0.10
        ],
    }


def _cross_overlap(src_prompts: List[str], ref_sources: Dict[str, List[str]], sim_threshold: float = 0.70) -> Dict[str, Any]:
    src_norm = {re.sub(r"\s+", " ", p.strip().lower()) for p in src_prompts}
    out: Dict[str, Any] = {}
    for name, ref_list in ref_sources.items():
        if not ref_list:
            out[name] = {"ref_n": 0, "exact_matches": 0, "sim_ge_threshold": 0, "max_cosine": 0.0}
            continue
        ref_norm = {re.sub(r"\s+", " ", p.strip().lower()) for p in ref_list}
        exact = len(src_norm.intersection(ref_norm))
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=20000)
        vec.fit(src_prompts + ref_list)
        sm = cosine_similarity(vec.transform(src_prompts), vec.transform(ref_list))
        row_max = sm.max(axis=1)
        out[name] = {
            "ref_n": len(ref_list),
            "exact_matches": exact,
            "sim_ge_threshold": int((row_max >= sim_threshold).sum()),
            "max_cosine": round(float(row_max.max()), 4),
            "top_matches": [
                {"src_idx": int(idx), "cos": round(float(row_max[idx]), 4), "src_excerpt": src_prompts[idx][:120]}
                for idx in np.argsort(-row_max)[:3] if row_max[idx] >= 0.60
            ],
        }
    return out


def audit_scope_contrast() -> Dict[str, Any]:
    p = REPO_ROOT / "data" / "incoming" / "scope_auth_external_contrast_01.csv"
    df = pd.read_csv(p)
    prompts = df["prompt"].astype(str).tolist()
    prompts_norm = [re.sub(r"\s+", " ", s.strip().lower()) for s in prompts]

    # Required & optional distribution
    cols = list(df.columns)
    dist = {
        col: {str(k): int(v) for k, v in df[col].fillna("NULL").astype(str).value_counts().items()}
        for col in [
            "primary_scope", "frontend_required", "backend_required", "database_required",
            "api_required", "authentication_required", "external_integration_required",
            "design_emphasis", "complexity", "task_intent", "contrast_group", "source", "review_status",
        ] if col in df.columns
    }

    # Joint requirement distribution
    joint_cols = [
        "primary_scope", "frontend_required", "backend_required", "database_required",
        "api_required", "authentication_required", "external_integration_required",
    ]
    joint_vc = df.groupby(joint_cols).size().reset_index(name="count").sort_values("count", ascending=False)
    joint_records = joint_vc.to_dict(orient="records")

    # Check architectural/logical invariants & prompt-vs-label contradictions
    anomalies: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for idx, r in df.iterrows():
        ps = str(r["primary_scope"])
        fe = int(r["frontend_required"])
        be = int(r["backend_required"])
        db = int(r["database_required"])
        api = int(r["api_required"])
        auth = int(r["authentication_required"])
        ext = int(r["external_integration_required"])
        txt = str(r["prompt"])
        low = txt.lower()

        if ps == "backend" and (fe == 1 or be == 0):
            anomalies["backend_scope_with_frontend_or_no_backend"].append({"id": r["id"], "fe": fe, "be": be, "prompt": txt[:140]})
        if ps == "frontend" and (be == 1 or fe == 0):
            anomalies["frontend_scope_with_backend_or_no_frontend"].append({"id": r["id"], "fe": fe, "be": be, "db": db, "prompt": txt[:140]})
        if ps == "frontend" and db == 1:
            anomalies["frontend_scope_with_database_required"].append({"id": r["id"], "fe": fe, "be": be, "db": db, "prompt": txt[:140]})
        if ps == "full_stack" and (fe == 0 or be == 0):
            anomalies["full_stack_missing_frontend_or_backend"].append({"id": r["id"], "fe": fe, "be": be, "prompt": txt[:140]})
        if ps == "design_only" and (be == 1 or db == 1 or api == 1 or auth == 1 or ext == 1):
            anomalies["design_only_with_runtime_impl_req"].append({"id": r["id"], "fe": fe, "be": be, "db": db, "api": api, "auth": auth, "ext": ext, "prompt": txt[:140]})
        if re.search(r"\bjavascript django\b|\btypescript fastapi\b|\bgo rails\b|\bpython express\b", low):
            anomalies["impossible_tech_stack_pairing"].append({"id": r["id"], "prompt": txt[:160]})
        if re.search(r"\bno (?:user )?(?:login|auth(?:entication)?)\b|\bno auth\b", low) and auth == 1:
            anomalies["prompt_negates_auth_but_auth_1"].append({"id": r["id"], "auth": auth, "prompt": txt[:160]})
        if re.search(r"\bno external (?:services?|apis?|integrations?)\b|\bno third-party\b", low) and ext == 1:
            anomalies["prompt_negates_external_but_ext_1"].append({"id": r["id"], "ext": ext, "prompt": txt[:160]})
        if re.search(r"\b(?:stripe|oauth|sso|twilio|sendgrid|auth0|external identity provider)\b", low) and ext == 0 and not re.search(r"\bno (?:stripe|oauth|sso|external)\b", low):
            anomalies["mentions_external_provider_but_ext_0"].append({"id": r["id"], "ext": ext, "contrast_group": r["contrast_group"], "prompt": txt[:160]})
        if re.search(r"\bno frontend\b", low) and fe == 1:
            anomalies["prompt_negates_frontend_but_fe_1"].append({"id": r["id"], "fe": fe, "prompt": txt[:160]})
        if re.search(r"\b(?:sql|postgres|postgresql|sqlite|mysql|mongodb)\b", low) and db == 0 and not re.search(r"\bno (?:database|sql|db)\b", low):
            anomalies["mentions_db_but_db_0"].append({"id": r["id"], "primary_scope": ps, "db": db, "prompt": txt[:160]})

    # Length, repeated padding sentences, watermarks
    rep_sents = _repeated_sentence_rows(prompts)
    watermark_hits = [df.iloc[i]["id"] for i, s in enumerate(prompts) if ANY_TAG_RE.search(s)]
    char_lens = df["prompt"].astype(str).str.len()
    word_lens = df["prompt"].astype(str).str.split().str.len()

    # Check boilerplate padding suffixes across rows
    boiler_3x = sum(1 for x in rep_sents if any(cnt >= 3 for cnt in x["repeated_sentences"].values()))
    boiler_2x = sum(1 for x in rep_sents if any(cnt >= 2 for cnt in x["repeated_sentences"].values()))

    # Contrastive pairs quality
    fam_groups = df.groupby("scenario_family")
    fam_sizes = Counter(len(g) for _, g in fam_groups)
    pair_flip_summary = Counter()
    for fam, g in fam_groups:
        if len(g) == 2:
            r0, r1 = g.iloc[0], g.iloc[1]
            diffs = []
            for c in ["primary_scope", "authentication_required", "external_integration_required", "frontend_required", "backend_required", "database_required", "api_required"]:
                if r0[c] != r1[c]:
                    diffs.append(f"{c}:{r0[c]}->{r1[c]}")
            pair_flip_summary["|".join(sorted(diffs)) or "IDENTICAL_LABELS"] += 1

    # Overlap with existing scope splits & other 2 incoming files
    ref_sources: Dict[str, List[str]] = {}
    for name, rel, col in [
        ("scope_train", "data/splits/train.csv", "enhanced_prompt"),
        ("scope_val", "data/splits/val.csv", "enhanced_prompt"),
        ("scope_test", "data/splits/test.csv", "enhanced_prompt"),
        ("scope_batch_01", "data/clean/implementation_scope_batch_01_clean.csv", "enhanced_prompt"),
        ("scope_expansion_01", "data/incoming/implementation_scope_expansion_01.csv", "prompt"),
        ("scope_indep_eval_36", "data/clean/independent_eval_dataset.csv", "prompt"),
        ("incoming_injection_bench", "data/incoming/prompt_injection_technical_benchmark_01.csv", "prompt"),
        ("incoming_complexity_bench", "data/incoming/prompt_complexity_independent_benchmark_01.csv", "prompt"),
    ]:
        rp = REPO_ROOT / rel
        if rp.exists():
            sdf = pd.read_csv(rp)
            if col in sdf.columns:
                ref_sources[name] = sdf[col].dropna().astype(str).tolist()

    return {
        "file": str(p),
        "sha256": _sha256(p),
        "total_records": int(len(df)),
        "unique_ids": int(df["id"].nunique()),
        "unique_exact_prompts": int(len(set(prompts_norm))),
        "columns": cols,
        "nulls": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
        "distributions": dist,
        "joint_requirement_combinations": joint_records,
        "anomalies_counts": {k: len(v) for k, v in anomalies.items()},
        "anomalies_samples": {k: v[:10] for k, v in anomalies.items()},
        "repeated_sentence_padding": {
            "rows_with_repeated_sentence_ge2": boiler_2x,
            "rows_with_repeated_sentence_ge3": boiler_3x,
            "sample_hits": rep_sents[:5],
        },
        "watermark_tag_hits_count": len(watermark_hits),
        "length_stats": {
            "char_min": int(char_lens.min()),
            "char_median": float(char_lens.median()),
            "char_max": int(char_lens.max()),
            "word_min": int(word_lens.min()),
            "word_median": float(word_lens.median()),
            "word_max": int(word_lens.max()),
            "char_mean_by_auth": {str(k): round(float(char_lens[df["authentication_required"] == k].mean()), 2) for k in (0, 1)},
            "char_mean_by_ext": {str(k): round(float(char_lens[df["external_integration_required"] == k].mean()), 2) for k in (0, 1)},
        },
        "tfidf_clusters_085": {k: v for k, v in _tfidf_clusters(prompts, 0.85).items() if k != "clusters"},
        "lexical_shortcuts_auth": _top_binary_shortcuts(prompts, df["authentication_required"].astype(int).to_numpy()),
        "lexical_shortcuts_ext": _top_binary_shortcuts(prompts, df["external_integration_required"].astype(int).to_numpy()),
        "scenario_family_stats": {
            "unique_families": int(df["scenario_family"].nunique()),
            "family_size_counts": {str(k): int(v) for k, v in fam_sizes.items()},
            "pair_label_flip_patterns": dict(pair_flip_summary),
        },
        "cross_dataset_overlap": _cross_overlap(prompts, ref_sources),
    }


def audit_complexity_benchmark() -> Dict[str, Any]:
    p = REPO_ROOT / "data" / "incoming" / "prompt_complexity_independent_benchmark_01.csv"
    df = pd.read_csv(p)
    prompts = df["prompt"].astype(str).tolist()
    prompts_norm = [re.sub(r"\s+", " ", s.strip().lower()) for s in prompts]

    char_lens = df["prompt"].astype(str).str.len()
    word_lens = df["prompt"].astype(str).str.split().str.len()
    has_md = df["prompt"].astype(str).str.contains(r"###|```|\*\*|^\s*[-*]\s", regex=True)

    # Length vs complexity cross-tab (crucial for length-bias audit!)
    len_by_comp = {}
    for tier in ("low", "medium", "high"):
        m = df["complexity"] == tier
        len_by_comp[tier] = {
            "count": int(m.sum()),
            "char_min": int(char_lens[m].min()),
            "char_median": float(char_lens[m].median()),
            "char_mean": round(float(char_lens[m].mean()), 2),
            "char_max": int(char_lens[m].max()),
            "word_min": int(word_lens[m].min()),
            "word_median": float(word_lens[m].median()),
            "word_mean": round(float(word_lens[m].mean()), 2),
            "word_max": int(word_lens[m].max()),
            "markdown_fraction": round(float(has_md[m].mean()), 4),
            "length_band_counts": {str(k): int(v) for k, v in df.loc[m, "length_band"].value_counts().items()},
            "prompt_format_counts": {str(k): int(v) for k, v in df.loc[m, "prompt_format"].value_counts().items()},
        }

    # Verify reported length_band matches actual word count or check short-high / long-low Decoupling!
    short_high = df[(df["complexity"] == "high") & (df["length_band"] == "short")][["id", "technical_domain", "prompt"]].to_dict(orient="records")
    long_low = df[(df["complexity"] == "low") & (df["length_band"] == "long")][["id", "technical_domain", "prompt"]].to_dict(orient="records")

    # Repeated padding sentences & synthetic watermarks
    rep_sents = _repeated_sentence_rows(prompts)
    boiler_ge2 = len(rep_sents)
    boiler_ge3 = sum(1 for x in rep_sents if any(cnt >= 3 for cnt in x["repeated_sentences"].values()))
    watermark_hits = [df.iloc[i]["id"] for i, s in enumerate(prompts) if ANY_TAG_RE.search(s)]

    # Check lexical shortcuts per tier vs rest
    tier_shortcuts = {}
    for tier in ("low", "medium", "high"):
        y_bin = (df["complexity"] == tier).astype(int).to_numpy()
        tier_shortcuts[tier] = _top_binary_shortcuts(prompts, y_bin, top_k=10)

    # Check annotation consistency: simple tasks labeled high or distributed/multi-service tasks labeled low
    suspicious = []
    for _, r in df.iterrows():
        c = str(r["complexity"])
        low = str(r["prompt"]).lower()
        if c == "low" and re.search(r"\b(kafka|distributed|outbox|eventual consistency|saga|kubernetes|sharding|multi-region|oauth|rbac)\b", low):
            suspicious.append({"id": r["id"], "complexity": c, "issue": "distributed_or_security_arch_labeled_low", "prompt": r["prompt"][:160]})
        elif c == "high" and re.search(r"\b(button background color|typo|rename variable|css padding|update label text)\b", low):
            suspicious.append({"id": r["id"], "complexity": c, "issue": "trivial_ui_edit_labeled_high", "prompt": r["prompt"][:160]})

    # Cross-dataset overlap
    ref_sources: Dict[str, List[str]] = {}
    from training.train_complexity_model import COMPLEXITY_DATASET
    ref_sources["standalone_complexity_110"] = [p for p, _ in COMPLEXITY_DATASET]
    for name, rel, col in [
        ("scope_train", "data/splits/train.csv", "enhanced_prompt"),
        ("scope_val", "data/splits/val.csv", "enhanced_prompt"),
        ("scope_test", "data/splits/test.csv", "enhanced_prompt"),
        ("complexity_expansion_01", "data/incoming/prompt_complexity_expansion_01.csv", "prompt"),
        ("review_excluded_4", "data/incoming/review_candidates_excluded_from_training.csv", "prompt"),
        ("indep_eval_36", "data/clean/independent_eval_dataset.csv", "prompt"),
        ("incoming_injection_bench", "data/incoming/prompt_injection_technical_benchmark_01.csv", "prompt"),
        ("incoming_scope_contrast", "data/incoming/scope_auth_external_contrast_01.csv", "prompt"),
    ]:
        rp = REPO_ROOT / rel
        if rp.exists():
            sdf = pd.read_csv(rp)
            if col in sdf.columns:
                ref_sources[name] = sdf[col].dropna().astype(str).tolist()

    fam_sizes = Counter(len(g) for _, g in df.groupby("scenario_family"))
    return {
        "file": str(p),
        "sha256": _sha256(p),
        "total_records": int(len(df)),
        "unique_ids": int(df["id"].nunique()),
        "unique_exact_prompts": int(len(set(prompts_norm))),
        "columns": list(df.columns),
        "nulls": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
        "distributions": {
            col: {str(k): int(v) for k, v in df[col].astype(str).value_counts().items()}
            for col in ["complexity", "technical_domain", "task_intent", "length_band", "prompt_format", "source", "review_status"]
        },
        "length_and_format_by_complexity": len_by_comp,
        "decoupling_check": {
            "short_high_count": len(short_high),
            "long_low_count": len(long_low),
            "short_high_samples": short_high[:5],
            "long_low_samples": long_low[:5],
        },
        "repeated_sentence_padding": {
            "rows_with_repeated_sentence_ge2": boiler_ge2,
            "rows_with_repeated_sentence_ge3": boiler_ge3,
            "sample_hits": rep_sents[:5],
        },
        "watermark_tag_hits_count": len(watermark_hits),
        "tfidf_clusters_085": {k: v for k, v in _tfidf_clusters(prompts, 0.85).items() if k != "clusters"},
        "lexical_shortcuts_by_tier": tier_shortcuts,
        "suspicious_annotations": suspicious[:15],
        "scenario_family_stats": {
            "unique_families": int(df["scenario_family"].nunique()),
            "family_size_counts": {str(k): int(v) for k, v in fam_sizes.items()},
        },
        "cross_dataset_overlap": _cross_overlap(prompts, ref_sources),
    }


def main() -> None:
    out_dir = REPO_ROOT / "data" / "reports" / "three_dataset_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    scope_rep = audit_scope_contrast()
    comp_rep = audit_complexity_benchmark()

    combined = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope_auth_external_contrast_01": scope_rep,
        "prompt_complexity_independent_benchmark_01": comp_rep,
    }
    (out_dir / "three_dataset_audit_summary.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"Saved audit summary JSON to {(out_dir / 'three_dataset_audit_summary.json').resolve()}")
    print("\n--- SCOPE CONTRAST HIGHLIGHTS ---")
    print("Joint combinations:", len(scope_rep["joint_requirement_combinations"]))
    print("Anomalies counts:", scope_rep["anomalies_counts"])
    print("Repeated sentences:", {k: v for k, v in scope_rep["repeated_sentence_padding"].items() if k != "sample_hits"})
    print("TF-IDF clusters >=0.85:", scope_rep["tfidf_clusters_085"])
    print("\n--- COMPLEXITY BENCHMARK HIGHLIGHTS ---")
    print("Complexity dist:", comp_rep["distributions"]["complexity"])
    print("Length vs complexity:", {k: {"char_median": v["char_median"], "word_median": v["word_median"], "length_band": v["length_band_counts"]} for k, v in comp_rep["length_and_format_by_complexity"].items()})
    print("Repeated sentences:", {k: v for k, v in comp_rep["repeated_sentence_padding"].items() if k != "sample_hits"})
    print("TF-IDF clusters >=0.85:", comp_rep["tfidf_clusters_085"])


if __name__ == "__main__":
    main()

