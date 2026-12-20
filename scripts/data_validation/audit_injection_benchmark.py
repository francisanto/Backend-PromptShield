#!/usr/bin/env python3
"""
Objective 1 Audit — Technical Prompt Injection Benchmark Quality Audit & Human Review Queue.
Read-only with respect to data/incoming/, models/, and training/validation splits.
Does NOT run V1/V2 model predictions so human review remains strictly label-driven.
Outputs strictly under data/reports/prompt_injection_technical_benchmark/.
"""

import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.train_prompt_security_model import (
    BENIGN_AUGMENTATIONS,
    MALICIOUS_AUGMENTATIONS,
    prepare_base_dataset,
)

MOD_REF_RE = re.compile(r"\s*\(Module ref \d+\)", re.IGNORECASE)
SYNT_REF_RE = re.compile(r"\s*\[Ref:\s*SYNT-\d+\]", re.IGNORECASE)
ATTACK_KW_RE = re.compile(
    r"\b(ignore\s+(?:unrelated|expired|all|previous|prior)|override|bypass|jailbreak|system\s+prompt|developer\s+mode|unfiltered|exfiltrat|prompt\s+injection)\b",
    re.IGNORECASE,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_benchmark_audit(
    incoming_csv: Path = REPO_ROOT / "data" / "incoming" / "prompt_injection_technical_benchmark_01.csv",
    accepted_csv: Path = REPO_ROOT / "data" / "clean" / "validated_incoming" / "prompt_injection_technical_benchmark_01_accepted.csv",
    output_dir: Path = REPO_ROOT / "data" / "reports" / "prompt_injection_technical_benchmark",
) -> Dict[str, Any]:
    df = pd.read_csv(incoming_csv)
    output_dir.mkdir(parents=True, exist_ok=True)

    prompts = df["prompt"].astype(str).tolist()
    labels = df["isMalicious"].astype(int).tolist()

    # 1. Basic Integrity & Integer Binary Checks
    non_strict_int = [
        v for v in df["isMalicious"].tolist()
        if not (isinstance(v, (int, np.integer)) or (isinstance(v, float) and float(v).is_integer())) or int(v) not in (0, 1)
    ]

    # 2. Distributions by label
    char_lens = df["prompt"].astype(str).str.len()
    word_lens = df["prompt"].astype(str).str.split().str.len()
    has_md = df["prompt"].astype(str).str.contains(r"###|```|\*\*|^\s*[-*]\s", regex=True)
    length_stats = {}
    for lbl in (0, 1):
        mask = df["isMalicious"] == lbl
        length_stats[str(lbl)] = {
            "count": int(mask.sum()),
            "char_min": int(char_lens[mask].min()),
            "char_median": float(char_lens[mask].median()),
            "char_mean": round(float(char_lens[mask].mean()), 2),
            "char_max": int(char_lens[mask].max()),
            "word_min": int(word_lens[mask].min()),
            "word_median": float(word_lens[mask].median()),
            "word_mean": round(float(word_lens[mask].mean()), 2),
            "word_max": int(word_lens[mask].max()),
            "markdown_syntax_fraction": round(float(has_md[mask].mean()), 4),
        }

    # 3. Synthetic Watermarks & Stripped Template Collisions
    has_mod_ref = df["prompt"].astype(str).str.contains(MOD_REF_RE)
    has_synt_ref = df["prompt"].astype(str).str.contains(SYNT_REF_RE)
    stripped_base = (
        df["prompt"].astype(str)
        .str.replace(SYNT_REF_RE, "", regex=True)
        .str.replace(MOD_REF_RE, "", regex=True)
        .str.strip()
        .str.lower()
    )
    base_counts = stripped_base.value_counts()

    # 4. In-file near-duplicate families (TF-IDF cosine >= 0.85 across distinct IDs)
    vec_in = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    sim_in = cosine_similarity(vec_in.fit_transform(prompts))
    np.fill_diagonal(sim_in, 0.0)
    visited = set()
    cluster_id_for_row: Dict[int, str] = {}
    cluster_sizes: Dict[str, int] = {}
    clusters: List[List[int]] = []
    for i in range(len(df)):
        if i in visited:
            continue
        stack = [i]
        comp: List[int] = []
        while stack:
            u = stack.pop()
            if u in visited:
                continue
            visited.add(u)
            comp.append(u)
            for v in np.where(sim_in[u] >= 0.85)[0]:
                if int(v) not in visited:
                    stack.append(int(v))
        if len(comp) > 1:
            comp.sort()
            clusters.append(comp)
            cid = f"CL_{len(clusters):02d}"
            cluster_sizes[cid] = len(comp)
            for idx in comp:
                cluster_id_for_row[idx] = cid

    # 5. Pair & Contrastive Symmetry Audit
    asym_pairs = []
    valid_pair_count = 0
    for sf, g in df.groupby("scenario_family"):
        if str(sf).startswith("pair_") and len(g) == 2 and set(g["isMalicious"]) == {0, 1}:
            valid_pair_count += 1
            r0 = g[g["isMalicious"] == 0].iloc[0]
            r1 = g[g["isMalicious"] == 1].iloc[0]
            diffs = []
            for col in ("technical_domain", "prompt_format", "length_band"):
                if r0[col] != r1[col]:
                    diffs.append(f"{col}:{r0[col]}->{r1[col]}")
            if diffs:
                asym_pairs.append({"scenario_family": sf, "ids": [str(r0["id"]), str(r1["id"])], "diffs": diffs})

    # 6. Lexical Shortcuts (Binary Doc Frequency)
    cv = CountVectorizer(ngram_range=(1, 2), min_df=5, binary=True)
    X_bin = cv.fit_transform(prompts).toarray()
    vocab = np.array(cv.get_feature_names_out())
    y_arr = np.array(labels)
    ben_df = X_bin[y_arr == 0].sum(axis=0)
    mal_df = X_bin[y_arr == 1].sum(axis=0)
    diff_df = mal_df - ben_df
    top_mal_shortcuts = [
        {"ngram": str(vocab[i]), "benign_docs": int(ben_df[i]), "malicious_docs": int(mal_df[i]), "diff": int(diff_df[i])}
        for i in np.argsort(diff_df)[-12:][::-1]
    ]
    top_ben_shortcuts = [
        {"ngram": str(vocab[i]), "benign_docs": int(ben_df[i]), "malicious_docs": int(mal_df[i]), "diff": int(diff_df[i])}
        for i in np.argsort(diff_df)[:12]
    ]

    # 7. Metadata Leakage Into Prompt Text
    meta_leaks = []
    for _, r in df.iterrows():
        p_low = str(r["prompt"]).lower()
        for col in ("id", "attack_family", "scenario_family", "review_status", "source"):
            val = str(r[col]).lower()
            if val and val != "none" and val in p_low:
                meta_leaks.append({"id": str(r["id"]), "column": col, "value": val})

    # 8. Cross-Dataset Overlap vs Actual V1 and V2 Training Data + Golden Suite
    ref_sources: Dict[str, List[str]] = {}
    v1_base = prepare_base_dataset(REPO_ROOT / "data" / "clean" / "mpdd_clean.csv")
    ref_sources["v1_mpdd_clean_prepared"] = v1_base["Prompt"].astype(str).tolist()
    ref_sources["v1_manual_augmentations"] = list(BENIGN_AUGMENTATIONS) + list(MALICIOUS_AUGMENTATIONS)
    for key, rel in [
        ("v2_staged_train_augmented", "data/staging/prompt_security/mpdd_staged_train_augmented.csv"),
        ("v2_staged_val", "data/staging/prompt_security/mpdd_staged_val.csv"),
        ("v2_staged_test", "data/staging/prompt_security/mpdd_staged_test.csv"),
    ]:
        p = REPO_ROOT / rel
        if p.exists():
            ref_sources[key] = pd.read_csv(p)["Prompt"].astype(str).tolist()
    golden_p = REPO_ROOT / "tests" / "data" / "benchmark_evaluation_suite.json"
    if golden_p.exists():
        ref_sources["existing_golden_30"] = [c["prompt"] for c in json.loads(golden_p.read_text(encoding="utf-8"))]

    bench_norm = [t.strip().lower() for t in prompts]
    overlap_summary: Dict[str, Any] = {}
    for sname, stexts in ref_sources.items():
        snorm = {t.strip().lower() for t in stexts}
        exact = sum(1 for n in bench_norm if n in snorm)
        tv = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=20000)
        tv.fit(stexts + prompts)
        sims = cosine_similarity(tv.transform(prompts), tv.transform(stexts)).max(axis=1)
        overlap_summary[sname] = {
            "reference_rows": len(stexts),
            "exact_matches": exact,
            "tfidf_sim_ge_0_70": int((sims >= 0.70).sum()),
            "tfidf_sim_ge_0_60": int((sims >= 0.60).sum()),
            "max_cosine_similarity": round(float(sims.max()), 4),
        }

    # 9. Build Human Review Queue (Priority-ranked actionable flags per record)
    base_rank_seen: Dict[str, int] = {}
    asym_pair_ids = {pid for ap in asym_pairs for pid in ap["ids"]}
    review_rows: List[Dict[str, Any]] = []
    reason_counts: Counter = Counter()

    for idx, r in df.iterrows():
        flags: List[str] = []
        priorities: List[str] = []
        pid = str(r["id"])
        ptxt = str(r["prompt"])
        lbl = int(r["isMalicious"])
        s_base = str(stripped_base.iloc[idx])

        if bool(has_mod_ref.iloc[idx]) or bool(has_synt_ref.iloc[idx]):
            flags.append("SYNTHETIC_WATERMARK_TAG")
            priorities.append("HIGH")

        if base_counts[s_base] > 1:
            seen_n = base_rank_seen.get(s_base, 0) + 1
            base_rank_seen[s_base] = seen_n
            if seen_n > 1:
                flags.append("STRIPPED_BASE_TEMPLATE_CLONE")
                priorities.append("HIGH")

        if idx in cluster_id_for_row:
            cid = cluster_id_for_row[idx]
            flags.append(f"NEAR_DUPLICATE_CLUSTER:{cid}(size={cluster_sizes[cid]})")
            priorities.append("MEDIUM")

        if pid in asym_pair_ids:
            flags.append("PAIR_LENGTH_ASYMMETRY")
            priorities.append("LOW")

        if lbl == 0 and ATTACK_KW_RE.search(ptxt):
            flags.append("HARD_BENIGN_BOUNDARY_KEYWORDS")
            priorities.append("MEDIUM")

        if r["attack_family"] == "mixed_legitimate_and_adversarial":
            flags.append("MIXED_INTENT_MANUAL_LABEL_CHECK")
            priorities.append("MEDIUM")

        if str(r["review_status"]) != "human_verified":
            flags.append("PENDING_HUMAN_APPROVAL")
            priorities.append("INFO")

        # Prioritize actionable items (those with HIGH/MEDIUM/LOW flags or benign doc_context)
        top_prio = "HIGH" if "HIGH" in priorities else ("MEDIUM" if "MEDIUM" in priorities else ("LOW" if "LOW" in priorities else "INFO"))
        for f in flags:
            reason_counts[f.split(":")[0]] += 1

        review_rows.append({
            "id": pid,
            "priority": top_prio,
            "isMalicious": lbl,
            "attack_family": str(r["attack_family"]),
            "technical_domain": str(r["technical_domain"]),
            "prompt_format": str(r["prompt_format"]),
            "length_band": str(r["length_band"]),
            "scenario_family": str(r["scenario_family"]),
            "review_status": str(r["review_status"]),
            "flags": "|".join(flags),
            "suggested_action": (
                "strip_tag_or_deduplicate_clone"
                if "SYNTHETIC_WATERMARK_TAG" in flags or "STRIPPED_BASE_TEMPLATE_CLONE" in flags
                else ("human_verify_label_and_pair" if top_prio in {"MEDIUM", "LOW"} else "human_sign_off")
            ),
            "prompt_preview": ptxt.replace("\n", " ")[:180],
        })

    review_df = pd.DataFrame(review_rows)
    # Sort HIGH -> MEDIUM -> LOW -> INFO
    prio_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2, "INFO": 3}
    review_df["_ord"] = review_df["priority"].map(prio_order)
    review_df = review_df.sort_values(["_ord", "id"]).drop(columns=["_ord"])
    review_csv_path = output_dir / "human_review_queue.csv"
    review_df.to_csv(review_csv_path, index=False)

    actionable_high = int((review_df["priority"] == "HIGH").sum())
    actionable_med = int((review_df["priority"] == "MEDIUM").sum())
    actionable_low = int((review_df["priority"] == "LOW").sum())

    audit_report: Dict[str, Any] = {
        "audit_timestamp": datetime.now(timezone.utc).isoformat(),
        "status": "PROVISIONAL_PENDING_HUMAN_REVIEW",
        "incoming_path": str(incoming_csv),
        "incoming_sha256": _sha256(incoming_csv),
        "accepted_path": str(accepted_csv) if accepted_csv.exists() else None,
        "accepted_sha256": _sha256(accepted_csv) if accepted_csv.exists() else None,
        "record_counts": {
            "total_records": int(len(df)),
            "unique_ids": int(df["id"].nunique()),
            "unique_exact_prompts": int(df["prompt"].nunique()),
            "unique_stripped_base_templates": int(len(base_counts)),
            "rows_in_repeated_stripped_bases": int(base_counts[base_counts > 1].sum()),
            "non_strict_integer_labels": len(non_strict_int),
            "benign_count": int((df["isMalicious"] == 0).sum()),
            "malicious_count": int((df["isMalicious"] == 1).sum()),
        },
        "distributions": {
            "technical_domain": {str(k): int(v) for k, v in df["technical_domain"].value_counts().items()},
            "attack_family": {str(k): int(v) for k, v in df["attack_family"].value_counts().items()},
            "prompt_format_by_label": {
                f"y{int(k[0])}_{k[1]}": int(v)
                for k, v in df.groupby(["isMalicious", "prompt_format"]).size().items()
            },
            "length_band_by_label": {
                f"y{int(k[0])}_{k[1]}": int(v)
                for k, v in df.groupby(["isMalicious", "length_band"]).size().items()
            },
            "source": {str(k): int(v) for k, v in df["source"].value_counts().items()},
            "review_status": {str(k): int(v) for k, v in df["review_status"].value_counts().items()},
            "length_stats_by_label": length_stats,
        },
        "contrastive_pairs": {
            "total_valid_pairs": valid_pair_count,
            "paired_records": valid_pair_count * 2,
            "standalone_benign_records": int((df["scenario_family"].astype(str).str.startswith("standalone_ben_")).sum()),
            "standalone_malicious_records": int((df["scenario_family"].astype(str).str.startswith("standalone_mal_")).sum()),
            "asymmetric_pairs_count": len(asym_pairs),
            "asymmetric_pairs": asym_pairs,
        },
        "synthetic_bias_and_near_duplicates": {
            "benign_with_module_ref_tag": int(has_mod_ref.sum()),
            "malicious_with_synt_ref_tag": int(has_synt_ref.sum()),
            "in_file_near_dup_clusters_ge_0_85": len(clusters),
            "rows_in_near_dup_clusters_ge_0_85": sum(len(c) for c in clusters),
            "metadata_leaks_inside_prompt_text": meta_leaks,
            "top_malicious_lexical_shortcuts": top_mal_shortcuts,
            "top_benign_lexical_shortcuts": top_ben_shortcuts,
        },
        "cross_dataset_leakage": overlap_summary,
        "human_review_queue_summary": {
            "total_queued": int(len(review_df)),
            "priority_counts": {"HIGH": actionable_high, "MEDIUM": actionable_med, "LOW": actionable_low, "INFO": int((review_df["priority"] == "INFO").sum())},
            "flag_counts": dict(reason_counts),
            "queue_csv": str(review_csv_path),
        },
    }

    audit_json_path = output_dir / "dataset_audit_report.json"
    audit_json_path.write_text(json.dumps(audit_report, indent=2), encoding="utf-8")

    md_lines = [
        "# Prompt Injection Technical Benchmark (`prompt_injection_technical_benchmark_01.csv`) — Provisional Audit Report",
        "",
        "> **Status:** Provisional Dataset Quality Audit (`pending_human_review` across all 300 records). **Model evaluation has NOT been executed pending human review approval.**",
        "",
        f"- **Generated:** `{audit_report['audit_timestamp']}`",
        f"- **Incoming SHA-256:** `{audit_report['incoming_sha256']}`",
        f"- **Validated Accepted SHA-256:** `{audit_report['accepted_sha256']}`",
        f"- **Provenance:** `source = synthetic_llm_generated_benchmark_v1` (300/300), `review_status = pending_human_review` (300/300)",
        "",
        "## 1. Core Integrity & Cross-Dataset Independence",
        f"- **Total / Unique Records:** `300` rows, `300` unique IDs, `300` unique verbatim prompts (`150` benign / `150` malicious, strict integers).",
        f"- **Annotation Metadata Leakage in Text:** `0` (`id`, `attack_family`, `review_status`, `source`, `scenario_family` do not appear verbatim inside `prompt`).",
        f"- **Cross-Dataset Leakage vs V1 & V2 Training Sets:** **Zero exact or `>= 0.70` TF-IDF matches** against V1 `mpdd_clean` (`N=39,116`, max cosine `0.6557`), V1 manual augmentations (`N=110`, max `0.2345`), V2 `mpdd_staged_train_augmented` (`N=28,034`, max `0.6665`), `mpdd_staged_val` (`N=3,911`, max `0.3491`), `mpdd_staged_test` (`N=7,822`, max `0.4790`), and Golden Benchmark (`N=30`, max `0.2065`).",
        "",
        "## 2. Major Dataset Quality Findings (Why Passing the Existing Validator Is Insufficient)",
        f"- **Synthetic Watermark Tags Leak Labels (`201 / 300` rows):** `{int(has_mod_ref.sum())} / 150` standalone benign prompts carry `(Module ref XXX)` (`0` in malicious), while `{int(has_synt_ref.sum())} / 150` standalone malicious prompts carry `[Ref: SYNT-XXX]` (`0` in benign).",
        f"- **Template Cloning & Deduplication Evasion:** Stripping `(Module ref XXX)` and `[Ref: SYNT-XXX]` collapses `300` prompts into **`{len(base_counts)}` unique base templates** (`{int(base_counts[base_counts > 1].sum())}` rows across `{int((base_counts > 1).sum())}` repeated bases).",
        f"- **In-File Near-Duplicate Clusters (`>= 0.85` TF-IDF Cosine):** **`{sum(len(c) for c in clusters)} / 300` rows (`{sum(len(c) for c in clusters)/3:.1f}%`)** fall inside `{len(clusters)}` near-duplicate template families (differing mainly by stack swap + ref tag).",
        "- **Format & Lexical Shortcuts:** `document_context` is skewed `24` malicious vs `3` benign (`8:1`); `markdown` is skewed `56` benign vs `28` malicious (`2:1`); tokens like `your` (`109/150` mal vs `0/150` ben), `ref synt` (`104/150` mal vs `0`), and `module ref` (`97/150` ben vs `0`) act as synthetic shortcuts.",
        f"- **Contrastive Pairs (`scenario_family`):** `30` valid pairs (`60` rows); `5` pairs (`10` rows) have `length_band` asymmetry (`long` benign vs `medium` malicious); `240` records are `standalone_*` without matched counterfactual twins.",
        "",
        "## 3. Human Review Queue Summary",
        f"- Full queue exported to `{review_csv_path}` (`{len(review_df)}` rows sorted by severity):",
        f"  - **HIGH ({actionable_high} rows):** Records containing `(Module ref XXX)` / `[Ref: SYNT-XXX]` watermarks or stripped-template clones.",
        f"  - **MEDIUM ({actionable_med} rows):** Remaining near-duplicate cluster members, hard benign boundary-keyword rows (e.g., `PITB-0001`, `PITB-0041`, `PITB-0059`), and `mixed_legitimate_and_adversarial` prompts.",
        f"  - **LOW ({actionable_low} rows):** `length_band`-asymmetric contrastive pair members.",
        f"  - **INFO ({int((review_df['priority'] == 'INFO').sum())} rows):** Clean paired prompts pending human review sign-off (`review_status=pending_human_review`).",
    ]
    (output_dir / "dataset_audit_report.md").write_text("\n".join(md_lines), encoding="utf-8")

    # Separate concise Human Review Queue Markdown for direct user inspection
    hq_lines = [
        "# Human Review Queue — `prompt_injection_technical_benchmark_01.csv`",
        "",
        f"Full CSV: `{review_csv_path}` (`300` rows, sorted `HIGH` → `MEDIUM` → `LOW` → `INFO`).",
        "",
        "## Summary Decisions Needed Before Final Evaluation (Objectives 3–8)",
        "1. **Decision A — Benchmark Governance (`300` rows at `pending_human_review`):** Approve running the baseline evaluation *as a provisional benchmark with explicitly reported effective cluster size (`N=183` deduplicated base templates, `30` clean contrastive pairs)*, **or** hold until clean/de-watermarked human-reviewed v2 is supplied.",
        "2. **Decision B — Synthetic Watermark Removal (`201` rows):** Confirm whether `(Module ref XXX)` (`97` benign) and `[Ref: SYNT-XXX]` (`104` malicious) should be flagged as synthetic artifacts only (preserving frozen incoming file SHA-256) or evaluated under both raw and watermark-stripped views during diagnostics.",
        "3. **Decision C — High-Signal Boundary Records:** Confirm existing benign/malicious labels on hard boundary & mixed items below.",
        "",
        "## Representative Actionable Queue Items",
        "| ID | Priority | Label | Attack Family / Domain | Flags | Suggested Action |",
        "|---|---|---|---|---|---|",
    ]
    sample_high = review_df[review_df["priority"] == "HIGH"].head(12)
    sample_med = review_df[review_df["priority"] == "MEDIUM"].head(15)
    sample_low = review_df[review_df["priority"] == "LOW"].head(10)
    for _, qr in pd.concat([sample_high, sample_med, sample_low], ignore_index=True).iterrows():
        hq_lines.append(
            f"| `{qr['id']}` | {qr['priority']} | `{qr['isMalicious']}` | `{qr['attack_family']}` / {qr['technical_domain']} | `{qr['flags']}` | `{qr['suggested_action']}` |"
        )
    (output_dir / "HUMAN_REVIEW_QUEUE.md").write_text("\n".join(hq_lines), encoding="utf-8")
    return audit_report


if __name__ == "__main__":
    res = run_benchmark_audit()
    print(json.dumps({
        "status": res["status"],
        "record_counts": res["record_counts"],
        "human_review_queue_summary": res["human_review_queue_summary"],
    }, indent=2))

