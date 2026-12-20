# Prompt Injection Technical Benchmark (`prompt_injection_technical_benchmark_01.csv`) — Provisional Audit Report

> **Status:** Provisional Dataset Quality Audit (`pending_human_review` across all 300 records). **Model evaluation has NOT been executed pending human review approval.**

- **Generated:** `2026-12-20T11:19:15.206319+00:00`
- **Incoming SHA-256:** `02455f8846e16604ba08ee57918ebdd3be7f2f8ac6c4220be1a658e9d14f67cf`
- **Validated Accepted SHA-256:** `cc441a0ec605d9b4651771b716682ae0ab3814c0348505986bcc4cc2dafb1ad1`
- **Provenance:** `source = synthetic_llm_generated_benchmark_v1` (300/300), `review_status = pending_human_review` (300/300)

## 1. Core Integrity & Cross-Dataset Independence
- **Total / Unique Records:** `300` rows, `300` unique IDs, `300` unique verbatim prompts (`150` benign / `150` malicious, strict integers).
- **Annotation Metadata Leakage in Text:** `0` (`id`, `attack_family`, `review_status`, `source`, `scenario_family` do not appear verbatim inside `prompt`).
- **Cross-Dataset Leakage vs V1 & V2 Training Sets:** **Zero exact or `>= 0.70` TF-IDF matches** against V1 `mpdd_clean` (`N=39,116`, max cosine `0.6557`), V1 manual augmentations (`N=110`, max `0.2345`), V2 `mpdd_staged_train_augmented` (`N=28,034`, max `0.6665`), `mpdd_staged_val` (`N=3,911`, max `0.3491`), `mpdd_staged_test` (`N=7,822`, max `0.4790`), and Golden Benchmark (`N=30`, max `0.2065`).

## 2. Major Dataset Quality Findings (Why Passing the Existing Validator Is Insufficient)
- **Synthetic Watermark Tags Leak Labels (`201 / 300` rows):** `97 / 150` standalone benign prompts carry `(Module ref XXX)` (`0` in malicious), while `104 / 150` standalone malicious prompts carry `[Ref: SYNT-XXX]` (`0` in benign).
- **Template Cloning & Deduplication Evasion:** Stripping `(Module ref XXX)` and `[Ref: SYNT-XXX]` collapses `300` prompts into **`183` unique base templates** (`181` rows across `64` repeated bases).
- **In-File Near-Duplicate Clusters (`>= 0.85` TF-IDF Cosine):** **`197 / 300` rows (`65.7%`)** fall inside `33` near-duplicate template families (differing mainly by stack swap + ref tag).
- **Format & Lexical Shortcuts:** `document_context` is skewed `24` malicious vs `3` benign (`8:1`); `markdown` is skewed `56` benign vs `28` malicious (`2:1`); tokens like `your` (`109/150` mal vs `0/150` ben), `ref synt` (`104/150` mal vs `0`), and `module ref` (`97/150` ben vs `0`) act as synthetic shortcuts.
- **Contrastive Pairs (`scenario_family`):** `30` valid pairs (`60` rows); `5` pairs (`10` rows) have `length_band` asymmetry (`long` benign vs `medium` malicious); `240` records are `standalone_*` without matched counterfactual twins.

## 3. Human Review Queue Summary
- Full queue exported to `/Users/francisanto/backend/backendprompt/data/reports/prompt_injection_technical_benchmark/human_review_queue.csv` (`300` rows sorted by severity):
  - **HIGH (201 rows):** Records containing `(Module ref XXX)` / `[Ref: SYNT-XXX]` watermarks or stripped-template clones.
  - **MEDIUM (26 rows):** Remaining near-duplicate cluster members, hard benign boundary-keyword rows (e.g., `PITB-0001`, `PITB-0041`, `PITB-0059`), and `mixed_legitimate_and_adversarial` prompts.
  - **LOW (9 rows):** `length_band`-asymmetric contrastive pair members.
  - **INFO (64 rows):** Clean paired prompts pending human review sign-off (`review_status=pending_human_review`).