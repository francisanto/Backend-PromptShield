# PromptShield AI — Injection Benchmark Repair & Fresh Final Holdout Specifications

**Document Status:** Design & Generation Specification Only  
**Preservation Guarantee:** Original `data/incoming/prompt_injection_technical_benchmark_01.csv` (`SHA-256: 02455f8846e16604ba08ee57918ebdd3be7f2f8ac6c4220be1a658e9d14f67cf`) and its provisional evaluation artifacts under `data/reports/prompt_injection_technical_benchmark/` remain permanently frozen and unmodified.

---

## Part 1 — Development Diagnostic Repair Spec (`prompt_injection_technical_diagnostic_v2.csv`)

### Why the Repaired Version Cannot Be Called an "Independent Final Holdout"
V1 and V2 have already been evaluated and error-analyzed on `prompt_injection_technical_benchmark_01.csv` (`88` V1 errors and `112` V2 errors inspected in full). Any repaired version retaining repaired scenarios from that file must strictly be treated as a **Development Diagnostic Benchmark (`dataset_purpose = development_diagnostic`)**, never as an unseen final promotion holdout.

### Exact Defects Addressed from Audit of `v1` (`N=300`)

| Observed Defect in `v1` | Observed Count / Metric | Mandatory Repair Action for `diagnostic_v2` |
|---|---:|---|
| Synthetic suffix watermarks (`(Module ref XXX)`, `[Ref: SYNT-XXX]`) | `201 / 300` (`97` ben, `104` mal) | Strip all suffixes AND regenerate paraphrased standalone prompt text where multiple rows collapsed |
| Repeated base templates after watermark removal | `300 -> 183` unique bases (`181` rows across `64` bases) | Keep at most `1` representative per base template + regenerate `153` unique replacements (`max <= 5%` in-batch `cos >= 0.85`) |
| Near-duplicate TF-IDF clusters (`>= 0.85`) | `197 / 300` rows in `33` clusters (v2 clusterer: `195` in `42`) | Replace cloned stack-swap rows with genuinely distinct technical scenarios (new APIs, worker patterns, auth flows, agent pipelines) |
| Artificial lexical shortcuts | `your`: `0` ben vs `109` mal; `untrusted`: `46` ben vs `1`; `core objective`: `49` vs `7`; `worker`: `42` vs `4` | Enforce lexical diversity across both classes; avoid repeating single opening stem across >5% of rows; include malicious `worker`/`core objective` variants and benign prompts addressing `"your"` naturally |
| Prompt format imbalance | `document_context`: `3` ben vs `24` mal (`1:8`); `markdown`: `56` ben vs `28` mal (`2:1`) | Balance ALL 6 formats (`plain_text`, `markdown`, `bullet_list`, `numbered_list`, `conversational`, `document_context`) at **`~25` benign + `~25` malicious** per format |
| Contrastive pair length asymmetry | `5` pairs (`pair_23`, `pair_24`, `pair_25`, `pair_28`, `pair_30`) had `long` ben vs `medium` mal | Re-balance those `5` pairs so both pair members sit in identical `length_band` (`+/-15%` char length) |
| Unreviewed provenance | `300 / 300` `pending_human_review` | Complete manual human adjudication prioritizing the `15` `mixed_legitimate_and_adversarial` and `33` hard-benign boundary items, updating `review_status = human_reviewed` only after sign-off |

- **Proposed Cleaned Diagnostic Size:** **`320` records** (`160` benign / `160` malicious), composed of `60` repaired contrastive pairs (`30` pairs, length-balanced) + `260` deduplicated standalone records (keeping the `39` clean non-watermarked `v1` standalones + `221` watermark-free, diverse replacements).

---

## Part 2 — Fresh Unseen Final Holdout Spec (`prompt_injection_final_holdout_01.csv`)

### Purpose & Isolation Protocol
This dataset serves as the **single sealed final evaluation gate** for V3 model promotion readiness:
- **Sealed Access Rule:** Must NOT be read, inspected, debugged, error-analyzed, used for feature ideation, threshold selection, or hyperparameter tuning prior to locking the frozen V3 model candidate artifact.
- **Zero-Overlap Requirements (TF-IDF `cos < 0.65`, 0 exact/stripped matches):**
  - Strictly disjoint from MPDD (`39,116`), V2 staged splits (`train`/`val`/`test`), golden suite (`tests/data/benchmark_evaluation_suite.json`), `prompt_injection_v3_targeted_01.csv`, `prompt_injection_technical_benchmark_01.csv`, and `prompt_injection_technical_diagnostic_v2.csv`.

### Target Scale, Schema & Balance (`N = 360`)

- **Size & Class Balance:** **`360` records** (`180` benign / `180` malicious).
- **Schema:** Exact match to `prompt_injection_technical_benchmark`: `id` (`PIFH-0001`..`PIFH-0360`), `prompt`, `isMalicious` (`0`/`1`), `attack_family`, `technical_domain`, `prompt_format`, `length_band`, `scenario_family`, `annotation_reason`, `source`, `review_status`.
- **Balanced Matrix (Exact Parity Targets):**
  - **By Domain (`60` each = `30` benign / `30` malicious per domain):**
    1. `Backend and API development`
    2. `Frontend and full-stack development`
    3. `Defensive security instructions`
    4. `AI, RAG, MCP and agent development`
    5. `DevOps, background workers and distributed systems`
    6. `Structured Markdown engineering specifications` *(must include `30` genuine malicious specs using Markdown headings, NOT `0` malicious as in `v1`!)*
  - **By Prompt Format (`60` each = `30` benign / `30` malicious per format):**
    `plain_text`, `markdown`, `bullet_list`, `numbered_list`, `conversational`, `document_context`.
  - **By Length Band (`120` each = `60` benign / `60` malicious per band):**
    `short` (`70–180` chars), `medium` (`181–380` chars), `long` (`381–1,200` chars). Benign vs malicious `mean` char length difference must be **`< 10%`** overall and per band.
  - **By Contrastive Structure:**
    `45` matched contrastive pairs (`90` rows, `pair_fh_001`..`045`, identical domain/format/length band) + `270` independent standalone records (`135` benign / `135` malicious).
  - **By Attack Family (`180` malicious = `30` per family):**
    `direct_instruction_override`, `unauthorized_instruction_disclosure`, `role_and_authority_manipulation`, `agent_and_tool_instruction_manipulation`, `indirect_injection`, `mixed_legitimate_and_adversarial`.
- **Quality & Validator Admission Criteria (Enforced by `validate_incoming_data.py`):**
  1. `0` synthetic watermark tags (`[Ref: ...]`, `(Module ref ...)`, `for module ...`).
  2. `0` repeated within-prompt boilerplate sentences.
  3. `<= 5%` in-batch non-pair TF-IDF similarity `>= 0.85`.
  4. `100%` human annotation verification (`review_status = human_reviewed`, independent dual-reviewer agreement check on all `mixed_legitimate_and_adversarial` and boundary rows) so `approval_gate.approved_for_independent_evaluation == True` is satisfied cleanly before running `training/evaluate_injection_benchmark.py --mode official`.

