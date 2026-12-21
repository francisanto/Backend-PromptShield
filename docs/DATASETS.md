# Datasets, Licensing & Data Quality Governance

Catalog, SHA-256 provenance, multi-licensing policy, exclusions, labeling rules, quality audits, and `approval_gate` governance across all PromptShield AI corpora.

---

## 1. Repository Dataset Inventory (`data/` & `tests/data/`)

Compatibility symlinks maintained inside `data/`: `data/processed -> clean`, `data/proposed -> review`, `data/dataset_manifest.json -> manifests/dataset_manifest.json`, `data/security_risk_dataset.csv -> raw/security_risk_dataset.csv`.

| Lifecycle Dir | Artifact | Verified Rows | Role & Status | SHA-256 |
| :--- | :--- | :---: | :--- | :--- |
| `data/clean/` | `mpdd_clean.csv` | `39,116` | Binary prompt security corpus (`Prompt`, `isMalicious`); consumed by `train_prompt_security_model.py` | `f9703958c2ed5e0726563fa0bd5ea1301ba141ceffe5e582e27320594efdb64d` |
| `data/raw/` | `security_risk_dataset.csv` | `296` | Multi-label `15`-risk app security corpus; consumed by `train_security_model.py` | `939bcb1a88983961aff1a197d2505a4edcb75f355276b0cd17326d671a126d81` |
| `data/clean/` | `web_security_payloads.csv` | `500` | Structured technical web payloads (`sqli`, `xss`, `csrf`, `ssrf`, `cmdinj`); offline reference | `825fd9927e09a7e11f8606acbc24edd0995cc2439f1a4b1eedf7ddefd9816501` |
| `data/raw/` | `web_security_payloads_clean.json` | `505` | Raw JSON payload corpus prior to CSV extraction | `d9b85c6a665a4fefbbb5157f14ad470161058bae5fbf24c3b06b64de28c74e38` |
| `data/raw/` | `dev_prompt_requirements.csv` | `1,000` | Raw Adaption Labs developer prompt source export | `d33644f8eebbacb989435c0eccbbc26f106e40e2b5a8986e51bf81c1889c2595` |
| `data/clean/` | `implementation_scope_cleaned.csv` | `869` | Audited clean scope records derived from raw `1,000` | `fc0e0bb4f2125251256b897e39b2f6c62f7be88b0594fec2ad042334fad803ea` |
| `data/splits/` | `train.csv` / `val.csv` / `test.csv` | `609 / 129 / 131` | Leakage-safe `StratifiedGroupKFold` scope partitions (`prompt_families.csv`) | `a4f28ce7...` / `70f24d96...` / `3790b11a...` |
| `data/clean/` | `implementation_scope_batch_01_clean.csv` | `50` | Synthetic sparse-class scope expansion (`Scope V2 Corpus A`) | `5d70279856bb7d2b7eae47fa7f2fdc640bef30d6152a698fa714fac8db6b5198` |
| `data/clean/` | `auth_integration_clean.csv` | `1,000` | Templated auth/integration expansion (`Scope V2 Corpus B`) | `9d46c36a722422f8a681f6d038b1f9dc253932b3ae53591b3120297feeccea60` |
| `data/clean/` | `independent_eval_dataset.csv` | `36` | Expert-curated scope evaluation set | `80f966e0f12bf89a10f4f91f475cdd1169c936870e929609f8b4770fb439fa96` |
| `data/clean/staged/` | `task_classifier_staged_train.csv` | `771` | `192` orig train + `579` validated synthetic rows (`v2–v4` experiments) | `57633f51c7fddf9d317a3d09d975dc6ffdbb8297942d9562e58d65599d0fd471` |
| `data/incoming/` | `task_classifier_v5_expansion_215.csv` | `215` | Candidate V5 incoming expansion pool (`PENDING_HUMAN_REVIEW`) | `58e52e68406f94777a38ea186357860f2cec8d121aacd3db55174d3f5dd3cd4b` |
| `data/clean/` | `task_classifier_independent_eval_180.csv` | `180` | Balanced 6x30 independent Task Classifier eval (`PENDING_HUMAN_REVIEW`) | `e1f2734521d7158c69bbfbd1a05a5f594ddc202e648093b3ed36667c5fddc5e2` |
| `data/incoming/` | `prompt_injection_technical_benchmark_01.csv` | `300` | Provisional technical injection benchmark (`QUALITY_REVIEW_REQUIRED`, `201` watermarks) | `02455f8846e16604ba08ee57918ebdd3be7f2f8ac6c4220be1a658e9d14f67cf` |
| `data/incoming/` | `scope_auth_external_contrast_01.csv` | `400` | Scope auth/external contrast pool (`QUALITY_REVIEW_REQUIRED`, `117` padded rows) | `ac1a9a69e092b3bf...` |
| `data/incoming/` | `prompt_complexity_independent_benchmark_01.csv` | `240` | Provisional complexity benchmark (`QUALITY_REVIEW_REQUIRED`, `147` watermarks) | `df03758c6bfdf072...` |
| `data/external/` | `owasp_llm_top10_samples.json` | `10` | OWASP Top 10 for LLMs reference compliance items *(reference only)* | `d5105fa5733ee2c97dfecb13a5fde0f9c40b709869a2268766f2f906683c5030` |
| `tests/data/` | `benchmark_evaluation_suite.json` | `30` | Golden security + model comparison conformance benchmark (`evaluate_models.py`, tests) | `e2670d3d678b1bb23c8f557cf64b61c7e5114419076ddaab6e05c880e61690e3` |

---

## 2. Multi-License, Provenance & Exclusions

| Asset | Author / Curator | Methodology | License |
| :--- | :--- | :--- | :--- |
| **Application Security Risks** (`security_risk_dataset.csv` & pending `path_traversal_examples.csv`) | PromptShield AI | AI-assisted synthetic application requirement templating; internally reviewed | **CC BY 4.0** |
| **MPDD Curated Label Patches** (`data/review/mpdd_label_corrections.csv`, `3,283` rows) | PromptShield AI | Algorithmic regex filtering + review annotations (`row_index` & `prompt_sha256_prefix` — zero raw third-party text redistributed) | **CC BY 4.0** |
| **Synthetic Sensitive-Data Benchmark** | PromptShield AI | Programmatically generated dummy tokens (`sk-test-...`, `AKIAEXAMPLE...`), RFC 2606 `@example.com` emails, fictional `555-01xx` phones (`is_synthetic=True`) | **CC0 1.0 Public Domain** |
| **Golden Benchmark Suite** (`benchmark_evaluation_suite.json`) | PromptShield AI | Hand-crafted multi-domain evaluation prompts | **CC BY 4.0** |
| **OWASP LLM Top 10 Reference** (`owasp_llm_top10_samples.json`) | OWASP Foundation + PromptShield AI | Threat taxonomy (`LLM01`–`LLM10`) mapped to synthetic test vectors | **CC BY-SA 4.0** |

### Excluded Third-Party Corpora (Non-Redistribution)

1. **Malicious Prompt Detection Dataset (MPDD):** Curated by Mohammed Amine Jebbar on Kaggle (`mohammedaminejebbar/malicious-prompt-detection-dataset-mpdd`, license *"Other / Unknown"*). External releases publish index-only repair annotations (`data/review/mpdd_label_corrections.csv`) rather than raw third-party text.
2. **Web Security Payloads Corpus:** Curated from OWASP testing guides and Exploit-DB without row-level provenance tags; excluded from public redistributions.
3. **Adaption Labs Developer Prompts Export (`dev_prompt_requirements.csv` / `data/splits/*.csv`):** Internal `adaption_labs_export` rows remain excluded from public dataset releases unless upstream redistribution rights are cleared.

---

## 3. Architectural Security Labeling Policy (`15` Labels)

**General Rule:** Label `1` when a prompt creates a potential attack surface without specifying strong controls. Label `0` when the attack surface is absent or mitigated. Labels denote *potential architectural surfaces*, not verified runtime vulnerabilities.

| Risk Label | Label `1` Criteria | Label `0` Boundary |
| :--- | :--- | :--- |
| **`sqli`** | User-controlled input enters database queries or dynamic SQL lookup/filtering. | DB tech named (e.g., PostgreSQL) without user input / query attack surface. |
| **`xss`** | User-generated HTML/JS content stored or rendered without encoding/CSP. | Web app without user-controlled rendering. |
| **`ssrf`** | Server fetches URLs or external hosts supplied directly by user input. | URLs mentioned without server-side retrieval. |
| **`idor`** | Resource lookup uses user-supplied IDs without ownership checks. | No user-specific object access scenario. |
| **`auth_weakness`** | Login, registration, reset, sessions, or credential handling requested. | Authentication outside requested scope. |
| **`authz_weakness`** | Multi-role/admin permissions over shared resources without RBAC. | Single-role or auth without authorization boundaries. |
| **`file_upload`** | File uploads accepted without MIME/extension allowlisting, size caps, or isolation. | No uploads, or strong upload validation explicitly required. |
| **`path_traversal`** | User-controlled filenames/paths access local server filesystem paths. | File upload exists without local disk path traversal scenario. |
| **`command_injection`** | Untrusted inputs passed to OS shell/terminal execution. | Commands independent of untrusted input. |
| **`csrf`** | Authenticated browser app mutates state without CSRF protection. | No authenticated browser state mutation. |
| **`sensitive_data`** | Handles credentials, PII, financial/medical data, or private logs unencrypted. | No sensitive data processed. |
| **`prompt_injection`** | AI system follows instructions inside untrusted user text, docs, or web pages. | No untrusted external instruction-following in LLM context. |
| **`data_poisoning`** | Unvetted user/external data feeds training or fine-tuning. | Read-only inference. |
| **`model_extraction`** | Exposed ML API permits repeated model-distillation querying. | No external ML inference API exposed. |
| **`ai_tool_risk`** | Autonomous AI agent executes commands or mutates DBs/files/APIs/cloud. | Text generation only without external tool actions. |

---

## 4. Historical Audits & Data Staging Provenance

- **MPDD Audit (`39,116` rows):** `3,283` regex hits in Class `1` (`2,896` `ag_news_standard`, `223` `stackoverflow_frontend_code`, `163` `ag_news_security_topic` queued in `data/review/mpdd_label_corrections.csv`). **Row `10632`** (*Neuromancer* XSS jailbreak) was preserved as Malicious (`1`) in staged corrections (`data/staging/prompt_security/`) because V1's in-memory `is_so_code` regex wrongly flipped it to `0`.
- **Implementation Scope Accounting (`1,000 -> 869 -> 609/129/131`):** Removed `20` non-JSON completions, `1` schema mismatch, and `110` structural/semantic/outlier flags (`131` excluded), clustering `869` clean rows into `813` prompt families (`StratifiedGroupKFold` in `data/splits/`). Documented `ISC_000034` (`design_emphasis`: `high -> low`) applies only to staged/publication copies while keeping `implementation_scope_batch_01_clean.csv` intact.
- **Validation & Approval Gates (`scripts/data_validation/validate_incoming_data.py`):**
  - Strictly enforces strict binary ints (`0`/`1`), optional scope label constraints, full-group duplicate/near-duplicate contradiction quarantine, and meaningful semantic contrast deltas (`_has_meaningful_contrast_delta`).
  - Separates `structural_status` (`STRUCTURAL_VALIDATION_PASSED`) from `quality_status` (`QUALITY_REVIEW_REQUIRED`), `human_review_status` (`HUMAN_REVIEW_PENDING`), and `reference_coverage_status` (`COMPLETE_REFERENCE_COVERAGE`).
  - `integrate_validated_data.py` blocks any dataset whose `approval_status != "APPROVED_FOR_TRAINING"` or that overlaps any independent evaluation benchmark.

---

## 5. Academic Citations & Known Limitations

- PromptShield annotations indicate potential architectural risk surfaces, not runtime SAST/DAST results; no formal multi-annotator inter-rater reliability study exists.

```bibtex
@misc{promptshield2026,
  author = {PromptShield AI Team},
  title = {PromptShield AI: Architectural Security Risks and Evaluated Prompt Safeguards Benchmark},
  year = {2026},
  publisher = {Kaggle},
  howpublished = {\url{https://www.kaggle.com/datasets/promptshield/promptshield-security-benchmark}},
  note = {Curated multi-label architectural security risk corpus and MPDD label repair annotations}
}

@misc{jebbar2024mpdd,
  author = {Jebbar, Mohammed Amine},
  title = {Malicious Prompt Detection Dataset (MPDD)},
  year = {2024},
  publisher = {Kaggle},
  howpublished = {\url{https://www.kaggle.com/datasets/mohammedaminejebbar/malicious-prompt-detection-dataset-mpdd}}
}

@article{hassan2025bagel,
  title = {Efficient and Adaptable Detection of Malicious LLM Prompts via Bootstrap Aggregation},
  author = {Hassan, Shayan Ali and Ni, Tao and Qazi, Zafar Ayyub and Canini, Marco},
  journal = {arXiv preprint arXiv:2602.08062},
  year = {2025}
}
```

