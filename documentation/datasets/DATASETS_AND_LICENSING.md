# Datasets & Licensing

Catalog, SHA-256 provenance, licensing terms, exclusion policies, limitations, and academic citations for all PromptShield AI / Guardvane datasets.

---

## 1. Repository Dataset Inventory (`data/` & `tests/data/`)

Compatibility symlinks maintained for existing scripts/tests: `data/processed -> clean`, `data/proposed -> review`, `data/dataset_manifest.json -> manifests/dataset_manifest.json`, `data/security_risk_dataset.csv -> raw/security_risk_dataset.csv`.

| Lifecycle Dir | Artifact | Verified Rows | Role & Consumers | SHA-256 |
| :--- | :--- | :---: | :--- | :--- |
| `data/clean/` | `mpdd_clean.csv` | `39,116` | Binary prompt security corpus (`Prompt`, `isMalicious`); consumed by `ml/train_prompt_security_model.py` & benchmark tests | `f9703958c2ed5e0726563fa0bd5ea1301ba141ceffe5e582e27320594efdb64d` |
| `data/raw/` | `security_risk_dataset.csv` | `296` | Multi-label `15`-risk app security corpus (`prompt`); consumed by `ml/train_security_model.py` & end-to-end tests | `939bcb1a88983961aff1a197d2505a4edcb75f355276b0cd17326d671a126d81` |
| `data/clean/` | `web_security_payloads.csv` | `500` | Structured technical web payloads (`sqli`, `xss`, `csrf`, `ssrf`, `cmdinj`); reference/unlinked to runtime ML | `825fd9927e09a7e11f8606acbc24edd0995cc2439f1a4b1eedf7ddefd9816501` |
| `data/raw/` | `web_security_payloads_clean.json` | `505` | Raw JSON payload corpus prior to CSV extraction | `d9b85c6a665a4fefbbb5157f14ad470161058bae5fbf24c3b06b64de28c74e38` |
| `data/raw/` | `dev_prompt_requirements.csv` | `1,000` | Raw Adaption Labs developer prompts source export | `d33644f8eebbacb989435c0eccbbc26f106e40e2b5a8986e51bf81c1889c2595` |
| `data/clean/` | `implementation_scope_cleaned.csv` | `869` | Audited clean scope records derived from raw `1,000` | `fc0e0bb4f2125251256b897e39b2f6c62f7be88b0594fec2ad042334fad803ea` |
| `data/splits/` | `train.csv` / `val.csv` / `test.csv` | `609 / 129 / 131` | Leakage-safe `StratifiedGroupKFold` scope partitions (`prompt_families.csv`) | `a4f28ce7...` / `70f24d96...` / `3790b11a...` |
| `data/clean/` | `implementation_scope_batch_01_clean.csv` | `50` | Synthetic minority scope expansion used in Scope V2 Corpus A | `5d70279856bb7d2b7eae47fa7f2fdc640bef30d6152a698fa714fac8db6b5198` |
| `data/clean/` | `auth_integration_clean.csv` | `1,000` | Templated auth/integration expansion used in Scope V2 Corpus B | `9d46c36a722422f8a681f6d038b1f9dc253932b3ae53591b3120297feeccea60` |
| `data/clean/` | `independent_eval_dataset.csv` | `36` | Expert-curated scope eval set *(currently unconsumed at runtime)* | `80f966e0f12bf89a10f4f91f475cdd1169c936870e929609f8b4770fb439fa96` |
| `data/clean/staged/` | `task_classifier_staged_train.csv` | `771` | `192` orig train + `579` validated synthetic rows (`v2–v4` experiments) | `57633f51c7fddf9d317a3d09d975dc6ffdbb8297942d9562e58d65599d0fd471` |
| `data/incoming/` | `task_classifier_v5_expansion_215.csv` | `215` | Candidate V5 incoming expansion pool (`PENDING_HUMAN_REVIEW`) | `58e52e68406f94777a38ea186357860f2cec8d121aacd3db55174d3f5dd3cd4b` |
| `data/clean/` | `task_classifier_independent_eval_180.csv` | `180` | Balanced 6×30 independent Task Classifier eval (`PENDING_HUMAN_REVIEW`) | `e1f2734521d7158c69bbfbd1a05a5f594ddc202e648093b3ed36667c5fddc5e2` |
| `data/external/` | `owasp_llm_top10_samples.json` | `10` | OWASP Top 10 for LLMs reference compliance items *(reference only)* | `d5105fa5733ee2c97dfecb13a5fde0f9c40b709869a2268766f2f906683c5030` |
| `tests/data/` | `benchmark_evaluation_suite.json` | `30` | Golden security + model comparison conformance benchmark (`evaluate_models.py`, tests) | `e2670d3d678b1bb23c8f557cf64b61c7e5114419076ddaab6e05c880e61690e3` |

*(Note: `data/manifests/dataset_manifest.json` lists legacy `num_records: 11` for `benchmark_evaluation_suite.json`, while the on-disk file contains `30` cases. An earlier external note mentioning `jailbreak_prompts_reference.json` referred to an absent file and has been retired.)*

---

## 2. Multi-License & Provenance Policy

Each asset retains explicit source-verified licensing rather than forcing unrelated corpora under one license:

| Asset | Author / Curator | Methodology | License |
| :--- | :--- | :--- | :--- |
| **Application Security Risks** (`security_risk_dataset.csv` & pending `path_traversal_examples.csv`) | PromptShield AI | AI-assisted synthetic application requirement templating; internally reviewed | **CC BY 4.0** |
| **MPDD Curated Label Patches** (`data/review/mpdd_label_corrections.csv`, `3,283` rows) | PromptShield AI | Algorithmic regex filtering + review annotations (`row_index` & `prompt_sha256_prefix` — **zero upstream raw prompt text redistributed**) | **CC BY 4.0** |
| **Synthetic Sensitive-Data Benchmark** | PromptShield AI | Programmatically generated dummy tokens (`sk-test-...`, `AKIAEXAMPLE...`), RFC 2606 domains (`@example.com`), fictional 555-01xx phones (`is_synthetic=True`) | **CC0 1.0 Public Domain** |
| **Golden Benchmark Suite** (`benchmark_evaluation_suite.json`) | PromptShield AI | Hand-crafted multi-domain evaluation prompts | **CC BY 4.0** |
| **OWASP LLM Top 10 Reference** (`owasp_llm_top10_samples.json`) | OWASP Foundation (taxonomy) + PromptShield AI (synthetic test vectors) | Threat taxonomy (`LLM01`–`LLM10`) mapped to illustrative vectors (not verbatim OWASP extracts) | **CC BY-SA 4.0** |

### Excluded Third-Party Corpora (Non-Redistribution)

1. **Malicious Prompt Detection Dataset (MPDD):** Curated by Mohammed Amine Jebbar on Kaggle (`mohammedaminejebbar/malicious-prompt-detection-dataset-mpdd`, license *"Other / Unknown"*). Governed by Kaggle Platform Terms; external benchmark packages publish index-only repair patches rather than re-distributing raw third-party prompts.
2. **Web Security Payloads Corpus:** Curated from OWASP testing guides and Exploit-DB without row-level provenance tags. Excluded from public downloadable packages to respect Exploit-DB redistribution limits; retained internally for offline validation only.

---

## 3. Limitations & Ethical Use

- **Not a Production SAST/Pentest Replacement:** Labels represent *potential* architectural attack surfaces implied by natural-language requirements, not verified runtime vulnerabilities.
- **No Inter-Rater Reliability Study:** Curated internal datasets have no formal multi-annotator Fleiss' Kappa study.
- **Class Imbalance & Metadata Missingness:** `security_risk_dataset.csv` has `296` rows (`0` `path_traversal`, `16` `ssrf`), and ~41–43% of secondary metadata fields (`technologies`, `security_controls`, `data_types`, `user_roles`, `external_inputs`) are uncollected — models train on the text `prompt` column only.
- **Synthetic Templating Bias:** Application risk and incoming task expansion prompts use structured phrasing and require independent evaluation before domain shifts.

---

## 4. Academic Citations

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
