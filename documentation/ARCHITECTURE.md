# Repository Architecture & Directory Guide

This document describes the canonical directory structure of the PromptShield AI repository, detailing the specific role and purpose of each top-level folder and its subdirectories.

---

## Directory Overview

| Directory / Entrypoint | Primary Role & Use |
| :--- | :--- |
| `main.py` | FastAPI backend server exposing `/analyze`, `/models`, and `/compare-models`. |
| `cli.py`, `run_cli.sh` | Interactive Terminal Workspace for prompt security analysis and model comparison. |
| `workflow_cli.py`, `run_workflow_cli.sh` | Unified application workflow CLI integrating scope prediction, security audit, comparison, and prompt hardening. |
| `analyzers/` | Core analysis engines: prompt security, vulnerability analysis, implementation scope prediction, model & IDE comparison, and prompt optimization. |
| `optimizer/` | Modular rule definitions and prompt templates for deterministic prompt hardening. |
| `models/` | Canonical trained production model artifacts, ranker weights, compatibility symlinks, and Pydantic schemas. |
| `ml/` | Core ML training pipelines (`ml/train_*.py`), standalone application-risk inference, and unified JSON evaluation metrics (`ml/results/`). |
| `training/` | High-level model training orchestrators (`training/train_*.py`) and unified benchmark evaluation harness (`training/evaluate_models.py`). |
| `data/` | Canonical storage for raw, cleaned, staged, incoming, split, review, audit report, and manifest datasets. |
| `experiments/` | Reproducible ML experiment scripts, configurations, baseline/candidate models, error analysis CSVs, and evaluation reports. |
| `scripts/` | Dataset preparation, validation, integration, and audit reporting pipelines. |
| `documentation/` | Authoritative project documentation: Dataset Card, Data Sources & Licenses, and Repository Cleanup Report. |
| `tests/` | Automated Pytest suite covering unit, integration, API, CLI, benchmark, and end-to-end tests. |

---

## Detailed Folder Guide

### 1. `analyzers/` & `optimizer/`
Houses the analytical and deterministic optimization engines of PromptShield AI:
* `analyzers/prompt_analyzer.py`: Main entry point orchestrating prompt security, application vulnerability risk analysis, and sensitive data checks.
* `analyzers/prompt_security_analyzer.py`: Calibrated TF-IDF + Logistic Regression classifier detecting prompt injections and jailbreaks (`models/prompt_security/model.pkl`).
* `analyzers/implementation_scope_predictor.py`: Multi-target ML inference engine loading `models/implementation_scope/v2/` (with `v1` fallback) to predict primary scope, 6 architectural flags, complexity, design emphasis, and task intent.
* `analyzers/prompt_optimizer.py` & `optimizer/`: Deterministic prompt hardening rules and security templates preserving declared controls while mitigating risks.
* `analyzers/sensitive_data_detector.py`: Regex and Shannon entropy secret detector with automated redaction.
* `analyzers/ide_comparison/`: Scoring and comparison engine for AI coding assistants (Cursor, Windsurf, GitHub Copilot, Google Antigravity).
* `analyzers/model_comparison/`: Offline multi-criteria decision engine (WSM and TOPSIS) ranking foundation models using `models/task_classification/model.pkl`, exact/calibrated tokenizers, and cost calculators.
* `analyzers/prompt_understanding/`, `analyzers/security_requirements/`, `analyzers/vulnerability_detection/`: Domain subpackages for intent, controls extraction, and CWE surface detection.

---

### 2. `data/`
Houses all project datasets partitioned by lifecycle stage:
* `data/raw/`: Immutable original source datasets (`auth_integration_dataset.csv`, `dev_prompt_requirements.csv`, `scope_dataset_batch_01.json`, `security_risk_dataset.csv`, `web_security_payloads_clean.json`).
* `data/clean/` *(with `data/processed` compatibility symlink)*: Cleaned, audited, staged, validated incoming, and independent evaluation corpora (`mpdd_clean.csv`, `implementation_scope_cleaned.csv`, `implementation_scope_batch_01_clean.csv`, `auth_integration_clean.csv`, `web_security_payloads.csv`, `independent_eval_dataset.csv`, `task_classifier_independent_eval_180.csv`, `staged/task_classifier_staged_train.csv`, `validated_incoming/`).
* `data/incoming/`: Unreviewed incoming dataset batches awaiting validation/human approval (`prompt_classification_dataset.csv`, `task_classifier_v5_expansion_215.csv`).
* `data/splits/`: Leakage-safe, stratified prompt-family splits for Implementation Scope Predictor (`train.csv`, `val.csv`, `test.csv`, `prompt_families.csv`, `dataset_version_manifest.json`).
* `data/review/` *(with `data/proposed` compatibility symlink)*: Label inconsistencies, outliers, semantic review queues, and pending human-review queues.
* `data/reports/`: Dataset audit logs, quality reports, duplicate/missing-value/label CSV summaries, and incoming dataset validation audits.
* `data/manifests/`: Dataset provenance schemas, checksum manifests, and security labeling policy (`dataset_manifest.json`, `dataset_integration_manifest.json`, `security_labeling_policy.md`).
* `data/external/`: OWASP GenAI Top 10 reference corpus (`owasp_llm_top10_samples.json`).

---

### 3. `models/`
Canonical runtime inference artifacts and schemas:
* `models/task_classification/model.pkl` *(symlink `models/task_classifier_model.pkl`)*
* `models/prompt_security/model.pkl` *(symlink `models/prompt_security_model.pkl`)*
* `models/application_security/model.pkl` *(symlink `models/security_risk_model.pkl`)*
* `models/complexity/model.pkl` & `metadata.json`
* `models/implementation_scope/{v1,v2}/` (11 `.joblib` model bundles + `model_metadata.json`)
* `models/ranker/ranker_weights.json`
* `models/schemas.py`

---

### 4. `ml/` & `training/`
* `ml/train_security_model.py`, `ml/train_prompt_security_model.py`, `ml/train_task_classifier.py`: Base ML pipelines and canonical labeled corpora.
* `ml/predict_security_risk.py`: Standalone CLI utility imported by end-to-end tests.
* `ml/results/`: Canonical evaluation metrics and unified summary JSONs (`task_classifier_metrics.json`, `prompt_security_metrics.json`, `application_risk_metrics.json`, `complexity_metrics.json`, `all_models_train_test_audit.json`, `unified_evaluation_summary.json`).
* `training/`: System-level training runners (`train_task_classifier.py`, `train_injection_detector.py`, `train_complexity_model.py`, `train_ranker.py`) and unified benchmark evaluator (`evaluate_models.py`).

---

### 5. `experiments/`
Isolated, reproducible experiment workspaces:
* `experiments/implementation_scope/{v1,v2}/`: Training scripts, frozen split configurations, tuning/test metrics, v1 error analysis CSVs, and baseline experiment report.
* `experiments/task_classifier/{v2_staged,v3_speed_opt,v4_cv_tuned,v5_dataset_expansion}/`: Controlled dataset expansion, speed optimization, CV hyperparameter tuning experiments, and the gated v5 pipeline.

---

### 6. `scripts/`, `documentation/`, & `tests/`
* `scripts/data_preparation/`: Active MPDD analysis/preparation, dataset auditing, label repair generation, and security risk curation scripts.
* `scripts/data_validation/`: Incoming dataset validation, staged integration, v5 auditing, and side-by-side staged evaluation scripts.
* `scripts/generate_report.py`: Formats `ml/results/all_models_train_test_audit.json` into Markdown summary reports.
* `documentation/`: `DATASET_CARD.md`, `DATA_SOURCES_AND_LICENSES.md`, and `REPOSITORY_CLEANUP_REPORT.md`.
* `tests/`: Automated `pytest` suite (`test_analyzers_and_optimizer.py`, `test_cli.py`, `test_end_to_end.py`, `test_evaluation_benchmark.py`, `test_model_comparison.py`, `test_ui_prompt_understanding.py`, `test_workflow_cli.py`) plus `tests/data/benchmark_evaluation_suite.json`.
