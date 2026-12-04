# Guardvane / PromptShield AI — Documentation

Offline platform documentation for **Guardvane / PromptShield AI**: local prompt security classification, architectural vulnerability risk assessment, credential redaction, implementation scope prediction, multi-criteria AI comparison (`foundation_model`, `ide_assistant`, `app_builder`), and deterministic prompt hardening.

All security analysis, tokenization/costing heuristics, ranking, and prompt optimization execute **100% locally** with zero outbound calls to external LLM provider APIs. This repository contains the backend service, CLIs, ML pipelines, datasets, and tests; **no web frontend source lives in the backend repository**.

---

## Quick Start (Backend Repository)

```bash
# 1. Create / activate Python environment & install dependencies
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Run the FastAPI server (http://localhost:8000/docs)
.venv/bin/uvicorn main:app --reload --port 8000

# 3. Launch Interactive CLIs
./run_cli.sh                   # Main multi-menu workspace (cli.py)
./run_workflow_cli.sh          # Guided end-to-end scope + comparison workflow (workflow_cli.py)

# 4. Run the safe automated test suite (203 tests)
.venv/bin/python -m pytest -v -k "not test_training_evaluation_harness"
```

---

## Documentation Index

| Section | Document | Coverage |
| :--- | :--- | :--- |
| **Architecture** | [System Architecture](./architecture/SYSTEM_ARCHITECTURE.md) | Repository layout, unified workflow orchestrator, active vs. legacy models, and verified technical debt |
| **Architecture** | [API & CLI Reference](./architecture/API_AND_CLI_REFERENCE.md) | All 7 FastAPI endpoints, Pydantic schemas, `cli.py`, `workflow_cli.py`, CLI flags, and env vars |
| **Architecture** | [Model Comparison Engine](./architecture/MODEL_COMPARISON_ENGINE.md) | Registry (`55` foundation models, `4` IDEs, `4` app builders), tokenizers, cost calculator, WSM & TOPSIS |
| **Datasets** | [Datasets & Licensing](./datasets/DATASETS_AND_LICENSING.md) | Corpus catalog, SHA-256 provenance, multi-licensing policy, exclusions, limitations, and citations |
| **Datasets** | [Security Labeling & Data Audits](./datasets/SECURITY_LABELING_AND_DATA_AUDITS.md) | 15-risk labeling rubric, Scope `1,000 -> 869` reconciliation & families, MPDD/Web/PathTraversal/Task-v5 audits |
| **Results** | [Production Model Evaluation](./results/PRODUCTION_MODEL_EVALUATION.md) | Metrics, confusion matrices, and train/test gaps for all production and legacy ML models |
| **Results** | [Experimental Benchmarks](./results/EXPERIMENTAL_BENCHMARKS.md) | Task Classifier `v2–v4` CV/speed/test benchmarks & Implementation Scope `v1` vs. `v2` comparison |
| **Results** | [Verification & Test Results](./results/VERIFICATION_AND_TEST_RESULTS.md) | Safe `pytest` suite (`203 passed, 1 deselected`), golden benchmark suite, and open readiness gates |

---

## Current Baseline Status

| Subsystem | Active Production Default | Selectable Candidate / Opt-In | Notes |
| :--- | :--- | :--- | :--- |
| **Prompt Injection Detector** | `v2.1.0` (`models/prompt_security/model.pkl`) | — | Binary MPDD TF-IDF + LogisticRegression; pending reviewed MPDD cleanup & leakage fix |
| **Application Risk Model** | `v1` (`models/application_security/model.pkl`) | `experiments/application_security/v6/model.pkl` *(unverified)* | Multi-label `15` risks; `path_traversal` (`0` CSV positives) backed by regex injection at runtime |
| **Task Classifier** | `v1` (`models/task_classification/model.pkl`) | `v4` (`experiments/task_classifier/v4_cv_tuned/model.pkl`) | Hybrid ML + `DOMAIN_PATTERNS`; `v4` selectable via API, CLI `--task-version v4`, or env var |
| **Implementation Scope Predictor** | `v1` (`models/implementation_scope/v1/`) | `v2` (`models/implementation_scope/v2/`) | `10` heads (`StratifiedGroupKFold`); `v1` restored as default; `v2` selectable via `--scope-version v2` |
| **Prompt Complexity Model** | *Disabled / Unused at runtime* | `models/complexity/model.pkl` (`v2.0.0`) | Legacy standalone artifact only read by static metrics JSON loader |
| **Comparison & Ranking Engine** | `WSM` (`balanced` preset, active catalogue) | `TOPSIS`, `include_preview`, `include_deprecated` | 24 active foundation models, 4 IDEs, 4 app builders (`benchmark_status` non-fabricated) |
| **Prompt Optimizer** | `LocalPromptOptimizer` (`analyzers/prompt_optimizer.py`) | Target-model budget check via `selected_model_id` | Deterministic secret redaction, security controls, scope hints, and re-analysis deltas |
