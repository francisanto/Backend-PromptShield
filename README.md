# PromptShield AI

**Offline prompt security analysis, architectural risk assessment, implementation scope prediction, multi-criteria AI model/tool comparison, and deterministic prompt hardening.**

PromptShield AI executes **100% locally** with zero outbound calls to external LLM provider APIs. This repository contains the FastAPI backend (`main.py`), unified terminal CLI (`cli.py`), inference analyzers (`analyzers/`), model registry (`models/`), training and evaluation harnesses (`training/`), dataset validation pipeline (`scripts/data_validation/`), and automated test suite (`tests/`). No web frontend code lives in this repository.

---

## Core Features

1. **Prompt Injection & Jailbreak Detection:** Binary TF-IDF + linear classification (`v1` production baseline; `v2` experimental candidate) flagging adversarial instruction overrides, role manipulation, and prompt leakage attempts.
2. **Application Security Risk Assessment:** Multi-label 15-risk architectural analyzer (`sqli`, `xss`, `ssrf`, `idor`, `auth_weakness`, `authz_weakness`, `file_upload`, `path_traversal`, `command_injection`, `csrf`, `sensitive_data`, `prompt_injection`, `data_poisoning`, `model_extraction`, `ai_tool_risk`) paired with clause segmentation, negation parsing, and regex security control extraction.
3. **Sensitive Data Detection & Redaction:** Regex-based secret scanning (API keys, private keys, JWTs, DB URIs, PII) with environment-variable placeholder redaction and allowlist filtering.
4. **Implementation Scope & Complexity Prediction:** Multi-head classifier predicting `primary_scope` (`backend`, `frontend`, `full_stack`, `design_only`, `security_only`, `unclear`), `6` boolean architectural requirement flags, `complexity` (`low`, `medium`, `high`), `design_emphasis`, and `task_intent`.
5. **Offline Model & Tool Comparison (`WSM` / `TOPSIS`):** Heuristic multi-criteria ranking across `24` active foundation models (`55` total catalog entries), `4` IDE coding assistants, and `4` AI app builders with per-provider tokenizers (`tiktoken` for OpenAI, calibrated character estimators offline) and cost estimation.
6. **Deterministic Prompt Hardening (`LocalPromptOptimizer`):** Rule-based prompt rewriting preserving original constraints and negated exclusions while adding security controls, followed by post-optimization re-analysis.

---

## Architecture Overview

All HTTP routes (`main.py`) and CLI workflows (`cli.py`) share one orchestration backbone (`analyzers/workflow_orchestrator.py::execute_unified_workflow()`):

```text
Prompt ─▶ RequestAnalysisContext (cached per request)
           ├─▶ Sensitive Data Detection & Masking
           ├─▶ Prompt Injection Classification (v1 default / v2 opt-in)
           ├─▶ Application Risk Analysis (v1 default / v7, v8 opt-in) + Controls & Negations
           ├─▶ Task Classification (v1 default / v4, v5 opt-in)
           ├─▶ Implementation Scope & Complexity Prediction (v1 default / v2, v4 opt-in)
           ├─▶ Feature Extraction + Multi-Category Comparison (Foundation / IDE / App Builder)
           ├─▶ Deterministic Prompt Optimization + Post-Optimization Re-Analysis
           └─▶ Structured Before/After Deltas (without claiming verified runtime security)
```

See [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) and [docs/API.md](./docs/API.md) for full details.

---

## Technology Stack

- **Runtime & API:** Python `3.12` (`.venv`), FastAPI `0.128.8`, Uvicorn `0.39.0`, Pydantic `2.13.5`
- **ML & Data:** scikit-learn `1.6.1`, NumPy `2.0.2`, SciPy `1.13.1`, pandas `2.3.3`, joblib `1.5.3`
- **Tokenization & Testing:** tiktoken `0.14.0`, pytest `8.4.2`, httpx `0.28.1`

---

## Installation

```bash
python3.12 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

Docker build and run (Python runtime image):

```bash
docker build -t promptshield-ai .
docker run --rm -p 8000:8000 promptshield-ai
```

---

## Model Artifact Setup

Trained scope `.joblib` bundles under `models/implementation_scope/` are tracked in Git, while `.pkl` model binaries (`models/prompt_security/model.pkl`, `models/application_security/model.pkl`, `models/task_classification/model.pkl`, `models/complexity/model.pkl`) are gitignored. After a fresh clone, train or place those `.pkl` artifacts locally and verify checksums against `models/registry.json`:

```bash
# Check installed vs missing models, or install from a trusted bundle with SHA-256 verification
.venv/bin/python -m analyzers.model_registry status
.venv/bin/python -m analyzers.model_registry install --source /path/to/model_bundle --scope production

# Or train local production .pkl models (reproducible random_state=42)
.venv/bin/python training/train_prompt_security_model.py
.venv/bin/python training/train_security_model.py
.venv/bin/python training/train_task_classifier.py
.venv/bin/python training/train_complexity_model.py

# Verify all registered artifact paths and SHA-256 checksums (read-only)
.venv/bin/python training/evaluate_models.py --models registry
```

See [docs/MODELS.md](./docs/MODELS.md) for the complete catalog, selectable experimental versions, and artifact policies.

---

## API Startup

```bash
.venv/bin/uvicorn main:app --reload --port 8000
# Interactive Swagger UI: http://localhost:8000/docs
# Readiness check:        curl http://127.0.0.1:8000/health
```

See [docs/API.md](./docs/API.md) for request/response schemas across all `8` endpoints.

---

## CLI Usage

`cli.py` (and wrapper `./run_cli.sh`) is the single official terminal entry point:

```bash
# Interactive workspace menu (Options 0-9, including Option 9 Guided Workflow)
./run_cli.sh

# Single-shot security + task analysis
.venv/bin/python cli.py --prompt "Build a FastAPI REST API with PostgreSQL."

# Full unified workflow with explicit experimental model selection and JSON output
.venv/bin/python cli.py --workflow \
  --prompt "Build a Python FastAPI service with Argon2id login" \
  --task-version v4 --scope-version v1 --json

# Targeted mode execution
.venv/bin/python cli.py --mode {workflow,analyze,prompt-security,app-security,task,scope,complexity,secrets,compare,optimize,batch} \
  --prompt "..."
```

---

## Testing

```bash
# Offline unit tests independent of gitignored .pkl binaries (matches CI offline job)
.venv/bin/pytest -q -k "test_m1a or test_cli_banner or test_cli_mask or test_model_registry or test_tokenizer or test_ci_"

# Safe full regression suite (requires local .pkl artifacts; excludes live loopback socket test)
.venv/bin/pytest -q -k "not test_6_fastapi_endpoints"
```

---

## Evaluation

All official evaluations run **read-only by default**:

```bash
# Registry integrity + active models + golden benchmark suite (prints summary to stdout)
.venv/bin/python training/evaluate_models.py --suite production

# Machine-readable JSON output for CI or inspection
.venv/bin/python training/evaluate_models.py --json --models registry golden_benchmark_suite

# Provisional diagnostics on incoming pending-review injection / complexity benchmarks (unified CLI)
.venv/bin/python training/evaluate_models.py --suite experimental --benchmark-mode provisional
```

See [docs/EVALUATION.md](./docs/EVALUATION.md) for historical vs. provisional evaluation tables.

---

## Current Limitations

- **Prompt Injection Generalization on Long / Hardened Engineering Prompts:** Provisional diagnostic evaluation on `prompt_injection_technical_benchmark_01.csv` (`N=300`, `pending_human_review`) showed high false-positive rates on benign defensive/agent/worker/long Markdown specs (**V1:** `70.67%` accuracy / `56.0%` FPR; **V2:** `62.67%` accuracy / `70.0%` FPR; `long` band `97.3%–100.0%` FPR). Development QA optimization shifted benign false-positive rates from `4% -> 16%` (V1) and `12% -> 60%` (V2).
- **Complexity Prediction:** Provisional evaluation across all `6` candidates (`N=240`, `pending_human_review`) yielded `46.25%–56.25%` overall accuracy, with weak recall (`7.5%–37.5%`) on `low`-complexity prompts mentioning distributed/Kubernetes terminology.
- **Unapproved Incoming Datasets:** Three synthetic datasets under `data/incoming/` (`prompt_injection_technical_benchmark_01.csv`, `scope_auth_external_contrast_01.csv`, `prompt_complexity_independent_benchmark_01.csv`) are structurally valid but blocked from training and official promotion (`approval_status = QUALITY_REVIEW_REQUIRED` due to synthetic suffixes, repeated boilerplate padding, and `pending_human_review`).
- **Offline Architectural Security Only:** Application risk predictions identify *potential architectural attack surfaces* in natural language requirements; they are not static/dynamic application security testing (SAST/DAST) and do not verify implemented application controls.

---

## Documentation Index & Datasets

- [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) — System pipeline, comparison engine, tokenizers, and MCDM ranking
- [docs/MODELS.md](./docs/MODELS.md) — Model registry, production defaults, experimental candidates, and artifact policy
- [docs/DATASETS.md](./docs/DATASETS.md) — Canonical datasets, SHA-256 checksums, multi-licensing (`CC BY 4.0`, `CC BY-NC 4.0`, `MIT`), exclusions, citations, and validation gates
- [docs/EVALUATION.md](./docs/EVALUATION.md) — Historical baselines vs. provisional diagnostic benchmarks and ablation findings
- [docs/API.md](./docs/API.md) — FastAPI routes, schemas, CLI subcommands, and version precedence
- [docs/DEVELOPMENT.md](./docs/DEVELOPMENT.md) — Local environment setup, CI, Docker, and test verification
- [docs/ROADMAP.md](./docs/ROADMAP.md) — V3 data plan, benchmark repair/holdout specs, and remaining repository consolidation stages

**Published Kaggle Reference Datasets:**
1. https://www.kaggle.com/datasets/francisanto/promptshield-ai-security-dataset
2. https://www.kaggle.com/datasets/francisanto/promptshield-ai-prompt-understanding
