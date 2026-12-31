# PromptShield AI

**Offline prompt security analysis, architectural risk assessment, implementation scope prediction, multi-criteria AI model/tool comparison, and deterministic prompt hardening.**

PromptShield AI executes **100% locally** with zero outbound calls to external LLM provider APIs. This repository contains the FastAPI backend (`main.py`), unified terminal CLI (`cli.py`), inference analyzers (`analyzers/`), model registry (`models/`), training and evaluation harnesses (`training/`), dataset validation pipeline (`scripts/data_validation/`), and automated test suite (`tests/`). No web frontend code lives in this repository.

---

## Core Features

1. **Prompt Injection & Jailbreak Detection:** Binary TF-IDF Word+Char Union classifier (**`v3` production default**, `threshold=0.55`; `v1` and `v2` preserved selectable).
2. **Application Security Risk Assessment:** Multi-label 15-risk architectural analyzer (**`v1` retained production default** for 100% holdout/negation reliability; `v7` and `v8` preserved selectable) paired with clause segmentation, negation parsing, and regex security control extraction.
3. **Sensitive Data Detection & Redaction:** Deterministic rule-based secret & PII scanning (API keys, Bearer tokens, JWTs, DB URIs, AWS credentials, private keys, password/env assignments, high-confidence SSN patterns) powered by an optional **native Rust PyO3 engine (`promptshield_core`)** (`native/promptshield-core/`) with automatic pure-Python parity fallback.
4. **Implementation Scope & Complexity Prediction:** Hybrid multi-head classifier (**`v4` base** for `primary_scope`, `backend`, `database`, `api`, `external_integration` + **`v1` heads** for `frontend` and `authentication`, paired with deterministic `_resolve_scope_requirements()`), plus **`complexity-v4`** (`low`, `medium`, `high`) as default complexity predictor.
5. **Offline Model & Tool Comparison (`WSM` / `TOPSIS`):** Heuristic multi-criteria ranking across `24` active foundation models (`55` total catalog entries), `4` IDE coding assistants, and `4` AI app builders with per-provider tokenizers (`tiktoken` for OpenAI, calibrated character estimators offline) and cost estimation.
6. **Deterministic Prompt Hardening (`LocalPromptOptimizer`):** Rule-based prompt rewriting preserving original constraints and negated exclusions while adding security controls, followed by post-optimization re-analysis.

---

## Architecture Overview

All HTTP routes (`main.py`) and CLI workflows (`cli.py`) share one orchestration backbone (`analyzers/workflow_orchestrator.py::execute_unified_workflow()`):

```text
Prompt ─▶ RequestAnalysisContext (cached per request)
           ├─▶ Sensitive Data Detection & Masking
           ├─▶ Prompt Injection Classification (v3 default / v1, v2 opt-in)
           ├─▶ Application Risk Analysis (v1 retained default / v7, v8 opt-in) + Controls & Negations
           ├─▶ Task Classification (v5 default / v4, v1 opt-in)
           ├─▶ Implementation Scope & Complexity Prediction (v4/v1 hybrid scope + complexity-v4 default)
           ├─▶ Feature Extraction + Multi-Category Comparison (Foundation / IDE / App Builder)
           ├─▶ Deterministic Prompt Optimization + Post-Optimization Re-Analysis
           └─▶ Structured Before/After Deltas (without claiming verified runtime security)
```

See [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) and [docs/API.md](./docs/API.md) for full details.

---

## Technology Stack

- **Runtime & API:** Python `3.12` (`.venv`), FastAPI `0.128.8`, Uvicorn `0.39.0`, Pydantic `2.13.5`
- **Native Security Engine (Optional):** Rust `1.101` (`promptshield-core`, PyO3 `0.24`, Maturin `1.17`, `regex`, `aho-corasick`, `rayon`, `criterion`)
- **ML & Data:** scikit-learn `1.6.1`, NumPy `2.0.2`, SciPy `1.13.1`, pandas `2.3.3`, joblib `1.5.3`
- **Tokenization & Testing:** tiktoken `0.14.0`, pytest `8.4.2`, httpx `0.28.1`

---

## Installation

```bash
python3.12 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

# Optional: compile & install native Rust security extension (auto falls back to Python if omitted)
.venv/bin/pip install maturin
.venv/bin/maturin develop --release --manifest-path native/promptshield-core/Cargo.toml
```

Docker build and run (Python runtime image):

```bash
docker build -t promptshield-ai .
docker run --rm -p 8000:8000 promptshield-ai
```

---

## Model Artifact Setup

Trained `.joblib` scope bundles under `models/implementation_scope/{v1,v2}/` are git-tracked, while `.pkl` binaries (`models/prompt_security/v3/model.pkl`, `models/task_classification/v5/model.pkl`, `models/application_security/model.pkl`, `models/complexity/v4/model.pkl`, and legacy `.pkl`/`.joblib` files) are excluded by `.gitignore`. Promoted production defaults are packaged under `models/` (`17.85 MB` across the `6` required default/hybrid registry entries / `14` files) so `Dockerfile` (`COPY models ./models`) does not require `experiments/`:

```bash
# Check installed vs missing production models, or install from a trusted private/HTTPS bundle
.venv/bin/python -m analyzers.model_registry status --production-only
.venv/bin/python -m analyzers.model_registry install --source /path/to/prod_bundle --scope production

# Verify all 15 registered artifact paths and SHA-256 checksums (read-only)
.venv/bin/python -m analyzers.model_registry verify
```

Reproducible training scripts remain available for rebuilding (`training/train_*.py` and `experiments/prompt_security/v3_final/run.py`). See [docs/MODELS.md](./docs/MODELS.md) for the complete catalog, selectable fallback versions (`v1`, `v2`, `v4`, `v7`, `v8`), and artifact policies.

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

# Complete workflow report with promoted defaults (JSON)
.venv/bin/python cli.py --workflow --prompt "Build a Python FastAPI service with Argon2id login" --json

# Explicit fallback/alternative version selection
.venv/bin/python cli.py --workflow \
  --prompt "Build a React + FastAPI app" \
  --prompt-security-version v1 --task-version v4 --app-security-version v7 --scope-version v1 --complexity-version v2 --json

# Targeted mode execution
.venv/bin/python cli.py --mode {workflow,analyze,prompt-security,app-security,task,scope,complexity,secrets,compare,optimize,batch} \
  --prompt "..."
```

---

## Testing

```bash
# Offline unit tests independent of gitignored .pkl binaries (matches CI offline job)
.venv/bin/pytest -q -k "test_m1a or test_cli_banner or test_cli_mask or test_model_registry or test_tokenizer or test_ci_"

# Full regression suite (requires local .pkl artifacts)
.venv/bin/pytest -q
```

## Evaluation

All official evaluations run **read-only by default**:

```bash
# Registry integrity + active models + golden benchmark suite (prints summary to stdout)
.venv/bin/python training/evaluate_models.py --suite production

# Registered artifact integrity summary only
.venv/bin/python training/evaluate_models.py --suite registry --json

# Provisional diagnostics on incoming pending-review injection / complexity benchmarks (unified CLI)
.venv/bin/python training/evaluate_models.py --suite experimental --benchmark-mode provisional
```

See [docs/EVALUATION.md](./docs/EVALUATION.md) for historical vs. provisional evaluation tables.

---

## Current Limitations

- **Prompt Injection (`v3`) Recall vs Technical Generalization Trade-Off:** `v3` cuts false positives cleanly on technical specs and post-optimization prompts (`0.0%` QA opt FPR vs `16%` `v1`/`60%` `v2`; `9.33%` vs `56.0%` `v1` on provisional `N=300`), at a lower recall (`86.67%` vs `97.33%`) on heavily disguised adversarial instructions inside technical templates until an externally generated, human-reviewed V3 adversarial dataset (`2,400` rows) is added.
- **Scope Requirement & Complexity Classification Limits:** Raw `authentication_required` and `external_integration_required` ML heads remain noisy in isolation (mitigated at runtime by `_resolve_scope_requirements()`); `complexity-v4` (`56.25%` provisional `N=240`) remains sensitive to short distributed-architecture jargon until human-reviewed data cleans synthetic tags.
- **Unapproved Incoming Datasets:** Three synthetic datasets under `data/incoming/` (`prompt_injection_technical_benchmark_01.csv`, `scope_auth_external_contrast_01.csv`, `prompt_complexity_independent_benchmark_01.csv`) are structurally valid but blocked from training and official promotion (`approval_status = QUALITY_REVIEW_REQUIRED`).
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
