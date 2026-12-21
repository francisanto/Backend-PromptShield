# Development, Testing & Verification Guide

---

## 1. Local Environment Setup

PromptShield AI targets **Python 3.12** (`.venv/`). Dependencies are pinned in `requirements.txt` and `pyproject.toml`.

```bash
python3.12 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

---

## 2. Automated Test Suite (`pytest`)

Test discovery runs via `pyproject.toml` (`testpaths = ["tests"]`). Note that GitHub Actions CI ([.github/workflows/ci.yml](../.github/workflows/ci.yml)) separates offline unit tests from tests requiring gitignored `.pkl` binaries:

```bash
# 1. Offline CI-safe subset (works in clean checkout without .pkl files)
.venv/bin/pytest -q \
  tests/test_cli.py \
  tests/test_model_comparison.py \
  tests/test_ui_prompt_understanding.py \
  tests/test_v6_task_integration.py \
  tests/test_m1_regressions.py \
  tests/test_runtime_version_selection.py \
  -k "test_m1a or test_cli_banner or test_cli_mask or test_model_registry or test_tokenizer or test_ci_"

# 2. Safe full suite (requires local .pkl models; excludes live localhost server test)
.venv/bin/pytest -q -k "not test_6_fastapi_endpoints"
```

*(Running `test_6_fastapi_endpoints` requires binding localhost socket `127.0.0.1:8009`, which is skipped in sandboxed/headless environments.)*

---

## 3. Running Evaluations Safely (Read-Only Default)

Per repository policy, ordinary evaluations print summaries to stdout without writing reports to disk unless explicitly passed `--write-report` / `--output-dir`:

```bash
# Live registry checksum + model/benchmark verification (read-only)
.venv/bin/python training/evaluate_models.py
.venv/bin/python training/evaluate_models.py --json --models registry task_classifier golden_benchmark_suite

# Explicit temporary diagnostics should write outside repo root or opt-in report folders
.venv/bin/python scripts/data_validation/validate_incoming_data.py <file.csv> --output-dir /tmp/ps_validation
```

---

## 4. Dataset Validation & Approval Workflow

Incoming CSV datasets undergo multi-stage gating via `scripts/data_validation/validate_incoming_data.py`:
1. **Structural validation:** Exact prompt/schema/strict-integer binary checks (`0`/`1`), optional scope columns, and frozen test leakage checks (`cos >= 0.70`).
2. **Quality & Contrastive Gate:** Preserves genuine contrastive twins (`_has_meaningful_contrast_delta`) while flagging template cloning (`cos >= 0.85`), watermark suffixes (`[Ref: ...]`, `(Module ref ...)`, `for module ...`), repeated filler padding, and contradictory groups.
3. **Human Review & Reference Completeness:** Unreviewed data (`review_status = pending_human_review`) or missing mandatory references block `integrate_validated_data.py` and `--mode official` evaluation via `approval_gate`.

---

## 5. Docker Usage (`python:3.12-slim`)

The production image excludes `data/`, `training/`, `docs/`, `experiments/`, `scripts/`, and `tests/` via `.dockerignore`, copying only runtime code (`analyzers/`, `main.py`, `cli.py`) and `models/`:

```bash
# Verify production artifacts exist locally before building the runtime image
.venv/bin/python -m analyzers.model_registry status --production-only
docker build -t promptshield-ai .
docker run --rm -p 8000:8000 promptshield-ai
```

