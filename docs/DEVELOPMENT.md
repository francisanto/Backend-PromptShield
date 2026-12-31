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

# 2. Full regression suite (requires local .pkl models)
.venv/bin/pytest -q
```

*(CI uses `test_m1a or ... or test_ci_` when gitignored `.pkl` binaries are absent, and runs the full unfiltered suite plus unified evaluation when local `.pkl` models are present.)*

---

## 3. Running Evaluations Safely (Read-Only Default)

Per repository policy, ordinary evaluations print summaries to stdout without writing reports to disk unless explicitly passed `--write-report` / `--output-dir`:

```bash
# Live registry checksum + production model/benchmark verification (read-only)
.venv/bin/python training/evaluate_models.py --suite production
.venv/bin/python training/evaluate_models.py --suite registry --json
.venv/bin/python training/evaluate_models.py --suite experimental --benchmark-mode provisional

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

## 5. Native Rust Extension & Multi-Stage Docker (`python:3.12-slim`)

The optional native Rust library (`native/promptshield-core/`) builds via Maturin + PyO3. Locally:

```bash
# Rust checks, unit/integration tests, Criterion microbenchmarks, and editable install
cd native/promptshield-core && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test
cargo bench --bench security_bench
.venv/bin/maturin develop --release --manifest-path native/promptshield-core/Cargo.toml

# Verify Python + Rust parity tests under both backends
.venv/bin/pytest -q tests/test_native_rust_engine.py
PROMPTSHIELD_SECURITY_BACKEND=python .venv/bin/pytest -q tests/test_native_rust_engine.py
```

`Dockerfile` uses a **multi-stage build**: `rust-builder` compiles the `promptshield_core` wheel, and the final `python:3.12-slim` runtime stage installs only the wheel, Python dependencies, runtime code, and `models/` (`17.85 MB` across `14` production files) without shipping `rustc`, `cargo`, or C build tools (`779.15 MB` pre-Rust -> `784.50 MB` post-Rust, `+5.35 MB`). Measured container stats running live inference are `220 MiB` RSS and `0.24%` CPU (`512Mi` minimum; **`1Gi` recommended** on Cloud Run; build with `--platform linux/amd64` when deploying from Apple Silicon).

```bash
# 1. Verify production artifacts exist locally before building the runtime image
.venv/bin/python -m analyzers.model_registry status --production-only
.venv/bin/python -m analyzers.model_registry verify --production-only

# 2. Build & run locally (or pass ARTIFACT_SOURCE for SHA-256 verified clean builds)
docker build -t promptshield-ai .
docker build --build-arg ARTIFACT_SOURCE="https://<trusted-mirror>/models" -t promptshield-ai .
docker run --rm -p 8000:8000 promptshield-ai

# 3. Deploy to Google Cloud Run (after pushing container image containing verified models/)
gcloud run deploy promptshield-ai \
  --image REGION-docker.pkg.dev/PROJECT_ID/REPO/promptshield-ai:latest \
  --region us-central1 \
  --platform managed \
  --port 8000 \
  --memory 1Gi \
  --cpu 1 \
  --set-env-vars "PROMPTSHIELD_CORS_ORIGINS=https://your-frontend.example.com"
```

