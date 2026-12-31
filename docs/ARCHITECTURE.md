# System Architecture & Model Comparison Engine

PromptShield AI is an offline Python platform combining classical `scikit-learn` TF-IDF classifiers, deterministic security/control parsers, a multi-criteria decision analysis (MCDM) engine (`WSM` / `TOPSIS`), and a rule-based prompt hardening engine.

---

## 1. Repository Architecture

| Path | Responsibility |
| :--- | :--- |
| `main.py` | FastAPI backend (`v1.2.0`) exposing `8` routes (`/`, `/health`, `/analyze`, `/models`, `/models/{model_id}`, `/compare-models`, `/workflow`, `/optimize`) with localhost CORS middleware. |
| `cli.py`, `run_cli.sh` | Unified terminal CLI (`0–9` interactive menu including Option `9` guided scope-first workflow, plus `--mode`, `--json`, `--workflow`, `--scope-version`, `--task-version`, `--app-security-version`, `--prompt-security-version`, `--complexity-version`). |
| `analyzers/` | Canonical runtime modules (`native_engine.py`, `request_context.py`, `clause_segmentation.py`, `cli_formatting.py`, `model_registry.py`, `prompt_analyzer.py`, `prompt_security_analyzer.py`, `sensitive_data_detector.py`, `security_controls_extractor.py`, `implementation_scope_predictor.py`, `complexity_predictor.py`, `prompt_optimizer.py`, `workflow_orchestrator.py`, `model_comparison/`). |
| `native/promptshield-core/` | Native Rust extension crate (`promptshield_core` via PyO3/Maturin) providing Aho-Corasick + `RegexSet` secret detection, overlap-resolving UTF-8 redaction, input validation, deterministic pattern scanning, and Rayon batch parallel scanning. |
| `models/` | Production artifacts, `models/registry.json` SHA-256 governance catalog, and Pydantic schemas (`models/schemas.py`). |
| `training/` | Canonical training scripts (`train_*.py`) and evaluation harnesses (`evaluate_models.py`, `evaluate_injection_benchmark.py`, `evaluate_complexity_benchmark.py`). |
| `scripts/` | Dataset auditing, validation (`scripts/data_validation/validate_incoming_data.py`), and integration (`integrate_validated_data.py`). Historical `scripts/data_preparation/` files are archived externally. |
| `experiments/` | Isolated experiment runners, candidate binaries, and JSON evaluations (`m4`, `v4_next`, `v5_m4`, historical runs). |
| `data/` | Partitioned corpora (`raw/`, `clean/`, `splits/`, `incoming/`, `review/`, `reports/`, `manifests/`, `external/`, `staging/`). |
| `ml/results/` | Historical JSON benchmark snapshots. |
| `tests/` | Automated `pytest` suite (`10` test modules + `tests/data/benchmark_evaluation_suite.json`). |

**Frontend Status:** Zero HTML, CSS, JavaScript, or TypeScript UI files exist in this repository; `main.py` configures CORS strictly for local origins (`http://localhost:3000`, `http://127.0.0.1:3000`, `http://localhost:8000`, `http://127.0.0.1:8000`, overrideable via `PROMPTSHIELD_CORS_ORIGINS`).

---

## 2. Unified Runtime Execution Pipeline

`analyzers/workflow_orchestrator.py::execute_unified_workflow()` is the shared orchestration backbone invoked by `POST /workflow`, `POST /optimize`, and `cli.py`:

```text
User Prompt (isolated per RequestAnalysisContext)
  ├── 1. Input Validation & Secret Scan  analyzers/native_engine.py -> promptshield_core (Rust) / Python fallback
  ├── 2. Prompt Injection                analyzers/prompt_security_analyzer.py (v3 default / v1, v2 opt-in)
  ├── 3. Application Risk Analysis analyzers/prompt_analyzer.py (v1 retained default / v7, v8 opt-in + clause segmentation + regex rules)
  ├── 4. Task Classification       analyzers/model_comparison/task_classifier.py (v5 default / v4, v1 opt-in)
  ├── 5. Implementation Scope      analyzers/implementation_scope_predictor.py (v4 primary/backend/db/api/ext + v1 frontend/auth hybrid + requirement resolution)
  ├── 6. Complexity Prediction     analyzers/complexity_predictor.py (v4 3-tier default / v2 4-tier / scope_head)
  ├── 7. Feature Extraction        analyzers/model_comparison/feature_extractor.py
  ├── 8. Multi-Category Comparison analyzers/model_comparison/engine.py (Foundation Models + relevant IDEs/App Builders)
  ├── 9. Deterministic Hardening   analyzers/prompt_optimizer.py (secrets -> env vars, declared exclusions, controls, scope context)
  ├── 10. Post-Opt Re-Analysis     Re-runs analyze_prompt(optimized) + comparison_engine.compare_prompt(optimized)
  └── 11. Structured Deltas        Separates user-declared controls, optimizer-added controls, and verified controls (= [])
```

**Security Semantics Guarantee:** Prompt-level security mentions indicate *requested* or *discussed* controls, never verified runtime implementation (`verified_application_controls` remains `[]` until static/runtime verification exists). Explicit negative scope requirements (`"no login"`, `"no HTTP API"`, `"local PostgreSQL"`) are separated into resolved requirements rather than blindly injecting irrelevant web/auth hardening rules.

**Hybrid Python–Rust Boundary:** Python retains all scikit-learn TF-IDF models, TOPSIS/WSM ranking, `LocalPromptOptimizer`, FastAPI routing, and lookaround-rich control/negation extraction; Rust (`promptshield_core`) accelerates deterministic secret scanning, non-overlapping redaction, validation, pattern indicator scanning, and `scan_batch()` (`>= 128` items via Rayon with GIL released). Backend selection honors `PROMPTSHIELD_SECURITY_BACKEND=auto|rust|python`, automatically falling back to Python **only** under `auto` when the native wheel is absent (never silencing runtime errors).

---

## 3. Model Comparison & Multi-Criteria Ranking Engine

Implemented in `analyzers/model_comparison/` (`registry.py`, `engine.py`, `suitability.py`, `ranker.py`, `tokenizer_adapters.py`, `cost_calculator.py`, `feature_extractor.py`).

### Multi-Category Catalogue Isolation (`registry.py`)

`foundation_model`, `ide_assistant`, and `app_builder` categories are isolated and never mixed in a single ranking run. Default comparisons include active GA items only unless `include_preview=True` or `include_deprecated=True` is requested.

| Category | Total Entries | Default Active / GA | Preview / Unverified | Deprecated | Retired |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`foundation_model`** | `55` | `24` | `1` (`gemini-3.1-pro-preview`) | `7` | `23` |
| **`ide_assistant`** | `4` | `4` | `0` | `0` | `0` |
| **`app_builder`** | `4` | `4` | `0` | `0` | `0` |

- **Active Foundation Models (`24` across `5` providers):** OpenAI (`6`: `gpt-6.2-astra`, `gpt-6.2-sol`, `gpt-6-astra`, `gpt-6-sol`, `gpt-6-luna`, `gpt-4.1`), Google (`8`: `gemini-4-carbon`, `gemini-4-argon`, `gemini-4-neon`, `gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.7-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite`), Anthropic (`4`: `claude-fable-5-2`, `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`), xAI (`4`: `grok-4.7`, `grok-4.6`, `grok-4.3`, `grok-4.20`), DeepSeek (`2`: `deepseek-v4-pro`, `deepseek-flash`).
- **IDEs (`ide_assistant`, `4` GA):** `cursor`, `windsurf`, `github-copilot`, `google-antigravity`.
- **AI App Builders (`app_builder`, `4` GA):** `v0-dev`, `bolt-new`, `lovable-dev`, `replit-agent`.

### Offline Tokenizers & Costing (`tokenizer_adapters.py`, `cost_calculator.py`)

| Provider Pattern | Adapter | Method | Confidence | Offline Note |
| :--- | :--- | :---: | :---: | :--- |
| `gpt*`, `o1*`, `o3*`, `o4*` | `OpenAITokenizerAdapter` (`tiktoken`) | `exact` | `1.0` | Exact local BPE count for raw text (falls back on error with `fallback_used=True`). |
| `gemini*` | `GeminiTokenizerAdapter` (`3.60` code / `4.15` prose chars) | `approximate` | `None` | Exact count requires remote `models.countTokens`. |
| `claude*` | `ClaudeTokenizerAdapter` (`3.50` code / `3.95` prose chars) | `approximate` | `None` | Exact count requires remote `messages/count_tokens`. |
| `grok*` | `GrokTokenizerAdapter` (`3.55` code / `4.05` prose chars) | `approximate` | `None` | Exact count requires remote `tokenize-text`. |
| `deepseek*` | `DeepSeekTokenizerAdapter` (`3.20` code / `3.33` prose, `0.60` CJK) | `approximate` | `None` | Exact count requires HuggingFace `AutoTokenizer`. |
| Other IDs | `UnsupportedTokenizerAdapter` (`chars / 4.0`) | `unsupported` | `None` | Generic fallback (`fallback_used=True`). |

Cost estimation computes separate `input_cost_usd`, `cached_input_cost_usd`, and `output_cost_usd` (`is_estimate=True`). Missing pricing returns `None` (`pricing_status="unknown"`) rather than coercing to `$0.00`.

### Suitability Scoring & MCDM Ranking (`suitability.py`, `ranker.py`)

Every ranking report explicitly emits `score_type = "heuristic_recommendation_score"`, `score_basis = "manual_heuristic_tier_assignment"` (or rubric heuristic), and `benchmark_status = "unavailable (offline platform does not fabricate third-party benchmark scores)"`.

- **Suitability weights:** `task_alignment` (`0.35`), `code_aptitude` (`0.35`), `complexity_fit` (`0.20`), `context_headroom` (`0.10`).
- **MCDM Methods:** `weighted_sum` (`WSM`) and `topsis` (`TOPSIS`) over log10-normalized cost, log10-normalized context headroom, and suitability.
- **Foundation Presets:** `balanced` (`0.45 / 0.35 / 0.20`), `cost_optimized` (`0.20 / 0.70 / 0.10`), `quality_optimized` (`0.80 / 0.05 / 0.15`), `long_context` (`0.25 / 0.25 / 0.50`).
- **IDE & App Builder Ranking:** `rank_products()` dynamically re-weights `7` IDE criteria or `6` app builder criteria using prompt signals and `scope_context` when custom weights are omitted.

