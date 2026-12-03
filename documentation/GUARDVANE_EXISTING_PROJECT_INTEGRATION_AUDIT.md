# GUARDVANE / PROMPTSHIELD AI — Existing Project Architecture & Model Integration Audit

**Audit Date:** 2026-12-02  
**Repository:** `/Users/francisanto/backend/backendprompt`  
**Audit Mode:** Strict Inspection-Only *(zero source code, datasets, models, splits, or existing configuration edited; zero training executed; builds on findings from [`PHASE_2_RUNTIME_EVALUATION_REPORT.md`](./PHASE_2_RUNTIME_EVALUATION_REPORT.md) without repeating its file-level diff plan)*.

---

## Table of Contents
1. [Executive Overview & Existing Architecture](#1-executive-overview--existing-architecture)
2. [Existing Trained ML Model Inventory](#2-existing-trained-ml-model-inventory)
3. [Dataset & Model Relationships Summary](#3-dataset--model-relationships-summary)
4. [Foundation AI Model Comparison System](#4-foundation-ai-model-comparison-system)
5. [IDE & AI App Builder Comparison System](#5-ide--ai-app-builder-comparison-system)
6. [Tokenizer & Cost-Calculation Implementation](#6-tokenizer--cost-calculation-implementation)
7. [Prompt Optimizer Implementation](#7-prompt-optimizer-implementation)
8. [Actual API & CLI Integration (and Frontend Status)](#8-actual-api--cli-integration-and-frontend-status)
9. [End-to-End Execution Flow vs. Intended 11-Step Workflow](#9-end-to-end-execution-flow-vs-intended-11-step-workflow)
10. [Complete Integration Matrix](#10-complete-integration-matrix)
11. [Duplicated & Unused Components](#11-duplicated--unused-components)
12. [Minimum Required Integration Work & Recommendations](#12-minimum-required-integration-work--recommendations)

---

## 1. Executive Overview & Existing Architecture

Guardvane / PromptShield AI is implemented as a **100% offline Python backend** combining classical scikit-learn TF-IDF classifiers, deterministic security/control regex parsers, an MCDM (WSM / TOPSIS) catalog comparison engine, and a rule-based prompt hardening engine.

### Three Disjoint User/Caller Surfaces Exist Today
No single runtime entrypoint executes all 11 intended product stages together, and **no frontend web application exists in `/Users/francisanto/backend/backendprompt`** (`0` `.ts/.tsx/.js/.jsx/.html/.css` files):

| Surface | Entrypoint | What It Actually Runs | Key Omissions vs. Intended 11-Step Workflow |
| :--- | :--- | :--- | :--- |
| **HTTP API** | `main.py` (`FastAPI` v1.2.0, `5` routes) | `/analyze` (`analyze_prompt`: secret scan + prompt/app security + hybrid task classifier); `/models` & `/models/{id}`; `/compare-models` (foundation model **or** IDE **or** app builder comparison). | No `/optimize` endpoint; no unified `/workflow` endpoint; never invokes `ImplementationScopePredictor`; never performs post-optimization re-analysis; no web UI in repo. |
| **Unified Workflow CLI** | `workflow_cli.py` (via `run_workflow_cli.sh` or `cli.py --workflow`) | Runs `ImplementationScopePredictor` + `TaskClassifier` -> `analyze_prompt()` -> `prompt_optimizer` -> 3-target token diff -> optional IDE **or** Foundation Model comparison -> formatted report. | Omits `APP_BUILDER` comparison; skips **post-optimization security re-analysis**; `estimate_tokens_comparison()` queries `3` **retired** hardcoded models without cost deltas; comparison ignores `ImplementationScopePredictor` outputs; optimizer ignores model/IDE & scope flags. |
| **Main Interactive CLI** | `cli.py` (via `run_cli.sh`) | Interactive menu `[1]` runs `analyze_prompt()` -> `comparison_engine` (24 active models, WSM/TOPSIS) -> `prompt_optimizer` -> **post-optimization `analyze_prompt()` + model re-comparison** -> before/after table. Standalone menus `[4]` IDEs, `[5]` App Builders. | Completely **omits `ImplementationScopePredictor`** (`v1/v2`); sequential menu `[1]` omits IDE & App Builder comparison; `app_risks.get("risk_probabilities", {})` (`L823`) reads a missing dict key so every risk prints `50.0% MEDIUM` confidence. |

---

## 2. Existing Trained ML Model Inventory

*(Runtime version/status incorporates Phase 2 verification findings from `PHASE_2_RUNTIME_EVALUATION_REPORT.md`.)*

| Model Name | Artifact Path | Training Script | Dataset (`Train / Val / Test`) | Labels / Classes | Runtime Loader | Inference Function | API Integration | Workflow Integration | Current Loaded Version | Verified Metrics (Stored/Checked) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Prompt Injection Detector** | `models/prompt_security/model.pkl` *(symlink `models/prompt_security_model.pkl`)* | `ml/train_prompt_security_model.py` *(also wrapped by `training/train_injection_detector.py`)* | `data/clean/mpdd_clean.csv` (`39,116` -> `31,292` base + `880` aug = `32,172` train / No val / `7,824` test) | Binary: `0` (benign), `1` (malicious) | `analyzers/prompt_security_analyzer.py::load_security_model()` (`L25–39`) | `analyze_prompt_security()` (`L42–110`) | `POST /analyze` (via `analyze_prompt()`) | `cli.py` (`L776, L1022`), `workflow_cli.py` (`L431`), `evaluate_models.py` benchmark check | `v2.1.0` | Train Acc `0.9542`; Test Acc `0.9379`, P `0.9594`, R `0.8878`, F1 `0.9222`, ROC-AUC `0.9783` | **Production** *(needs future audited MPDD fix per Phase 2)* |
| **Application Risk Model** | `models/application_security/model.pkl` *(symlink `models/security_risk_model.pkl`)* | `ml/train_security_model.py` | `data/security_risk_dataset.csv` -> `data/raw/security_risk_dataset.csv` (`296` rows: `236` train / No val / `60` test) | Multi-label `15` risks (`sqli`, `xss`, `ssrf`, `idor`, `auth_weakness`, `authz_weakness`, `file_upload`, `path_traversal`, `command_injection`, `csrf`, `sensitive_data`, `prompt_injection`, `data_poisoning`, `model_extraction`, `ai_tool_risk`) | `analyzers/prompt_analyzer.py::load_app_risk_model()` (`L57–71`) *(also `analyzers/vulnerability_detection/application_risk.py`, `ml/predict_security_risk.py`)* | `analyze_application_risks()` (`analyzers/prompt_analyzer.py:80–544`), `predict_security_risks()` (`ml/predict_security_risk.py:55`) | `POST /analyze` (via `analyze_prompt()`) | `cli.py` (`L776, L1022`), `workflow_cli.py` (`L431`) -> feeds `prompt_optimizer` unmitigated risks | Baseline `v1` | Train exact Acc `0.9661`; Test exact Acc `0.7333`, Micro F1 `0.8324`, Macro F1 `0.7793`, Hamming Loss `0.0344` (`path_traversal` F1=`0.0`, `0` pos) | **Production** *(`path_traversal` relies on regex injection until `25`-row patch is merged)* |
| **Task Classifier (Production V1)** | `models/task_classification/model.pkl` *(symlink `models/task_classifier_model.pkl`)* | `ml/train_task_classifier.py`, `training/train_task_classifier.py` | Inline `TASK_DATASET` (`240` rows: `192` train / No val / `48` test) | `6` classes (`code_generation`, `security_analysis`, `data_analysis`, `creative_and_writing`, `reasoning_and_math`, `general_instruction`) mapped alongside `10` heuristic `TARGET_DOMAINS` | `analyzers/model_comparison/task_classifier.py::LocalTaskClassifier._load_model()` (`L141–147`) *(re-exported by `analyzers/prompt_understanding/task_classifier.py`)* | `LocalTaskClassifier.classify_task()` (`L149–317`) | `POST /analyze` & `POST /compare-models` | Used in `analyzers/prompt_analyzer.py:246, 562`, `comparison_engine.compare_prompt()` (`L148` -> `suitability.py`), `cli.py`, `workflow_cli.py` (`L1101`) | `v1` (baseline) | Train Acc `1.0000`; Test Acc `0.7708`, Macro/Weighted F1 `0.7637` | **Production** *(hybridized with `DOMAIN_PATTERNS` regex rules)* |
| **Task Classifier Candidates (`v2`, `v3`, `v4`, `v5`)** | `experiments/task_classifier/{v2_staged,v3_speed_opt,v4_cv_tuned}/model.pkl` (`v5` has no artifact) | `experiments/task_classifier/*/run_*.py`, `train_v5.py` | `data/clean/staged/task_classifier_staged_train.csv` (`771`) / 5-fold CV / frozen `48`-row `TASK_DATASET` test | Same `6` classes | Same `LocalTaskClassifier` interface if `model_path` passed manually | Verified offline in Phase 2 (`v4`) | None | None (not promoted) | `v4_cv_tuned` (`lbfgs C=3.0`) verified | `v4` Test Acc `0.8333`, Macro/Weighted F1 `0.8285` (`v5` Unavailable) | **Experimental** (`v4` ready for benchmark comparison; `v5` gated) |
| **Implementation Scope Predictor (`V2` active / `V1` fallback)** | `models/implementation_scope/{v1,v2}/{feature_pipeline,primary_scope_model,requirement_models,secondary_models}.joblib` | `experiments/implementation_scope/v1/train_baseline.py`, `v2/train_v2.py` | V1: `data/splits/{train:609, val:129, test:131}.csv`; V2: Corpus A `659`, Corpus B `1,659` (`+ batch_01_clean` + `auth_integration_clean`) / `val:129` / `test:131` | `10` targets: `primary_scope` (6 cls), 6 binary flags (`frontend`, `backend`, `database`, `api`, `authentication`, `external_integration`), `complexity` (`high/medium/low`), `design_emphasis`, `task_intent` | `analyzers/implementation_scope_predictor.py::ImplementationScopePredictor.__init__() & load_models()` (`L88–151`) | `scope_predictor.predict()` (`L153–305`) | **None** *(not called by any FastAPI endpoint)* | Called ONLY in `workflow_cli.py:425, 1100` (mapped coarsely to `opt_task_cat`, other 9 targets **not passed downstream**!) | **`v2.0-guardvane`** *(auto-loaded whenever `v2/` exists)* | V1 vs V2 test: V1 wins `primary_scope` (`85.50%` vs `83.97%`), `frontend` (`0.9167` vs `0.8378` F1), `auth` (`0.3902` vs `0.2667` F1); V2 wins `database`, `api`, `ext_integration`, `complexity` (`64.89%` vs `64.12%`) | **Production (workflow CLI only)** *(V2 regression documented in Phase 2; awaiting approval to revert default to V1)* |
| **Prompt Complexity Scoring Model** | `models/complexity/model.pkl` + `models/complexity/metadata.json` | `training/train_complexity_model.py` | Inline `COMPLEXITY_DATASET` (`200`: `160` train / No val / `40` test) | `4` classes: `simple`, `moderate`, `complex`, `extreme` | **None** (`0` callers in repo) | **None** | **None** | Referenced ONLY as static JSON read in `training/evaluate_models.py:80–92` | `v2.0.0` | Train Acc `1.0000`; Test Acc `0.9000`, Macro/Weighted F1 `0.8997` | **Unused / Disconnected** |

*Non-ML Calibration File Verified:* `models/ranker/ranker_weights.json` is produced by `training/train_ranker.py` by running deterministic MCDM WSM evaluation over `comparison_engine`; it is **not** a trained machine-learning artifact.

---

## 3. Dataset & Model Relationships Summary

- **Prompt Security (`mpdd_clean.csv`):** `39,116` rows -> `ml/train_prompt_security_model.py` patches `3,283` mislabeled benign rows in memory via regex before splitting `31,292 / 7,824` (plus `880` training-only augmentations). Audited `data/review/mpdd_label_corrections.csv` (`3,283` rows, preserving Row `10632` *Neuromancer* as malicious `1`) remains unmerged pending review of `163` medium-confidence rows.
- **Application Risk (`data/raw/security_risk_dataset.csv`):** `296` synthetic architectural prompt specifications (`path_traversal=0` positives); `25` candidate patch rows sit unmerged in `data/review/path_traversal_examples.csv` and blocked by `tests/test_end_to_end.py:55, 74`.
- **Task Classifier:** Production V1 (`192/48` split) trains from inline `TASK_DATASET`; `v2–v4` add `579` approved rows (`prompt_classification_dataset_accepted.csv` minus `21` flagged in `task_classifier_synthetic_review.csv`) into `data/clean/staged/task_classifier_staged_train.csv` (`771` rows); candidate `v5` batch (`215` rows) and independent `180`-row eval (`task_classifier_independent_eval_180.csv`) remain pending human review.
- **Implementation Scope (`data/splits/{train,val,test}.csv`):** Derived cleanly via `StratifiedGroupKFold` (`prompt_families.csv`) from `data/clean/implementation_scope_cleaned.csv` (`869` clean rows of `1,000` raw `dev_prompt_requirements.csv`). V2 additionally ingested `50` synthetic rows (`implementation_scope_batch_01_clean.csv`) and `1,000` templated rows (`auth_integration_clean.csv`). `data/clean/independent_eval_dataset.csv` (`36` expert rows) is currently unused.
- **Standalone / Reference Data:** `tests/data/benchmark_evaluation_suite.json` (`30` cases) tests security + comparison conformance; `data/external/owasp_llm_top10_samples.json` (`10` cases) and `data/clean/web_security_payloads.csv` (`500` rows) have no active model or test consumers (except manifest path existence check in `tests/test_analyzers_and_optimizer.py`).

---

## 4. Foundation AI Model Comparison System

Implemented cleanly across **`analyzers/model_comparison/`**:
- `registry.py` (`ModelMetadata`, `ModelPricing`, `ModelRegistry`, singleton `registry`)
- `engine.py` (`ModelComparisonEngine.compare_prompt()`, singleton `comparison_engine`)
- `suitability.py` (`HEURISTIC_CAPABILITY_TIERS`, `get_suitability_breakdown()`, `calculate_suitability()`)
- `ranker.py` (`PRESET_WEIGHTS`, `rank_models_weighted_sum()`, `rank_models_topsis()`, `rank_models()`)
- `tokenizer_adapters.py` (`get_tokenizer_adapter()`, `OpenAITokenizerAdapter`, `GeminiTokenizerAdapter`, `ClaudeTokenizerAdapter`, `GrokTokenizerAdapter`, `DeepSeekTokenizerAdapter`)
- `cost_calculator.py` (`calculate_model_cost()`, `CostBreakdown`)
- `feature_extractor.py` (`PromptFeatureExtractor`, `PromptFeatures`)

### Direct Answers to the 13 Comparison System Questions

1. **Which AI models are currently registered?**
   - **`55` total foundation models** in `registry.py`: **`24` active** (default pool), **`1` preview** (`gemini-3.1-pro-preview`, excluded unless `include_preview=True`), **`7` deprecated**, and **`23` retired**.
   - **Active (`24`):**
     - **OpenAI (`6`):** `gpt-6.2-astra`, `gpt-6.2-sol`, `gpt-6-astra`, `gpt-6-sol`, `gpt-6-luna`, `gpt-4.1`
     - **Google Gemini (`8`):** `gemini-4-carbon`, `gemini-4-argon`, `gemini-4-neon`, `gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.7-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite` *(+ preview `gemini-3.1-pro-preview`)*
     - **Anthropic Claude (`4`):** `claude-fable-5-2`, `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`
     - **xAI Grok (`4`):** `grok-4.7`, `grok-4.6`, `grok-4.3`, `grok-4.20`
     - **DeepSeek (`2`):** `deepseek-v4-pro`, `deepseek-flash`
2. **Which model providers are supported?** `5`: `openai`, `google`, `anthropic`, `xai`, `deepseek`.
3. **What information is stored for each model?** Identity & provenance (`model_id`, `api_model_id`, `aliases`, `display_name`, `provider`, `family`, `lifecycle_status`, `source_url`, `verification_date`, `last_audit_date`, `last_verified_at`, `deprecation_date`, `retirement_date`, `replacement_model_id`, `unverified_fields`), capacity (`context_window_tokens`, `max_output_tokens`, `tokenizer_name`), domain descriptors (`capabilities`, `strengths`, `description`), and structured `ModelPricing` (`input_cost_per_m`, `output_cost_per_m`, `cached_input_cost_per_m`, cache-write rates, `long_context_threshold_tokens` & multipliers, DeepSeek peak/off-peak rates, `pricing_effective_date`, `is_known`, `is_stale`, `thinking_tokens_note`). Zero external provider APIs are called.
4. **How are models ranked?** `ModelComparisonEngine.compare_prompt()` (`engine.py:122–302`) extracts `PromptFeatures`, classifies the prompt via `task_classifier.classify_task()`, runs `get_tokenizer_adapter(model_id).count_tokens()`, computes `calculate_model_cost()`, evaluates `calculate_suitability()`, and ranks via WSM or TOPSIS (`rank_models()`), sorting descending by `(score, suitability_score, -total_cost_usd)`.
5. **Which scoring criteria are used?**
   - Top-level MCDM criteria (`ranker.py:40–61`): **`suitability`** (benefit), **`cost`** (cost, log10 inverted), and **`context`** (benefit, log10 `context_window_tokens`). Presets: `balanced` (`0.45 / 0.35 / 0.20`), `cost_optimized` (`0.20 / 0.70 / 0.10`, plus `0.5x` penalty when `suitability < 0.50`), `quality_optimized` (`0.80 / 0.05 / 0.15`), `long_context` (`0.25 / 0.25 / 0.50`), or `custom_weights`. Latency is omitted (`latency_ms=None`).
   - Inner `suitability` criteria (`suitability.py:21–26`): `task_alignment` (`0.35`), `code_aptitude` (`0.35`), `complexity_fit` (`0.20`), `context_headroom` (`0.10`).
6. **Is WSM or TOPSIS actually used at runtime?** **Both are real and live.** `WEIGHTED_SUM` is default across `POST /compare-models`, `cli.py`, and `workflow_cli.py`; `TOPSIS` (`rank_models_topsis`, `ranker.py:346–502`) executes cleanly whenever selected in `POST /compare-models` (`method="topsis"`) or `cli.py` (option `2`). `workflow_cli.py` does not expose TOPSIS interactively.
7. **Are benchmark scores real, estimated or manually entered?** **Manually entered heuristic rubric tiers.** Every active/legacy model has a manually assigned float score (`0.78–0.99`) and role (`flagship`, `standard`, `lightweight`) in `suitability.py::HEURISTIC_CAPABILITY_TIERS` (`L30–93`). Every ranked result explicitly sets `benchmark_status = "unavailable (offline platform does not fabricate third-party benchmark scores)"` and `score_type = "heuristic_recommendation_score"`.
8. **Is token calculation performed separately for each model?** **Yes** inside `compare_prompt()` (`engine.py:179–181`), per `model.model_id`: exact local `tiktoken` (`o200k_base` / `cl100k_base`, `confidence=1.0`) for OpenAI vs. provider-specific offline heuristic formulas for Gemini, Claude, Grok, and DeepSeek (`is_exact=False, confidence=None`). *(Separately, `workflow_cli.py:351` runs a simplified 3-model comparison using retired IDs.)*
9. **Is cost calculated using the correct model-specific pricing?** **Yes for published static unit rates, cached rates, peak/off-peak, and long-context thresholds** (`cost_calculator.py:83–141`), **with 3 practical limits**: (a) output tokens use global keyword heuristics (`PromptFeatureExtractor`, `80–4096`) rather than model-specific verbosity/reasoning overhead; (b) `engine.py:183–187` invokes `calculate_model_cost()` without exposing `cached_input_ratio` (`0.0`) or `pricing_tier_mode` (`"off_peak"`) to `/compare-models`; (c) non-OpenAI costs inherit heuristic token approximations.
10. **Does task classification influence model ranking?** **Yes**, via `suitability.py:124–166`. `task_alignment` (`0.35`) and `is_coding_domain -> code_aptitude` (`0.35`) read `TaskClassificationResult.predicted_category`, `confidence`, `top_categories`, and `detected_domains`. Because `LocalTaskClassifier` relies primarily on `DOMAIN_PATTERNS` regexes ahead of ML probabilities (`task_classifier.py:235–265`), regex-matched domain signals dominate whenever present.
11. **Does prompt complexity influence ranking?** **Partially (heuristic score only).** `suitability.py:181–186` uses heuristic `features.complexity_score` (`>=0.40` prefers flagship, `<=0.25` prefers lightweight), and `features.estimated_output_tokens` affects cost. **Neither `models/complexity/model.pkl` nor `ImplementationScopePredictor.complexity` affects ranking.**
12. **Does the optimizer use the selected model recommendation?** **No.** `prompt_optimizer.optimize_prompt()` (`analyzers/prompt_optimizer.py:64–70`) takes no model ID, provider, context window, or comparison output.
13. **Is the comparison system connected to the actual user-facing workflow?** **Yes in HTTP API & both CLIs, though unevenly integrated:** Active in `POST /compare-models` (all 3 categories), `cli.py` menu `[1]` (Foundation Models before + after optimization) & menus `[3, 4, 5]`, and `workflow_cli.py` (optional Foundation Model or IDE comparison only, skipped by default, never re-run post-optimization). **No web frontend exists in this repository.**

---

## 5. IDE & AI App Builder Comparison System

IDE Assistants and AI App Builders are stored in **`analyzers/model_comparison/registry.py`** as distinct categories (`ProductCategory.IDE_ASSISTANT` and `ProductCategory.APP_BUILDER`) and **never mixed** with Foundation Models during ranking.

| Tool Requested in Audit | Present in Registry? | Product ID & Category | Stored Attributes & Rubric Scores | Exposed Where? |
| :--- | :---: | :--- | :--- | :--- |
| **Cursor** | Yes | `cursor` (`IDE_ASSISTANT`, Anysphere) | `editor_integration`, `supported_models`, pricing `$0–$200/mo`, 7 manual rubric scores (`0.85–0.95`) | `GET /models?category=ide_assistant`, `POST /compare-models`, `cli.py` `[4]`, `workflow_cli.py` `[2/4]`, `analyzers/ide_comparison/` |
| **Windsurf** | Yes | `windsurf` (`IDE_ASSISTANT`, Codeium) | Same (`0.84–0.94` rubric scores, `$0–$200/mo`) | Same as Cursor |
| **GitHub Copilot** | Yes | `github-copilot` (`IDE_ASSISTANT`, GitHub / Microsoft) | Lists `VS Code`, `JetBrains`, `Visual Studio`, `Xcode`, `Neovim`, `GitHub Web / CLI`; `$0–$100/mo`; 7 rubric scores (`0.85–0.98`) | Same as Cursor |
| **Google Antigravity** *(additional)* | Yes | `google-antigravity` (`IDE_ASSISTANT`, Google) | Desktop/IDE/CLI/extensions (`0.87–0.98` rubric scores) | Same as Cursor |
| **Standalone VS Code AI extensions** *(e.g. Cline, Continue, Roo Code, Amazon Q)* | **No** | — | VS Code appears only inside `github-copilot.editor_integration` and `google-antigravity.editor_integration`, not as separate registered tools. | Missing |
| **Lovable** | Yes | `lovable-dev` (`APP_BUILDER`, Lovable) | React/Vite/Supabase/RLS/GitHub sync; `$0–$50+/mo`; 6 rubric scores (`0.87–0.96`) | `GET /models?category=app_builder`, `POST /compare-models` (`app_builder`), `cli.py` `[5]` *(Missing from `workflow_cli.py`!)* |
| **Bolt (`Bolt.new`)** | Yes | `bolt-new` (`APP_BUILDER`, StackBlitz) | WebContainers/Express/Supabase; `$0–$30/mo`; 6 rubric scores (`0.84–0.92`) | Same as Lovable |
| **Vercel v0** | Yes | `v0-dev` (`APP_BUILDER`, Vercel) | React/Next.js/Tailwind/shadcn; `$0–$100/mo`; 6 rubric scores (`0.72–0.98`, notes BYO backend) | Same as Lovable |
| **Replit Agent** *(additional)* | Yes | `replit-agent` (`APP_BUILDER`, Replit) | Full Linux runtime FastAPI/Django/Express/PostgreSQL; `$0–$100/mo`; 6 rubric scores (`0.85–0.98`) | Same as Lovable |

### Ranking & Workflow Integration Reality
- **Criteria & Presets (`ranker.py:551–624`):**
  - `IDE_ASSISTANT` (`7` criteria, presets `balanced`, `agentic_power`, `ecosystem_integration`, `privacy_enterprise`): `multi_file_agent`, `repo_indexing`, `terminal_execution`, `model_flexibility`, `ecosystem_integration`, `privacy_controls`, `plan_affordability`.
  - `APP_BUILDER` (`6` criteria, presets `balanced`, `full_stack`, `frontend_ui`, `code_ownership`): `full_stack_backend`, `frontend_ui_quality`, `deployment_hosting`, `code_export_github`, `autonomous_iteration`, `pricing_accessibility`.
- **Disconnected Signals:** `rank_products()` (`ranker.py:672–695`) boosts weights strictly via naive substring keywords in `prompt_text` (e.g., `"monorepo"`, `"postgres"`, `"tailwind"`, `"github"`). It **does NOT consume `TaskClassifier` or `ImplementationScopePredictor`** (`primary_scope`, `frontend_required`, `backend_required`, `database_required`, `authentication_required`), even when `workflow_cli.py` already predicted them right before comparison! Moreover, `analyzers/ide_comparison/` (`engine.py`, `registry.py`, `scoring.py`) is an extra facade layer over `analyzers/model_comparison/`.

---

## 6. Tokenizer & Cost-Calculation Implementation

1. **Per-Model Dispatcher (`analyzers/model_comparison/tokenizer_adapters.py:440–458`):**
   - `gpt*`, `o1*`, `o3*`, `o4*` -> `OpenAITokenizerAdapter` using **`tiktoken`** (`o200k_base` for `gpt-4o/4.1/4.5/5/6/o1/o3/o4`, `cl100k_base` fallback; sets `token_count_method="exact"`, `token_count_confidence=1.0`, explicit `fallback_used=True` on error).
   - `gemini*` -> `GeminiTokenizerAdapter` (`_estimate_offline_tokens`, `en_char_ratio=3.60` code / `4.15` prose, `token_count_method="approximate"`, `confidence=None`).
   - `claude*` -> `ClaudeTokenizerAdapter` (`3.50` code / `3.95` prose, `approximate`, `confidence=None`).
   - `grok*` -> `GrokTokenizerAdapter` (`3.55` code / `4.05` prose, `approximate`, `confidence=None`).
   - `deepseek*` -> `DeepSeekTokenizerAdapter` (`3.20` code / `3.33` prose, `0.60` CJK tok/char, `approximate`, `confidence=None`).
   - Unknown ID -> `UnsupportedTokenizerAdapter` (`chars / 4.0`, `unsupported`, `fallback_used=True`).
2. **Stale Comparison Helper in `workflow_cli.py:351–401`:** Hardcodes only 3 legacy/retired targets (`gpt-4o`, `claude-3-5-sonnet-20241022`, `gemini-1.5-pro`) rather than reading active models from `registry`, and omits cost comparison entirely.
3. **Cost Engine (`analyzers/model_comparison/cost_calculator.py:40–164`):** Handles standard USD/1M rates, DeepSeek peak vs off-peak rates (defaulting to `off_peak`), long-context multipliers (`> threshold` or `>= threshold` for xAI), cached input pricing (default `0.0` hit ratio), unknown pricing (`None` instead of `$0.00`), and itemized assumptions/limitations (`is_estimate=True`).

---

## 7. Prompt Optimizer Implementation

`analyzers/prompt_optimizer.py` (`LocalPromptOptimizer.optimize_prompt()`, `L64–370`, singleton `prompt_optimizer`) performs 100% offline deterministic prompt rewriting:
- **Secret Substitution (`L94–149`):** Scans prompt with `PATTERNS` from `analyzers/sensitive_data_detector.py` and replaces hardcoded secrets in-place with `os.environ.get("...")` (`OPENAI_API_KEY`, `DATABASE_URL`, `AWS_ACCESS_KEY_ID`, `DB_PASSWORD`, `API_SECRET_KEY`).
- **Inputs Actually Used:** `prompt`, `security_analysis` (inspects `prompt_security.is_malicious` and `application_risks.{detected_risks, mitigated_surfaces, declared_controls}`), `task_category` (`task_category` param is mostly copied straight onto `OptimizationResult` metadata without altering structural template logic except fallback `"educational"` vs `"adversarial_test"` vs `"code_generation"` at `L358`), and `user_clarification`.
- **Structural Branches:** (1) `is_educational` -> Big-O / conceptual template (`L283–298`); (2) `is_adversarial` -> `<user_input>` quarantine threat-modeling template (`L299–313`); (3) default engineering -> `### Core Objective`, `### Implementation Requirements & Context`, `### Recommended Security Controls & Constraints`, `### Edge Cases & Input Validation`, `### Expected Output Format` (`L314–346`).
- **Context Ignored:** Does **not** receive or use `ImplementationScopePredictor` flags (`frontend/backend/database/api/auth/external_integration_required`, `complexity`, `design_emphasis`, `task_intent`), `Models` selection / context window, or `IDE / App Builder` choice. Notably, `optimizer/rules/*` and `optimizer/templates/*` implement an unused modular decomposition of essentially the same rules/templates while `analyzers/prompt_optimizer.py` runs monolithically.

---

## 8. Actual API & CLI Integration (and Frontend Status)

| Entrypoint | Route / Function | Downstream Components Called |
| :--- | :--- | :--- |
| **`main.py`** | `GET /` (`L32`) | Static health check. |
| **`main.py`** | `POST /analyze` (`L37`) | `analyze_prompt()` -> `task_classifier` + `analyze_prompt_security()` + `analyze_application_risks()` + `detect_sensitive_data()`. |
| **`main.py`** | `GET /models`, `GET /models/{model_id}` (`L47, L177`) | `registry` across `foundation_model`, `ide_assistant`, `app_builder`. |
| **`main.py`** | `POST /compare-models` (`L263`) | `comparison_engine.compare_prompt()` for single selected `category` (`foundation_model` \| `ide_assistant` \| `app_builder`). |
| **`workflow_cli.py`** | `run_workflow_cli()` (`L1063–1180`) | `scope_predictor.predict()` -> `task_classifier.classify_task()` -> user scope confirm -> `run_complete_promptshield_analysis()` (`analyze_prompt`, `mask_sensitive_text`, `generate_recommendations`, `prompt_optimizer`, `estimate_tokens_comparison`) -> optional `ide_comparison_engine.compare()` / `run_model_comparison()` -> `format_consolidated_report()`. |
| **`cli.py`** | `cli_complete_end_to_end_workflow()` (`L706–1258`) + menus `[2–8]` | Menu `[1]` runs `analyze_prompt()` -> `comparison_engine` -> `prompt_optimizer` -> **re-runs `analyze_prompt()`** -> **re-runs `comparison_engine`** -> before/after delta summary (token/cost delta!). Menus `[4, 5]` compare IDEs and App Builders separately. |
| **Web Frontend** | *(None in repo)* | **Missing.** Zero HTML/CSS/JS/TS/React files exist in `/Users/francisanto/backend/backendprompt`, and `main.py` has no CORS middleware or UI routes. *(A frontend may live in a separate repo, uninspected here.)* |

---

## 9. End-to-End Execution Flow vs. Intended 11-Step Workflow

Tracing stages **A–J** across the backend today:

- **A. Sensitive Data Detection:** `analyzers/sensitive_data_detector.py::detect_sensitive_data()` (`L78–124`) scans locally with `9` compiled regex patterns (OpenAI, Anthropic, Google, GitHub, AWS, JWT, private key headers, DB URIs, hardcoded passwords) before any remote service could ever see a prompt (system is `100%` offline); `redact_secret()` masks matches (`prefix...suffix`); zero persistence/storage on disk; `LocalPromptOptimizer` independently runs `PATTERNS` (`L95`) to substitute `os.environ.get(...)` cleanly.
- **B. Security Analysis:** `analyze_prompt()` (`analyzers/prompt_analyzer.py:547–638`) runs **separately** (never merges into one mixed score): (1) `analyze_prompt_security()` (`models/prompt_security/model.pkl`) gives binary injection classification + probability; (2) `analyze_application_risks()` combines `models/application_security/model.pkl`, multi-segment inference (`get_security_relevant_segments()` on >35 words), `security_controls_extractor` (`declared_controls`, `declared_negations`, weakened controls), domain scoping (`xss`, `ssrf`, `sqli`, `model_extraction`, `command_injection`, pure frontend/data rules), explicit confirmed-vulnerability regex injection (including `path_traversal`), and `3`-tier evidence partitioning (`confirmed_vulnerability`, `potential_attack_surface`, `not_identified_from_info`).
- **C. Task Classification & Requirements Extraction:** Two separate analyzers operate side-by-side without wiring their full outputs together cleanly:
  - `task_classifier` (`LocalTaskClassifier`) outputs `primary_domain` / `predicted_category` and feeds `analyze_prompt()`, `comparison_engine.compare_prompt()`, `cli.py`, and `workflow_cli.py`.
  - `scope_predictor` (`ImplementationScopePredictor`, `v2` active with `v1` recommended temporary baseline in Phase 2) outputs `primary_scope`, `6` requirement flags (`frontend`, `backend`, `database`, `api`, `auth`, `external_integration`), `complexity`, `design_emphasis`, and `task_intent` — **ONLY called in `workflow_cli.py`**, and only `selected_scope_id` (user-confirmed) maps coarsely to `opt_task_cat`. None of the `6` binary flags or `task_intent` propagate into `comparison_engine` or `prompt_optimizer`.
- **D. Complexity:** `models/complexity/model.pkl` is **never called anywhere**. Runtime instead has *two unrelated complexity estimates*: `PromptFeatureExtractor.complexity_score` (`[0.1..1.0]` used inside `comparison_engine` suitability scoring) and `ImplementationScopePredictor.complexity` (`high/medium/low` printed only in `workflow_cli.py` display, unused elsewhere).
- **E. Token & Cost Intelligence:** Runs per-model in `engine.py` (using `tiktoken` for OpenAI, offline heuristics for 4 non-OpenAI providers, `calculate_model_cost` USD math). `workflow_cli.py`'s pre/post token diff only uses 3 retired models and skips cost.
- **F & G. Foundation Model & IDE/App Builder Comparison:** Implemented cleanly in `analyzers/model_comparison/` (plus thin `analyzers/ide_comparison/` facade), using `TaskClassifier` + `PromptFeatureExtractor` for Foundation Models and manual rubric criteria + prompt substring boosts for IDEs (`4`) & App Builders (`4`). Never receives `ImplementationScopePredictor` outputs, and never automatically runs both IDEs + App Builders + Models in one unified API or CLI call.
- **H. Prompt Optimization:** Receives original `prompt`, `security_analysis`, `task_category`, `user_clarification`. **Missing inputs:** `ImplementationScopePredictor` requirements/complexity/intent, `models/complexity`, selected AI model, selected IDE / App Builder.
- **I. Post-Optimization Validation:** Implemented end-to-end **ONLY in `cli.py:1022–1105`** (rescans `opt_res.optimized_prompt` with `analyze_prompt()`, compares secret resolution / injected controls / mitigated surfaces, AND re-runs `comparison_engine.compare_prompt()` to report token/cost/suitability deltas). **Missing in `workflow_cli.py` and `main.py`!**
- **J. Final Response & Frontend Display:** FastAPI returns clean Pydantic/dict JSON on separate endpoints (`/analyze`, `/compare-models`); CLIs format rich terminal tables (`cli.py` Sections A–H vs `workflow_cli.py` Sections 1–13); **no web frontend renders any stage in this repo.**

---

## 10. Complete Integration Matrix

| Workflow Stage | Existing Module | Exact Source Path | Trained Model or Deterministic Logic | Connected to Next Stage? | Frontend Visible? | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Prompt Submission** | FastAPI & CLIs | `main.py:37`, `cli.py:736`, `workflow_cli.py:1079` | Deterministic I/O / Pydantic validation | Yes | Missing in repo (API/CLI only) | **Partially implemented** *(no web UI, 2 separate CLIs)* |
| **2. Sensitive Data Scan** | Sensitive Data Detector | `analyzers/sensitive_data_detector.py::detect_sensitive_data()` | Deterministic (`9` regex patterns + redaction) | Yes (feeds `cli.py`, `workflow_cli.py`, `optimizer` re-scans `PATTERNS`) | Missing in repo (API/CLI only) | **Fully implemented and connected** *(backend)* |
| **3. Security & Vulnerability Analysis** | Prompt Security + App Risk | `analyzers/prompt_security_analyzer.py`, `analyzers/prompt_analyzer.py` | Hybrid: 2 trained ML models (`mpdd`, `security_risk_dataset`) + deterministic controls/negations/regexes (`path_traversal` ML `0` pos masked by regex) | Yes (passes `security_analysis` dict to `prompt_optimizer`) | Missing in repo (API/CLI only) | **Partially implemented** *(backend connected; `path_traversal` ML unlearned & `cli.py:823` confidence bug)* |
| **4. Task Classification** | Local Task Classifier | `analyzers/model_comparison/task_classifier.py::classify_task()` | Hybrid: `models/task_classification/model.pkl` + regex `DOMAIN_PATTERNS` | Yes (flows into `analyze_prompt` & `comparison_engine` suitability) | Missing in repo (API/CLI only) | **Fully implemented and connected** *(backend; `v4` awaits comparison/promotion)* |
| **5a. Scope & Requirements Extraction** | Implementation Scope Predictor | `analyzers/implementation_scope_predictor.py::predict()` | Trained ML (`v2` active, `10` TF-IDF+LogReg heads; `v1` recommended baseline) | **No** *(only printed in `workflow_cli.py`; 6 flags & intent ignored by comparison/optimizer; absent from `main.py` & `cli.py`)* | Missing in repo (`workflow_cli` only) | **Implemented but disconnected** |
| **5b. Complexity Classification (ML)** | Complexity Scoring Model | `models/complexity/model.pkl` (`training/train_complexity_model.py`) | Trained ML (`4`-tier TF-IDF + LogReg on `200` inline samples) | **No** | Missing in repo | **Unused legacy component** |
| **5c. Structural Features & Heuristic Complexity** | Prompt Feature Extractor | `analyzers/model_comparison/feature_extractor.py::extract_features()` | Deterministic regex/structural score & output-token rules | Yes (flows into `comparison_engine` & `suitability.py`) | Missing in repo (API/CLI only) | **Fully implemented and connected** *(backend)* |
| **6. Token & Cost Comparison** | Tokenizers & Cost Calculator | `analyzers/model_comparison/tokenizer_adapters.py`, `cost_calculator.py` | Hybrid (`tiktoken` exact OpenAI + offline approx 4 providers + static pricing tables) | Yes (feeds `rank_models`) | Missing in repo (API/CLI only) | **Fully implemented and connected** *(in `comparison_engine`; `workflow_cli.py` copy uses 3 retired models)* |
| **7. Foundation Model Comparison** | Comparison Engine & Ranker | `analyzers/model_comparison/engine.py`, `ranker.py`, `suitability.py`, `registry.py` | Deterministic MCDM (`WSM` / `TOPSIS`) + manual `HEURISTIC_CAPABILITY_TIERS` + `TaskClassifier` | **No** *(recommended model NOT passed to optimizer)* | Missing in repo (API/CLI only) | **Partially implemented** *(works via API/CLIs; disconnected from optimizer & `ScopePredictor`)* |
| **8a. IDE Assistant Comparison** | Model/IDE Comparison & Registry | `analyzers/model_comparison/{engine,registry,ranker}.py` + `analyzers/ide_comparison/` wrapper | Deterministic MCDM on manual rubric scores + raw prompt keywords | **No** *(ignores `ScopePredictor` & `TaskClassifier`; not passed to optimizer)* | Missing in repo (API/CLI only) | **Partially implemented** *(standalone IDE works; ignores upstream ML scope)* |
| **8b. AI App Builder Comparison** | App Builder Registry & Ranker | `analyzers/model_comparison/{engine,registry,ranker}.py` (`ProductCategory.APP_BUILDER`) | Deterministic MCDM on manual rubric scores + raw prompt keywords | **No** *(absent from `workflow_cli.py`; omitted in `cli.py [1]`; not passed to optimizer)* | Missing in repo (`POST /compare-models`, `cli.py [5]`) | **Partially implemented** |
| **9. Prompt Optimization** | Local Prompt Optimizer | `analyzers/prompt_optimizer.py::optimize_prompt()` | Deterministic regex redaction, rules & templates | Yes in `cli.py`; **No** in `workflow_cli.py` & `main.py` | Missing in repo (CLIs only; **no API route!**) | **Partially implemented** *(missing `/optimize` API, ignores model/IDE/scope flags; duplicate `optimizer/` pkg)* |
| **10. Post-Optimization Re-Analysis** | Re-evaluation Loop | `cli.py:1022–1105` *(ONLY exists in `cli.py`)* | Calls `analyze_prompt(opt)` + `comparison_engine.compare_prompt(opt)` | Yes -> before/after diff in `cli.py` | Missing in repo (`cli.py` only) | **Partially implemented** *(exists in `cli.py`, missing in `workflow_cli.py` & `main.py`)* |
| **11. Final Report / Unified Display** | Formatters & HTTP Responses | `cli.py`, `workflow_cli.py:666`, `main.py` | Deterministic formatting / JSON schemas | Terminal output or JSON per endpoint | **Missing** | **Missing** *(no frontend in repo; CLI split across 2 scripts)* |

---

## 11. Duplicated & Unused Components

| Item | Location(s) | Exact Issue |
| :--- | :--- | :--- |
| **Dual CLI Orchestrators** | `cli.py` (`2,217` lines) vs. `workflow_cli.py` (`1,189` lines) | Split feature set: `cli.py` has post-opt security re-analysis, post-opt model comparison, TOPSIS menu, & App Builders; `workflow_cli.py` has `ImplementationScopePredictor` & IDE+Model combined view (`mask_sensitive_text`, `generate_recommendations`, `RISK_METADATA` imported back from `cli.py`). |
| **IDE Comparison Wrapper** | `analyzers/ide_comparison/{__init__,engine,registry,scoring}.py` | Wraps `analyzers/model_comparison/` identically; `scoring.py::score_ide_assistant()` reimplements simplified WSM separate from `ranker.py::rank_products()` and is **never called by `IDEComparisonEngine.compare()`**. |
| **Parallel Optimizer Package** | `optimizer/{rules/*,templates/*}` (`optimizer/` total ~280 lines) | Modular rules/templates tested only by `tests/test_analyzers_and_optimizer.py`, while runtime `analyzers/prompt_optimizer.py` duplicates rule logic inline without importing `optimizer/rules/` or `optimizer/templates/`. |
| **Pass-Through Analyzer Subpackages** | `analyzers/vulnerability_detection/{application_risk,injection_detector,sensitive_data}.py`, `analyzers/security_requirements/*`, `analyzers/prompt_understanding/{feature_extractor,intent_analyzer}.py` | `vulnerability_detection` & `security_requirements` re-export top-level modules or duplicate `load_app_risk_model()` solely for package structure / `test_analyzers_and_optimizer.py`. `IntentAnalyzer` (`intent_analyzer.py`) and `prompt_understanding/feature_extractor.py` have zero production callers. |
| **Duplicate / Retired Tokenizer Table** | `workflow_cli.py:351–401` (`estimate_tokens_comparison`) | Hardcodes `gpt-4o`, `claude-3-5-sonnet-20241022`, `gemini-1.5-pro` (all retired in `registry.py`), duplicating `engine.py` tokenizer loop without pricing. |
| **Dual Training Entrypoints** | `ml/train_task_classifier.py` vs. `training/train_task_classifier.py`; `ml/train_prompt_security_model.py` vs. `training/train_injection_detector.py` | Parallel entrypoints; `ml/train_task_classifier.py` still writes `models/task_classifier_model.pkl` symlink path (`L419`) while `training/train_task_classifier.py` writes both canonical & symlink. |
| **Unused Complexity ML Model** | `models/complexity/model.pkl` (`training/train_complexity_model.py`) | Never loaded in `analyzers/`, `main.py`, `cli.py`, or `workflow_cli.py`. |
| **Cached Evaluation Wrapper** | `training/evaluate_models.py` | Reads stale JSONs + fake fallback numbers instead of running live model inference; omits `Application Risk` & `Implementation Scope V1/V2` (detailed in Phase 2 report). |
| **Silent Zero-Prob Display Bug** | `cli.py:823, 837` | Reads `app_risks.get("risk_probabilities", {})`, which `analyze_application_risks()` never populates — forcing all detected app risks in `cli.py` menu `[1]` to display `50.0% MEDIUM`. |
| **Unused Dataset & Doc Assets** | `data/clean/independent_eval_dataset.csv` (`36`), `data/external/owasp_llm_top10_samples.json` (`10`), `data/clean/web_security_payloads.csv` (`500`) | Zero runtime/test usage (`web_security_payloads.csv` checked only for existence via `dataset_manifest.json`); `data/external/README.md` & `ARCHITECTURE.md` reference non-existent `jailbreak_prompts_reference.json` & `REPOSITORY_CLEANUP_REPORT.md`. |

---

## 12. Minimum Required Integration Work & Recommendations

Focused strictly on connecting what **already exists** with minimum disruption:

1. **Preserve & Reuse What Already Works Complete End-to-End:**
   - Keep `analyzers/sensitive_data_detector.py`, `analyzers/prompt_security_analyzer.py`, `analyzers/prompt_analyzer.py` (with `security_controls_extractor` + `segmentation`), `analyzers/model_comparison/{registry,engine,ranker,suitability,tokenizer_adapters,cost_calculator,feature_extractor}.py`, and `analyzers/prompt_optimizer.py`. **Do not rebuild comparison, WSM/TOPSIS, pricing, or security engines.**
2. **Retain vs. Evaluate Existing ML Models:**
   - **Retain in Production:** `Prompt Injection Detector` (`v2.1.0`), `Application Risk Model`, `Task Classifier V1`, and **switch `ImplementationScopePredictor` default back to `V1` (`v1.0-baseline`)** as specified in `PHASE_2_RUNTIME_EVALUATION_REPORT.md` (with `v2` preserved behind an explicit flag).
   - **Evaluate Further Before Promotion / Retirement:** Run controlled comparison of experimental `Task Classifier v4_cv_tuned` (`0.8333` test vs `0.7708` V1) + human-reviewed `v5`; formally deprecate/remove `models/complexity/model.pkl` (or validate if needed) since heuristic complexity + Scope complexity already exist.
3. **Minimal High-Value Connections Needed (Without Redesigning):**
   - **Pass `ImplementationScopePredictor` outputs forward:** Thread the 6 requirement flags (`frontend`, `backend`, `database`, `api`, `authentication`, `external_integration`), `primary_scope`, and `task_intent` into `comparison_engine` (weighting IDE vs App Builder vs Foundation Model criteria sensibly) and into `prompt_optimizer.optimize_prompt()` (so optional tech hints / frontend vs backend constraints respect predicted requirements).
   - **Consolidate the Missing Pipeline Links Between `cli.py`, `workflow_cli.py`, and `main.py`:**
     - Expose `scope_predictor`, `prompt_optimizer.optimize_prompt()`, and post-optimization `analyze_prompt()` + `comparison_engine` deltas via FastAPI (`POST /optimize` or `POST /workflow`) so any external/future frontend can consume all 11 stages cleanly over HTTP.
     - Add **post-optimization re-analysis** (`cli.py:1022` logic) and `ProductCategory.APP_BUILDER` comparison to `workflow_cli.py`, and fix `workflow_cli.py:351` `estimate_tokens_comparison()` to read active models from `registry` instead of retired `gpt-4o`/`claude-3-5-sonnet`/`gemini-1.5-pro`.
   - **Fix `cli.py:823`:** Populate per-label probabilities in `analyze_application_risks()` or remove the broken `0.5` fallback in `cli.py`.
   - **Optional Light Wiring:** Pass top ranked `model_id` / context budget & selected tool (`IDE` vs `App Builder`) into `prompt_optimizer` strictly for lightweight formatting/constraint tailoring without altering deterministic safety rules.
4. **Genuinely Missing From This Repository:**
   - **Web Frontend UI** (zero frontend files live in this repository; must be built or connected from its separate repository once `/optimize` & `/workflow` API endpoints are exposed + CORS configured in `main.py`).
   - **Standalone VS Code AI extensions** in `registry.py` (if desired separately from `github-copilot`).
   - **Calibrated Empirical Benchmarks & Non-OpenAI Exact Tokenizers:** Remain offline unavailable / heuristic by design (no remote provider SDK calls).

