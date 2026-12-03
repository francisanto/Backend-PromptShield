# API & CLI Reference

All HTTP routes and terminal entrypoints operate 100% locally without calling external LLM provider APIs.

---

## 1. FastAPI Backend (`main.py`, v1.2.0)

Start locally:
```bash
.venv/bin/uvicorn main:app --reload --port 8000
# Swagger UI: http://localhost:8000/docs
```

### Endpoints Summary

| Method & Path | Response Schema | Purpose |
| :--- | :--- | :--- |
| `GET /` | JSON message | Health check (`{"message": "PromptShield AI backend is running"}`). |
| `POST /analyze` | `Dict[str, Any]` | Runs secret scan, prompt injection classifier, application risk analyzer, controls/negations, and task classifier. |
| `GET /models` | `List[ModelMetadataSchema]` | Lists registered items filtered by `category`, `provider`, `include_deprecated`, `include_preview`, and `status`. |
| `GET /models/{model_id}` | `ModelMetadataSchema` | Fetches metadata, capabilities, lifecycle dates, and pricing for any foundation model, IDE, or app builder (404 if unknown). |
| `POST /compare-models` | `ModelComparisonResponse` | Runs local comparison & ranking (`WSM` or `TOPSIS`) for a single category (`foundation_model`, `ide_assistant`, or `app_builder`). |
| `POST /workflow` | `WorkflowResponse` | Executes the complete unified pipeline (`analyzers/workflow_orchestrator.py::execute_unified_workflow`) with before/after re-analysis. |
| `POST /optimize` | `OptimizeResponse` | Runs security analysis, scope prediction, deterministic optimization, post-opt re-analysis, and active token/cost deltas. |

### Request Schemas (`models/schemas.py`)

#### `POST /analyze` (`PromptRequest`)
| Field | Type | Default | Description / Validation |
| :--- | :--- | :--- | :--- |
| `prompt` | `str` | *(required)* | Non-empty prompt text (`strip()` checked). |
| `analysis_mode` | `AnalysisMode` | `"both"` | `"prompt_security"`, `"application_risk"`, or `"both"`. |
| `task_version` | `Optional[str]` | `"v1"` | `"v1"` (production baseline) or `"v4"` (CV-tuned candidate). |

#### `GET /models` Query Parameters
- `category`: `"foundation_model"` (default; aliases `"model"`, `"models"`), `"ide_assistant"` (`"ide"`, `"ides"`), or `"app_builder"` (`"builder"`, `"builders"`). Invalid values return `400`.
- `provider`: Case-insensitive provider/vendor substring or exact filter.
- `include_deprecated`: `bool = False` (includes `deprecated`/`retired` models or `discontinued` products).
- `include_preview`: `bool = False` (includes `preview` foundation models such as `gemini-3.1-pro-preview`).
- `status`: Optional lifecycle/availability status (`active`, `deprecated`, `retired`, `preview`, `unverified` for foundation models).

#### `POST /compare-models` (`ModelComparisonRequest`)
| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `prompt` | `str` | *(required)* | Non-empty prompt text. |
| `category` | `ProductCategoryEnum` | `"foundation_model"` | `"foundation_model"`, `"ide_assistant"`, or `"app_builder"`. |
| `method` | `RankingMethodEnum` | `"weighted_sum"` | `"weighted_sum"` or `"topsis"`. |
| `preset` | `Optional[str]` | `"balanced"` | Foundation models: `balanced`, `cost_optimized`, `quality_optimized`, `long_context`. IDEs/App Builders have category-specific presets. |
| `custom_weights` | `Optional[Dict[str, float]]` | `None` | Normalized automatically; falls back to preset weights if invalid/all-zero. |
| `models` | `Optional[List[str]]` | `None` | Explicit subset of model/product IDs. |
| `expected_output_tokens` | `Optional[int]` | `None` | Manual output token override for foundation model cost calculations. |
| `include_deprecated` | `Optional[bool]` | `False` | Include deprecated/retired/discontinued items. |
| `include_preview` | `Optional[bool]` | `False` | Include preview foundation models. |
| `task_version` | `Optional[str]` | `"v1"` | `"v1"` or `"v4"`. |

#### `POST /workflow` (`WorkflowRequest`)
Includes `prompt`, `analysis_mode`, `scope_version` (`"v1"` default or `"v2"`), `task_version` (`"v1"` default or `"v4"`), `selected_scope_id` (`frontend`, `backend`, `full_stack`), `user_clarification`, `method`, `preset`, `custom_weights`, `models`, `ide_ids`, `app_builder_ids`, `expected_output_tokens` (`ge=1`), `include_deprecated`, `include_preview`, `include_foundation_models` (`True` default), `include_ide_comparison` (`None` uses relevance detection), `include_app_builder_comparison` (`None` uses relevance detection), and `selected_model_id` (validated against `registry.get_foundation_model`, returning `404` if missing).

#### `POST /optimize` (`OptimizeRequest`)
Accepts `prompt`, `scope_version` (`"v1"`/`"v2"`), `task_version` (`"v1"`/`"v4"`), `task_category`, `user_clarification`, and `selected_model_id` (`404` if unknown in foundation model registry).

---

## 2. Terminal CLIs

### A. Main Interactive Workspace (`cli.py` / `./run_cli.sh`)

Interactive Menu Options (`0–8`):
1. Analyse, compare and optimize a prompt (Complete Workflow via `execute_unified_workflow`, including post-opt re-analysis & token/cost/rank deltas)
2. Standalone security analysis (`analyze_prompt`)
3. Compare foundation models for a task (`WSM` or `TOPSIS`, presets, preview opt-in, subset selection)
4. Compare IDE coding assistants
5. Compare AI app builders
6. Inspect model/product catalogue
7. Analyse a prompt from a file (UTF-8 text files; pre-scans for secrets before dispatch)
8. View help and limitations
0. Exit cleanly

**Command-Line Flags (`cli.py`):**
```bash
# Single-shot security analysis
.venv/bin/python cli.py --prompt "Build a FastAPI REST API with PostgreSQL."
.venv/bin/python cli.py --file path/to/prompt.txt --no-color

# Unified workflow report (scope + task + security + comparison + optimization)
.venv/bin/python cli.py --workflow --prompt "Build a React + FastAPI app" --scope-version v1 --task-version v4

# Interactive workflow mode directly via cli.py
.venv/bin/python cli.py --workflow --scope-version v2 --task-version v4
```

### B. Dedicated Workflow CLI (`workflow_cli.py` / `./run_workflow_cli.sh`)

Drives a guided 5-step session:
1. Multiline prompt entry
2. Implementation scope prediction (`scope_predictor.predict()`) & user confirmation (`Frontend UI`, `Backend API`, `Full Stack App`, or auto-detected)
3. Optional comparison selection (`1: Continue`, `2: IDE Comparison`, `3: Model Comparison`, `4: Both`, `5: App Builder Comparison`, `6: All`)
4. Execution via `analyzers/workflow_orchestrator.py::execute_unified_workflow`
5. Consolidated formatted terminal report (security, masked prompt, scope alignment, comparisons, optimization preview, post-opt delta checks)

**Command-Line Flags (`workflow_cli.py`):**
- `--scope-version {v1,v2}` (default: `v1`)
- `--task-version {v1,v4}` (default: `v1`)

---

## 3. Model Version Resolution Precedence

`analyzers/model_comparison/task_classifier.py` supports environment override without breaking explicit API/CLI selection:
- **`GUARDVANE_TASK_CLASSIFIER_VERSION`**: Accepts `v1` (default) or `v4`.
- Explicit `version` arguments in Python (`get_task_classifier("v4")`), API payloads (`task_version`), or CLI flags (`--task-version`) always take precedence over `GUARDVANE_TASK_CLASSIFIER_VERSION`.
- Invalid version strings raise `ValueError` (HTTP `400` in API endpoints).
- `ImplementationScopePredictor` validates `version` (`v1` default, `v2` opt-in) cleanly and isolates each version's `.joblib` bundle (`14,628` features in `v1` vs. `15,000` in `v2`).
