# API & CLI Reference

All HTTP endpoints (`main.py`, v1.2.0) and CLI commands (`cli.py`, `./run_cli.sh`) execute **100% locally** without calling external LLM provider APIs.

---

## 1. FastAPI Backend (`main.py`)

```bash
.venv/bin/uvicorn main:app --reload --port 8000
# Swagger UI: http://localhost:8000/docs
```

### Endpoints Summary

| Method & Path | Response Schema | Purpose |
| :--- | :--- | :--- |
| `GET /` | JSON message | Root banner (`{"message": "PromptShield AI backend is running"}`). |
| `GET /health` | JSON readiness | Verifies all required production artifacts (`200` / `503`) and reports active `security_engine_backend`. |
| `POST /analyze` | `Dict[str, Any]` | Secret scan, prompt security, application risks, controls/negations, and task classification. |
| `GET /models` | `List[ModelMetadataSchema]` | Catalog query filtered by `category`, `provider`, `include_deprecated`, `include_preview`, `status`. |
| `GET /models/{model_id}` | `ModelMetadataSchema` | Metadata, capabilities, lifecycle dates, and pricing for a single catalog entry (`404` if unknown). |
| `POST /compare-models` | `ModelComparisonResponse` | Local `WSM`/`TOPSIS` ranking for `foundation_model`, `ide_assistant`, or `app_builder`. |
| `POST /workflow` | `WorkflowResponse` | Full unified pipeline (`execute_unified_workflow`) with before/after prompt re-analysis. |
| `POST /optimize` | `OptimizeResponse` | Security + scope analysis, deterministic hardening, re-analysis, and token/cost deltas. |

### Key Request Models (`models/schemas.py`)

- **`POST /analyze` (`PromptRequest`):** `prompt`, `analysis_mode` (`both`, `prompt_security`, `application_risk`), `task_version`, `prompt_security_version`, `app_security_version`.
- **`GET /models` Query Params:** `category` (`foundation_model`, `ide_assistant`, `app_builder`), `provider`, `include_deprecated=False`, `include_preview=False`, `status`.
- **`POST /compare-models` (`ModelComparisonRequest`):** `prompt`, `category`, `method` (`weighted_sum`, `topsis`), `preset`, `custom_weights`, `models`, `expected_output_tokens`, `include_deprecated`, `include_preview`, `task_version`.
- **`POST /workflow` (`WorkflowRequest`):** Supports all analysis/comparison parameters plus `scope_version`, `requirement_head_versions`, `complexity_version`, `selected_scope_id`, `user_clarification`, `selected_model_id`, `include_foundation_models`, `include_ide_comparison`, `include_app_builder_comparison`.
- **`POST /optimize` (`OptimizeRequest`):** `prompt`, `scope_version`, `task_version`, `complexity_version`, `prompt_security_version`, `app_security_version`, `task_category`, `user_clarification`, `selected_model_id`.

Invalid explicit model version strings return HTTP **`422`** (or `400`/`404` for invalid categories / missing catalog IDs).

---

## 2. Official Unified CLI (`cli.py` / `./run_cli.sh`)

Former standalone workflow CLI scripts were consolidated into `cli.py` (`workflow_cli.py` and `run_workflow_cli.sh` have been retired).

### Interactive Workspace (`./run_cli.sh` or `.venv/bin/python cli.py`)
Menu options `0–9`:
1. Analyse, compare and optimize a prompt (Complete Workflow via `execute_unified_workflow`)
2. Standalone security analysis (`analyze_prompt`)
3. Compare foundation models
4. Compare IDE coding assistants
5. Compare AI app builders
6. Inspect model/product catalogue
7. Analyse a prompt from a UTF-8 file
8. View help and limitations
9. Guided scope-first workflow (`run_workflow_cli`)
0. Exit

### Non-Interactive Commands

```bash
# Single-shot security & task analysis
.venv/bin/python cli.py --prompt "Build a FastAPI REST API with PostgreSQL."
.venv/bin/python cli.py --file path/to/prompt.txt --no-color

# Complete workflow report (uses promoted defaults: v3, v5, v1, hybrid v4/v1 scope, v4 complexity)
.venv/bin/python cli.py --workflow --prompt "Build a React + FastAPI app" --json

# Explicit alternative/fallback version selection
.venv/bin/python cli.py --workflow \
  --prompt "Build a React + FastAPI app" \
  --scope-version v1 --task-version v4 \
  --prompt-security-version v1 --app-security-version v7 --complexity-version scope_head \
  --json

# Targeted subcommands
.venv/bin/python cli.py --mode {workflow,analyze,prompt-security,app-security,task,scope,complexity,secrets,compare,optimize,batch} \
  --prompt "..." [--compare {none,foundation_model,ide_assistant,app_builder,all}] \
  [--preset balanced] [--method {wsm,topsis}] [--scope {frontend,backend,full_stack}] [--clarify "..."] [--json]
```

---

## 3. Model Version Resolution Precedence

- Authoritative production defaults are declared once in `models/registry.json` (`default_configuration`: `prompt_security_version="v3"`, `task_version="v5"`, `app_security_version="v1"`, `scope_version="v4"`, `complexity_version="v4"`, hybrid `requirement_head_versions`) and read via `analyzers/model_registry.py`.
- Explicit Python/API/CLI arguments always override environment and registry defaults.
- **`GUARDVANE_TASK_CLASSIFIER_VERSION`** controls the Task Classifier fallback when no explicit version is supplied (defaults to registry default `v5`).
- **`PROMPTSHIELD_SECURITY_BACKEND`** controls deterministic security scanning backend selection (`auto` default -> uses `promptshield_core` Rust extension when installed or Python parity fallback; explicit `rust` fails closed if unbuilt; `python` forces pure Python).
- Previous supported versions (`v1`, `v2`, `v4`, `v7`, `v8`, `scope_head`) remain selectable without silent fallback if missing.

