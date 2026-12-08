# System Architecture

Guardvane / PromptShield AI is an offline Python platform combining classical `scikit-learn` TF-IDF classifiers, deterministic security/control parsers, a multi-criteria decision analysis (MCDM) engine (`WSM` / `TOPSIS`), and a rule-based prompt hardening engine.

---

## 1. Repository Structure

| Path | Role |
| :--- | :--- |
| `main.py` | FastAPI backend (`v1.2.0`) exposing `8` routes (`/`, `/health`, `/analyze`, `/models`, `/models/{model_id}`, `/compare-models`, `/workflow`, `/optimize`) with localhost CORS middleware. |
| `cli.py`, `run_cli.sh` | Unified terminal CLI (`0–9` interactive menu including Option `9` guided scope-first workflow, plus `--mode`, `--json`, `--workflow`, `--scope-version`, `--task-version`). |
| `analyzers/` | Canonical analysis modules (`request_context.py`, `clause_segmentation.py`, `cli_formatting.py`, `model_registry.py`, `prompt_analyzer.py`, `prompt_security_analyzer.py`, `sensitive_data_detector.py`, `security_controls_extractor.py`, `implementation_scope_predictor.py`, `prompt_optimizer.py`, `workflow_orchestrator.py`, `model_comparison/`). |
| `models/` | Production `.pkl` / `.joblib` artifacts, `models/registry.json` SHA-256 governance catalog, `ranker/ranker_weights.json`, and Pydantic schemas (`models/schemas.py`). |
| `training/` | Canonical training scripts (`train_prompt_security_model.py`, `train_security_model.py`, `train_task_classifier.py`, `train_complexity_model.py`, `train_ranker.py`) and read-only live evaluator (`evaluate_models.py`). |
| `ml/results/` | Historical benchmark and evaluation JSON snapshots. |
| `data/` | Partitioned corpora (`raw/`, `clean/`, `incoming/`, `splits/`, `review/`, `reports/`, `manifests/`, `external/`, `staging/`). |
| `experiments/` | Isolated experiments, metrics, and candidate artifacts (`implementation_scope/v1..v3_m4`, `task_classifier/v2..v4`, `task_classification/v5_m4`, `prompt_security/v2_m4`, `application_security/v6..v7_m4`, `complexity/v3_m4`). |
| `scripts/` | Dataset auditing, validation, and isolated staging pipelines (`scripts/data_preparation/`, `scripts/data_validation/`). |
| `tests/` | Automated `pytest` suite (`9` test modules + `tests/data/benchmark_evaluation_suite.json`). |
| `documentation/` | Markdown architecture, dataset governance, and benchmark documentation. |

**Frontend Status:** Zero HTML, CSS, JavaScript, or TypeScript UI files exist in this repository; `main.py` enables CORS for local development origins (`localhost`, `127.0.0.1`).

---

## 2. Core Analyzers & Unified Workflow Pipeline

`analyzers/workflow_orchestrator.py::execute_unified_workflow()` is the single orchestration backbone shared by `POST /workflow`, `POST /optimize`, `cli.py` (options `1`/`9`, `--workflow`, `--mode workflow`, `--mode optimize`):

```text
User Prompt (original, cached per RequestAnalysisContext)
  ├── 1. Sensitive Data Scan       analyzers/sensitive_data_detector.py (regex patterns + env-var allowlist + masking)
  ├── 2. Prompt Security           analyzers/prompt_security_analyzer.py (MPDD v2.1.0 binary classifier)
  ├── 3. Application Risk Analysis analyzers/prompt_analyzer.py (OvR TF-IDF + segmentation + regex + controls)
  ├── 4. Task Classification       analyzers/model_comparison/task_classifier.py (V1 default, V4 opt-in)
  ├── 5. Implementation Scope      analyzers/implementation_scope_predictor.py (V1 default, V2 opt-in)
  ├── 6. Feature Extraction        analyzers/model_comparison/feature_extractor.py
  ├── 7. Multi-Category Comparison analyzers/model_comparison/engine.py (Foundation Models + relevant IDEs/Builders)
  ├── 8. Deterministic Hardening   analyzers/prompt_optimizer.py (secrets->env, controls, scope, complexity, model budget)
  ├── 9. Post-Opt Re-Analysis      analyze_prompt(optimized) + comparison_engine.compare_prompt(optimized)
  └── 10. Before/After Deltas      Separates user-declared, optimizer-added, and verified controls (= [])
```

---

## 3. ML Artifacts & Registry Verification

Every serialized model artifact is catalogued in `models/registry.json` and checksum-verified via `analyzers/model_registry.py::verify_all_registry_artifacts()` and `training/evaluate_models.py` (read-only by default; opt-in `--write-report`).
