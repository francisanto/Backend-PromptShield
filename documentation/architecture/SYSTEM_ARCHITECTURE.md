# System Architecture

Guardvane / PromptShield AI is an offline Python platform combining classical `scikit-learn` TF-IDF classifiers, deterministic security/control parsers, a multi-criteria decision analysis (MCDM) engine (`WSM` / `TOPSIS`), and a rule-based prompt hardening engine.

---

## 1. Repository Structure

| Path | Role |
| :--- | :--- |
| `main.py` | FastAPI backend (`v1.2.0`) exposing `7` routes (`/`, `/analyze`, `/models`, `/models/{model_id}`, `/compare-models`, `/workflow`, `/optimize`). |
| `cli.py`, `run_cli.sh` | Interactive terminal workspace (8 menu actions + Exit) and non-interactive CLI flags (`--prompt`, `--file`, `--workflow`, `--scope-version`, `--task-version`). |
| `workflow_cli.py`, `run_workflow_cli.sh` | Guided 5-step application workflow CLI delegating execution to `analyzers/workflow_orchestrator.py`. |
| `analyzers/` | Core analysis engines, unified workflow orchestrator, implementation scope predictor, comparison engine, and prompt optimizer. |
| `optimizer/` | Modular decomposition of brevity/clarity/security rules and templates (standalone reference package). |
| `models/` | Production `.pkl` / `.joblib` artifacts, compatibility symlinks (`*_model.pkl`), `ranker/ranker_weights.json`, and Pydantic schemas (`models/schemas.py`). |
| `ml/` | Training pipelines (`train_prompt_security_model.py`, `train_security_model.py`, `train_task_classifier.py`), `predict_security_risk.py`, and JSON metrics in `ml/results/`. |
| `training/` | System training wrappers (`train_task_classifier.py`, `train_injection_detector.py`, `train_complexity_model.py`, `train_ranker.py`) and benchmark harness (`evaluate_models.py`). |
| `data/` | Partitioned corpora (`raw/`, `clean/` + `processed` symlink, `incoming/`, `splits/`, `review/` + `proposed` symlink, `reports/`, `manifests/`, `external/`). |
| `experiments/` | Isolated experiment code, configs, metrics, and error CSVs (`implementation_scope/v1..v2`, `task_classifier/v2_staged..v5_dataset_expansion`, `application_security/v6`). |
| `scripts/` | Dataset preparation (`scripts/data_preparation/`), incoming validation/staging (`scripts/data_validation/`), and Markdown audit rendering (`scripts/generate_report.py`). |
| `tests/` | Automated `pytest` suite (`8` test modules + `tests/data/benchmark_evaluation_suite.json`). |
| `documentation/` | Self-contained Markdown documentation, dataset governance, and formatted benchmark results. |

**Frontend Status:** Zero HTML, CSS, JavaScript, or TypeScript UI files exist in this repository, and `main.py` does not configure CORS middleware or static frontend routes. Any web UI must connect externally via HTTP.

---

## 2. Core Analyzers & Unified Workflow Pipeline

`analyzers/workflow_orchestrator.py::execute_unified_workflow()` is the single orchestration backbone shared by `POST /workflow`, `POST /optimize`, `cli.py` (option `1` and `--workflow`), and `workflow_cli.py`:

```text
User Prompt (original)
  ├── 1. Sensitive Data Scan       analyzers/sensitive_data_detector.py (9 regex patterns + masking)
  ├── 2. Prompt Security           analyzers/prompt_security_analyzer.py (MPDD v2.1.0 binary classifier)
  ├── 3. Application Risk Analysis analyzers/prompt_analyzer.py (OvR TF-IDF + segmentation + regex + controls)
  ├── 4. Task Classification       analyzers/model_comparison/task_classifier.py (V1 default, V4 opt-in)
  ├── 5. Implementation Scope      analyzers/implementation_scope_predictor.py (V1 default, V2 opt-in)
  ├── 6. Feature Extraction        analyzers/model_comparison/feature_extractor.py
  ├── 7. Multi-Category Comparison analyzers/model_comparison/engine.py (Foundation Models + relevant IDEs/Builders)
  ├── 8. Deterministic Hardening   analyzers/prompt_optimizer.py (secrets->env, controls, scope, complexity, model budget)
  ├── 9. Post-Opt Re-Analysis      analyze_prompt(optimized) + comparison_engine.compare_prompt(optimized)
  └── 10. Before/After Deltas      Token, estimated cost, risk resolution, and rank delta report
```

### Key Runtime Components

- **Prompt Security (`analyzers/prompt_security_analyzer.py`):** Evaluates adversarial malice / jailbreaks independently using `models/prompt_security/model.pkl` (fallback `models/prompt_security_model.pkl`, threshold `0.5`).
- **Application Risk (`analyzers/prompt_analyzer.py`):** Combines `models/application_security/model.pkl` (15 binary risk labels), multi-segment chunking on prompts >35 words (`analyzers/prompt_understanding/segmentation.py`), explicitly declared security controls and negations (`analyzers/security_controls_extractor.py`), context scoping for cosmetic frontend tasks, confirmed-vulnerability regex injection (covering `path_traversal`), and 3-tier evidence partitioning (`confirmed_vulnerability`, `potential_attack_surface`, `not_identified_from_info`). Emits genuine per-label probabilities without fabricating constants for dummy estimators (`_ConstantPredictor`).
- **Sensitive Data Detector (`analyzers/sensitive_data_detector.py`):** Scans locally with `9` compiled regex patterns (OpenAI, Anthropic, Google, GitHub, AWS, JWT, private key headers, DB connection URIs, hardcoded password assignments) and masks matches with `redact_secret()` / `mask_sensitive_text()`.
- **Task Classifier (`analyzers/model_comparison/task_classifier.py`):** Hybridizes local ML TF-IDF + Logistic Regression (`v1` production default; `v4` experimental opt-in) with `DOMAIN_PATTERNS` regex rules across 6 canonical classes and 10 granular software engineering subdomains.
- **Implementation Scope Predictor (`analyzers/implementation_scope_predictor.py`):** Predicts `primary_scope` (6 classes), `6` calibrated binary requirement flags (`frontend`, `backend`, `database`, `api`, `authentication`, `external_integration`), and `3` secondary targets (`complexity`, `design_emphasis`, `task_intent`). Defaults to `v1` (`14,628` TF-IDF features) with explicit `v2` (`15,000` features) selection. Results flow forward into `comparison_engine` (`suitability.py` / `ranker.py`) and `prompt_optimizer`.
- **Prompt Optimizer (`analyzers/prompt_optimizer.py`):** Offline rule-based rewriter that substitutes secrets with `os.environ.get(...)`, selects structural branches (`educational`, `adversarial`, or software engineering), applies `scope_context` and `complexity`, preserves declared controls, and performs optional token-window checks against `selected_model`.

---

## 3. ML Artifacts & Subpackage Map

| Artifact | Training Origin | Runtime Caller | Status |
| :--- | :--- | :--- | :--- |
| `models/prompt_security/model.pkl` | `ml/train_prompt_security_model.py` | `prompt_security_analyzer.py` | **Active (`v2.1.0`)** |
| `models/application_security/model.pkl` | `ml/train_security_model.py` | `prompt_analyzer.py`, `ml/predict_security_risk.py` | **Active (`v1`)** |
| `models/task_classification/model.pkl` | `ml/train_task_classifier.py`, `training/train_task_classifier.py` | `task_classifier.py` | **Active default (`v1`)** |
| `experiments/task_classifier/v4_cv_tuned/model.pkl` | `experiments/task_classifier/v4_cv_tuned/run_v4_cv_tuned.py` | `task_classifier.py` (`version="v4"` / env var) | **Opt-in candidate (`v4`)** |
| `models/implementation_scope/v1/*.joblib` | `experiments/implementation_scope/v1/train_baseline.py` | `implementation_scope_predictor.py` | **Active default (`v1.0-baseline`)** |
| `models/implementation_scope/v2/*.joblib` | `experiments/implementation_scope/v2/train_v2.py` | `implementation_scope_predictor.py` (`version="v2"`) | **Opt-in (`v2.0-guardvane`)** |
| `models/complexity/model.pkl` | `training/train_complexity_model.py` | *None at runtime* | **Unused legacy (`v2.0.0`)** |
| `models/ranker/ranker_weights.json` | `training/train_ranker.py` | Reference JSON only (`ranker.py` uses `PRESET_WEIGHTS`) | **Calibration snapshot** |
| `experiments/application_security/v6/model.pkl` | *No accompanying script/metrics in repo* | *None* | **Unverified artifact** |

**Domain Subpackages:**
- `analyzers/prompt_understanding/`, `analyzers/security_requirements/`, and `analyzers/vulnerability_detection/` provide structured package exports (`segmentation.py`, `task_classifier.py`, `controls_extractor.py`, `application_risk.py`, etc.).
- `analyzers/ide_comparison/` provides an IDE-only facade over `analyzers/model_comparison/`.

---

## 4. Known Technical Debt & Open Work

Code inspection confirms the following remaining limitations (distinct from V5/V6.1 workflow/version wiring already shipped):

1. **Prompt Security Training Bugs (`ml/train_prompt_security_model.py`):** Still deduplicates raw `Prompt` strings prior to normalization (`L170`, leaving 4 normalized duplicate clusters crossing train/test) and applies regex `is_so_code` (`L184-199`), mislabeling adversarial jailbreak row `10632` (*Neuromancer*) as benign during retraining. Audited replacements sit unmerged in `data/review/mpdd_label_corrections.csv`.
2. **Application Risk `path_traversal` (`ml/train_security_model.py`):** Base CSV has `0` positives for `path_traversal`, leaving its `OneVsRestClassifier` estimator as a constant negative predictor. Runtime detection works solely via regex rules in `analyzers/prompt_analyzer.py`, while `tests/test_end_to_end.py` locks the `0`-positive expectation until the `25`-row review batch (`data/review/path_traversal_examples.csv`) is approved.
3. **Evaluation Harness Reads Cached JSONs (`training/evaluate_models.py`):** `evaluate_task_classifier()`, `evaluate_injection_detector()`, and `evaluate_complexity_model()` read pre-saved `ml/results/*.json` files rather than running live `.pkl`/`.joblib` inference on splits, omit `Application Risk` and `Implementation Scope`, and overwrite `ml/results/unified_evaluation_summary.json` when `test_training_evaluation_harness` executes.
4. **Parallel Unused Structures:** `optimizer/{rules,templates}` duplicates rules inlined inside `analyzers/prompt_optimizer.py`; `analyzers/ide_comparison/scoring.py` is bypassed by `comparison_engine`; `models/complexity/model.pkl` has zero runtime callers (replaced by `PromptFeatureExtractor.complexity_score` and `ImplementationScopePredictor.complexity`).
5. **CLI Token Preview Heuristic Discrepancy:** While `execute_unified_workflow()` computes active-registry `token_and_cost_estimates`, fallback helpers or unpropagated direct comparison calls should rely on `analyzers/model_comparison/engine.py` rather than static model IDs.
