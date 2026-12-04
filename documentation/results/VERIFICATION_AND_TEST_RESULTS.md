# Verification & Test Results

Verification records compiled directly from executed `pytest` runs, golden benchmark suite outputs, and repository state audits.

---

## 1. Automated Pytest Suite Verification

- **Git Reference Tested:** Branch `dev`, `HEAD = af244a1` (`test: add task classifier v1 and v4 integration coverage`)
- **Python Environment:** `.venv/bin/python` (`Python 3.9.6`, `pytest 8.4.2`)
- **Executed Command (Read-Only Safe Suite):**
  ```bash
  .venv/bin/python -m pytest -v -k "not test_training_evaluation_harness"
  ```
- **Outcome:** **`203 passed, 1 deselected, 1 warning in 10.41s`** (`204` tests collected, `0` failed, `0` skipped, `0` errors)
- **Exclusion Reason:** `tests/test_analyzers_and_optimizer.py::test_training_evaluation_harness` invokes `training/evaluate_models.py::run_full_evaluation()`, which overwrites `ml/results/unified_evaluation_summary.json` on disk.
- **Warning Observed:** `NotOpenSSLWarning` from `.venv/lib/python3.9/site-packages/urllib3/__init__.py:35` (LibreSSL 2.8.3 system SSL build).

### Results by Test Module

| Test File | Passed | Deselected | Scope Verified |
| :--- | :---: | :---: | :--- |
| `tests/test_analyzers_and_optimizer.py` | `5` | `1` | Prompt understanding, security controls, vulnerability subpackage, optimizer rules/templates, dataset manifest integrity |
| `tests/test_cli.py` | `40` | `0` | Interactive menus `1–8`/`0`, non-interactive flags, workflow integration, secret masking, strict zero-network check |
| `tests/test_end_to_end.py` | `6` | `0` | Model artifact presence, dataset schema/integrity, inference, missing-model guards, loopback FastAPI (`127.0.0.1:8009`) |
| `tests/test_evaluation_benchmark.py` | `11` | `0` | Benchmark prompt security conformance, observed prompt checks, controls/negations unit checks, MPDD exact duplicate isolation |
| `tests/test_model_comparison.py` | `27` | `0` | Registry lifecycle & pricing audit, WSM/TOPSIS ranking, category isolation, tokenizers, costs, FastAPI `/models` & `/compare-models` |
| `tests/test_ui_prompt_understanding.py` | `80` | `0` | Granular 10-domain task classification, segmentation, negation handling, deterministic 3-tier evidence partitioning |
| `tests/test_v6_task_integration.py` | `6` | `0` | Task Classifier V1 default vs V4 opt-in across singletons, env precedence, analyzer, orchestrator, API, and CLIs |
| `tests/test_workflow_cli.py` | `28` | `0` | Scope alignment, Scope Predictor inference, token calibration, secret masking, regression scenarios, IDE & App Builder flows |
| **Total** | **`203`** | **`1`** | **Zero failures** |

---

## 2. Golden Benchmark Suite (`ml/results/unified_evaluation_summary.json`)

Evaluated across all **`30` cases** in `tests/data/benchmark_evaluation_suite.json` (last written `2026-12-02T11:41:29Z`):
- **Security Conformance Rate:** **`1.0` (`100%`)** (`analyze_prompt` malicious vs. benign classification)
- **Ranking Stability Rate:** **`1.0` (`100%`)** (active model count & WSM/TOPSIS determinism across `comparison_engine.compare_prompt`)

---

## 3. Implementation & Remediation Readiness Tracker

### Completed in Code (`dev` @ `af244a1`)
- Restored `ImplementationScopePredictor` default to `v1` (`v1.0-baseline`) with explicit `v2` (`v2.0-guardvane`) toggle.
- Added `analyzers/workflow_orchestrator.py` unifying API (`POST /workflow`, `POST /optimize`), `cli.py`, and `workflow_cli.py`.
- Connected `scope_context` and optional `selected_model_id` into comparison suitability, product weighting (`rank_products`), and `LocalPromptOptimizer`.
- Implemented genuine per-label probability reporting (`risk_probabilities` / `summarize_risk_confidence`) without fake fallback constants.
- Added selectable Task Classifier `v4` (`version="v4"`, `--task-version v4`, `GUARDVANE_TASK_CLASSIFIER_VERSION=v4`) while keeping `v1` default.

### Remaining Open Gates (Requires Human Review / Explicit Approval)
1. **MPDD Label & Split Cleanup:** Review `163` `confidence=medium` rows in `data/review/mpdd_label_corrections.csv` before updating `ml/train_prompt_security_model.py` (preserve jailbreak Row `10632`, normalize keys before splitting) and `tests/test_evaluation_benchmark.py`.
2. **Application Risk `path_traversal` Merge:** Review `25` rows in `data/review/path_traversal_examples.csv` (check co-labels on Rows `19, 22`) before updating `ml/train_security_model.py` stratified split and `tests/test_end_to_end.py`.
3. **Evaluation Harness Live Refactor:** Refactor `training/evaluate_models.py` to evaluate saved `.pkl`/`.joblib` artifacts directly (default `write_summary=False` so `pytest` never mutates tracked JSONs).
4. **Task Classifier V5 & Independent Eval Review:** Review `data/review/task_classifier_v5_expansion_review.csv` (`36` flagged) and `data/clean/task_classifier_independent_eval_180.csv` before benchmarking V1 vs V4 vs V5 on an independent set.
5. **Cleanup of Redundant Code Wrappers:** Optionally retire unused legacy `models/complexity/model.pkl`, `optimizer/{rules,templates}`, and `analyzers/ide_comparison/` wrapper after verifying downstream callers.
