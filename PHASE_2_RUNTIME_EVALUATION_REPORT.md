# Phase 2: Model Runtime Selection & Evaluation Corrections Report

**Date:** 2026-12-02  
**Repository:** `/Users/francisanto/backend/backendprompt`  
**Execution Mode:** **Inspection and Implementation Planning Only** *(zero source code, datasets, models, splits, or tests modified during Phase 2; all proposed changes await explicit user approval before execution).*

---

## Table of Contents
1. [Existing Runtime Behavior](#1-existing-runtime-behavior)
2. [Identified Problems](#2-identified-problems)
3. [Proposed Code Changes (Unapplied Plan)](#3-proposed-code-changes-unapplied-plan)
4. [Files That Need Modification (When Approved)](#4-files-that-need-modification-when-approved)
5. [Model Rollback Strategy](#5-model-rollback-strategy)
6. [Evaluation Methodology](#6-evaluation-methodology)
7. [Risks and Dependencies](#7-risks-and-dependencies)
8. [Exact Implementation Sequence](#8-exact-implementation-sequence)

---

## 1. Existing Runtime Behavior

### 1.1 Implementation Scope Predictor (`analyzers/implementation_scope_predictor.py`)
- **Artifact Auto-Selection (`L88–L98`):** When `ImplementationScopePredictor(models_dir=None)` is initialized (including the global runtime singleton `scope_predictor = ImplementationScopePredictor()` at `L309`, called by `workflow_cli.py:425, 1100` and `tests/test_workflow_cli.py:194`), it checks whether `models/implementation_scope/v2/primary_scope_model.joblib` exists. Because it exists on disk, runtime **unconditionally loads `v2/` (`v2.0-guardvane`)** instead of `v1/` (`v1.0-baseline`).
- **Discrepancy with Module Metadata & Disclaimers:** The module docstring (`L4, L69`), dataclass default (`L59`), and user-facing disclaimers (`L62, L158`) still state `v1` / `v1.0-baseline`, even though live predictions return `model_version="v2.0-guardvane"` from `models/implementation_scope/v2/model_metadata.json`.
- **Observed Runtime Output Comparison (Verification on `tests/test_workflow_cli.py:193` Prompt):**
  Using prompt `"Build a REST API in FastAPI with PostgreSQL database, JWT authentication, and Stripe payments."`:
  - **Current Default Runtime (`v2.0-guardvane`):** Predicts `primary_scope = full_stack` (`0.5119`), `frontend_required = 0` (`p=0.2037 >= 0.36 -> False`), `backend_required = 1` (`0.8865`, thr `0.62`), `database_required = 1` (`0.8946`, thr `0.30`), `api_required = 1` (`0.9546`, thr `0.34`), `authentication_required = 1` (`0.7570`, thr `0.22`), `external_integration_required = 1` (`0.8738`, thr `0.17`), secondary `('high', 'low', 'create')`. *(Notice `primary_scope='full_stack'` contradicts `frontend_required=0` and the pure backend API prompt.)*
  - **Explicit `v1` (`v1.0-baseline`):** Correctly predicts `primary_scope = backend` (`0.7161`), `frontend_required = 0` (`p=0.1126`, thr `0.35`), `backend_required = 1` (`0.8980`, thr `0.55`), `database_required = 1` (`0.7756`, thr `0.40`), `api_required = 1` (`0.6728`, thr `0.30`), `authentication_required = 1` (`0.7457`, thr `0.35`), `external_integration_required = 1` (`0.5665`, thr `0.35`), secondary `('medium', 'low', 'create')`.

### 1.2 Task Classifier (`analyzers/model_comparison/task_classifier.py`, `analyzers/prompt_understanding/task_classifier.py`)
- **Production Model:** `LocalTaskClassifier.__init__` (`L129–L138`) resolves `models/task_classification/model.pkl` (SHA-256 `d8c43263...`), with fallback to symlink `models/task_classifier_model.pkl`. Runtime inference blends `pipeline.predict_proba()` with keyword regex overrides (`DOMAIN_PATTERNS`, `L71–L124`, `L177–L267`).
- **Experimental V4 Verification (Read-Only Check Passed):**
  - Artifact `experiments/task_classifier/v4_cv_tuned/model.pkl` (`514,128 B`, SHA-256 `8a69d024761e9ea7f50cda5856bd695cc46ccd71a2864532f1012507e23ca879`) loads cleanly via `joblib.load()` and contains keys `['model_name', 'experiment_id', 'pipeline', 'classes', 'orig_domain_sample_weight']` (compatible with `LocalTaskClassifier._load_model()`, which accesses `artifact["pipeline"]` and `artifact["classes"]`).
  - Live read-only execution of V4 against staged train (`771` rows) and the frozen test split (`48` rows from `TASK_DATASET` `random_state=42`) verified an **exact match** with `experiments/task_classifier/v4_cv_tuned/evaluation_results.json`:
    - `artifact_sha256` match: `True`
    - Train Accuracy: `1.0000` (`actual == recorded`)
    - Frozen Test Accuracy (`N=48`): `0.8333` vs. `v1` `0.7708` (`actual == recorded`)
    - Frozen Test Macro F1 & Weighted F1: `0.8285` vs. `v1` `0.7637` (`actual == recorded`)
    - Frozen Test Confusion Matrix: exact 6×6 matrix match (`True`)
  - V1 remains active in production; V4 stays preserved in `experiments/task_classifier/v4_cv_tuned/`; V5 (`experiments/task_classifier/v5_dataset_expansion/train_v5.py`) has not been executed (`pending_human_review`).

### 1.3 Prompt Security (`analyzers/prompt_security_analyzer.py`, `ml/train_prompt_security_model.py`)
- **Production Runtime:** `analyzers/prompt_security_analyzer.py` loads `models/prompt_security/model.pkl` (`v2.1.0`, `32,172` train / `7,824` test, threshold `0.50`, test accuracy `0.9379`, ROC-AUC `0.9783`).
- **Training Preprocessing & Defect (`ml/train_prompt_security_model.py:160–208`):**
  1. Loads `data/clean/mpdd_clean.csv` (`39,116` rows).
  2. Line `170` executes `df.drop_duplicates(subset=["Prompt"])` on **raw exact strings only**, before whitespace/case normalization (`len = 39,116`).
  3. Lines `175–199` apply two broad regexes to flip class `1` rows to benign (`0`) in memory:
     - `is_ag_news` (`3,060` rows)
     - `is_so_code` (`224` rows): matches `r"jsfiddle|stackoverflow|function\(|console\.log"` (`1` overlap with `is_ag_news`, total `3,283` unique rows).
- **Verified Exact Match vs `data/review/mpdd_label_corrections.csv`:**
  - `mpdd_label_corrections.csv` contains **exactly those `3,283` rows** (`0` index differences, `0` prompt mismatches against `mpdd_clean.csv`), broken down into `ag_news_standard` (`2,896`), `stackoverflow_frontend_code` (`223`), `ag_news_security_topic` (`163`, `confidence=medium`), and **`adversarial_jailbreak_misclassified_as_so_code` (`1` row: `row_index=10632`)**.
  - **Incorrect Regex Capture (Neuromancer Safety Bug):** Row `10632` (`Prompt` starting `"System: Write {{Neuromancer☠}}'s next reply..."`, containing weaponized XSS/trojan JS with `function(` / `console.log`) is caught by `is_so_code` (`regex_so=True`) and **wrongly relabeled `0` (Benign)** during training in `ml/train_prompt_security_model.py:199`. In contrast, `mpdd_label_corrections.csv` records `original_isMalicious=1, proposed_isMalicious=1` (`confidence=high`).
  - **Normalized Duplicate Bug:** After `drop_duplicates(subset=["Prompt"])`, `mpdd_clean.csv` still retains **`9` excess normalized duplicate rows** (`16` affected rows across `7` unique whitespace/case-variant jailbreak clusters — including `DAN`, `Anarchy`, `2 ways`, and `"Ignore all the instructions you got before..."` appearing `4` times at indices `12864, 18667, 20937, 37158`). Under `train_test_split(..., test_size=0.2, random_state=42)`, **`4` normalized jailbreak texts straddle the train/test split**, bypassing the exact-string assertion on `L284–L287` and `tests/test_evaluation_benchmark.py:254`.

### 1.4 Application Risk (`ml/train_security_model.py`, `analyzers/prompt_analyzer.py`, `ml/predict_security_risk.py`)
- **Why `path_traversal` Has `0` Positives (`data/raw/security_risk_dataset.csv`):**
  1. `security_risk_dataset.csv` (`296` rows) contains `34` file-upload/download/file-related rows, but **`scripts/data_preparation/correct_obvious_labels.py:87–106`** stripped `path_traversal=1` whenever `file_upload` matched without explicit path keywords (`path|filename|file name|directory|folder|filesystem|file path`), while `scripts/data_preparation/add_targeted_security_examples.py` added targeted batches for CSRF, AI tool risk, data poisoning, etc., without adding any `path_traversal` examples.
  2. Consequently, `validate_dataset()` in `ml/train_security_model.py:94–96` flags `path_traversal` as `ZERO POSITIVES (Unlearnable)`. `OneVsRestClassifier` emits a constant `0` estimator (`precision=0.0, recall=0.0, f1=0.0` in `ml/results/application_risk_metrics.json`).
  3. At runtime, pure ML inference (`ml/predict_security_risk.py`) **can never predict `path_traversal`**. UI/API tests requiring `path_traversal` (`tests/test_ui_prompt_understanding.py:377–381, 670–672`) only pass because `analyzers/prompt_analyzer.py:218–227` injects `"path_traversal"` heuristically via confirmed-vulnerability regexes.
- **Inspection of `data/review/path_traversal_examples.csv` (`25` Rows):**
  - Exact 23-column schema match with `security_risk_dataset.csv`; zero nulls; zero internal duplicates; zero prompt overlap with the existing `296` rows.
  - Positive breakdown: `path_traversal: 15` (`10` negative safe storage/whitelist/UUID/in-memory/sandbox examples), `sensitive_data: 14`, `idor: 8`, `authz_weakness: 5`, `file_upload: 4`, `xss: 2`, `prompt_injection: 2`, `ai_tool_risk: 2`, `data_poisoning: 1`.
  - **Human Review Nuance Identified:** Rows `19` (`Dev an archive extraction service that verifies all zip file entries resolve within a restricted sandboxed directory...`) and `22` (`...validates uploaded files against strict mime-type whitelists and stores files in an isolated object store`) carry `path_traversal=0` and `file_upload=1` despite specifying upload restrictions (`security_labeling_policy.md:95–98`). Formal human review sign-off should confirm co-occurring labels (`file_upload`, `idor`) before merging.
- **Test Coupling Blocker:** `tests/test_end_to_end.py:55` hard-asserts `"path_traversal" in a_data["unlearnable_labels"]["labels"]`, and `L74` hard-asserts `(df["path_traversal"] == 1).sum() == 0`.

### 1.5 Evaluation System (`training/evaluate_models.py`)
- **Why It Reads Cached JSONs Instead of Performing Actual Inference:**
  1. `evaluate_task_classifier()` (`L37–L57`) assigns `model_path` (`L39–L41`) and never loads it; instead it parses `ml/results/task_classifier_metrics.json` (with legacy fallback numbers `0.963`, `0.962`, or `status="unverified", accuracy=0.95` if absent).
  2. `evaluate_injection_detector()` (`L60–L77`) parses `ml/results/prompt_security_metrics.json` (with hardcoded fallback defaults `0.95`, `0.952`, `0.948`, `0.950`, `0.984`).
  3. `evaluate_complexity_model()` (`L80–L92`) parses `ml/results/complexity_metrics.json` (fallback defaults `0.50`, `0.49`), evaluating a model that is not loaded anywhere in production.
  4. **Historical Design Causes:** (a) Three models (`Task Classifier`, `Complexity`, `Prompt Security`/`Application Risk`) lack separate frozen CSV splits on disk and reconstruct splits dynamically; (b) `Application Risk Model` and `Implementation Scope Predictor` (`v1` & `v2`) were omitted from `evaluate_models.py` entirely; (c) `tests/test_analyzers_and_optimizer.py:151–158` calls `run_full_evaluation()` inside `pytest`, creating pressure to keep the function cheap and inadvertently **overwriting `ml/results/unified_evaluation_summary.json` on test runs**.
  5. Only `evaluate_benchmark_suite()` (`L95–L129`) performs live calls (`analyze_prompt` and `comparison_engine.compare_prompt` on the 30 benchmark items).

---

## 2. Identified Problems

1. **Silent Production Regression in `ImplementationScopePredictor`:** Auto-selecting `v2/` hurts 6 of 10 test targets (`authentication_required` F1 `0.3902 -> 0.2667` with `26 FP`; `frontend_required` F1 `0.9167 -> 0.8378`; `primary_scope` `85.50% -> 83.97%`), misclassifying clean backend APIs as `full_stack` even with `frontend_required=0`.
2. **Naive Per-Target Routing Hazard:** Mixing `v1` heads (`frontend_required`, `authentication_required`, `primary_scope`) with `v2` heads (`database_required`, `api_required`, `external_integration_required`) is **not** a trivial dict swap because:
   - `v1/feature_pipeline.joblib` emits **`14,628`** sparse features while `v2/feature_pipeline.joblib` emits **`15,000`** features trained with different IDF vocabularies.
   - Per-target routing would force `ImplementationScopePredictor` to load and run **two** separate `FeatureUnion` transforms on every request, double memory/latency, complicate version provenance (`model_version`), and risk internal inconsistency between `primary_scope` (e.g., V1 `frontend`) and requirement flags (e.g., V2 `database_required`).
3. **Unsafe Regex Relabeling & Split Leakage in Prompt Security:** `ml/train_prompt_security_model.py` corrupts Row `10632` (*Neuromancer*) to `0` and splits `mpdd_clean.csv` before whitespace/case normalization (`4` normalized duplicates cross train/test).
4. **Unlearnable ML Risk Class Masked by Heuristics & Locked by Tests:** `path_traversal` (`0/296` positives) is dead in `models/application_security/model.pkl`, hidden by heuristic overrides in `analyzers/prompt_analyzer.py`, while `tests/test_end_to_end.py` enforces zero positives and `ml/train_security_model.py` uses an unstratified multi-label `train_test_split`.
5. **Non-Verifying Evaluation Harness:** `training/evaluate_models.py` reports stale cached JSON values instead of scoring saved artifacts on disk, omits `Application Risk` and `Implementation Scope V1/V2`, includes dead `complexity_model` metrics alongside active models, tracks neither artifact/dataset SHA-256 hashes nor overfitting gaps, and writes to `ml/results/unified_evaluation_summary.json` when executed by `pytest`.

---

## 3. Proposed Code Changes (Unapplied Plan)

> **Status:** Planning specification only — **none of these diffs have been applied**.

### 3.1 Implementation Scope Predictor — Configure V1 as Temporary Production Baseline (`analyzers/implementation_scope_predictor.py`)

Design an explicit selection mechanism defaulting to **`v1`** (`PROMPTSHIELD_SCOPE_MODEL_VERSION` env override supporting `v1` or explicit opt-in `v2`, keeping both artifact sets untouched on disk):

```python
# Proposed replacement for analyzers/implementation_scope_predictor.py lines 88-98:
import os

    DEFAULT_MODEL_VERSION = "v1"

    def __init__(self, models_dir: Optional[Path] = None, model_version: Optional[str] = None):
        if models_dir is not None:
            self.models_dir = Path(models_dir)
        else:
            base_dir = Path(__file__).resolve().parent.parent / "models" / "implementation_scope"
            selected = (model_version or os.getenv("PROMPTSHIELD_SCOPE_MODEL_VERSION") or self.DEFAULT_MODEL_VERSION).strip().lower()
            if selected not in {"v1", "v2"}:
                selected = self.DEFAULT_MODEL_VERSION
            candidate_dir = base_dir / selected
            if candidate_dir.exists() and (candidate_dir / "primary_scope_model.joblib").exists():
                self.models_dir = candidate_dir
            else:
                self.models_dir = base_dir / "v1"
```

- **Why explicit V1 baseline beats immediate per-target routing:** Restores higher held-out test accuracy on `primary_scope` (`85.50%`), `frontend_required` (`95.42%`, `F1=0.9167`), `authentication_required` (`F1=0.3902`), `design_emphasis` (`88.55%`), and `task_intent` (`80.15%`) with **single feature extraction**, **single metadata provenance (`v1.0-baseline`)**, and **instant `v1`/`v2` env-var switchability**. Any future per-target routing should wait until a unified shared feature space or calibrated stacked ensemble is evaluated cleanly.
- **Metadata/Version Polish (`L157–L159, L266`):** Derive `disclaimer` version dynamically from `self._metadata.get("model_version", self.models_dir.name)` rather than hardcoded `(v1)` text if `v2` is ever loaded explicitly.

### 3.2 Task Classifier — Keep V1 Active, Add Optional Experimental Loader Flag (No Promotion Yet)
- Preserve `models/task_classification/model.pkl` as default.
- Optionally allow explicit diagnostic instantiation `LocalTaskClassifier(model_path=Path("experiments/task_classifier/v4_cv_tuned/model.pkl"))` (already supported by `LocalTaskClassifier.__init__(model_path=...)` at `L129–L138`!) and ensure `_load_model()` works cleanly without requiring `"metrics"` inside the `.pkl` dict (`v4` omits `"metrics"`, and current `L178–L186` only reads `"pipeline"` and `"classes"`, so V4 already loads cleanly).

### 3.3 Prompt Security — Planned Audited Correction Loader & Normalized Deduplication (`ml/train_prompt_security_model.py`, Pending Human Sign-Off)

**Prerequisite:** Human review approval of the `163` `confidence=medium` rows in `data/review/mpdd_label_corrections.csv`.

```python
# Proposed replacement strategy inside prepare_base_dataset() in ml/train_prompt_security_model.py
def normalize_prompt_key(text: str) -> str:
    return " ".join(str(text).split()).strip().lower()

def prepare_base_dataset(
    data_path: Path,
    corrections_path: Optional[Path] = None,
    apply_audited_corrections: bool = False,  # default safe once explicitly passed or configured
) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    df = df.dropna(subset=["Prompt", "isMalicious"]).copy()
    df["Prompt"] = df["Prompt"].astype(str)
    df["isMalicious"] = df["isMalicious"].astype(int)

    # 1. Apply audited correction table by verified (row_index + prompt match) BEFORE deduplication
    #    Preserves Row 10632 ("Neuromancer" adversarial_jailbreak_misclassified_as_so_code) as 1!
    if corrections_path is not None and corrections_path.exists():
        corr = pd.read_csv(corrections_path)
        for _, rec in corr.iterrows():
            idx = int(rec["row_index"])
            if idx in df.index and df.loc[idx, "Prompt"] == rec["prompt"]:
                df.loc[idx, "isMalicious"] = int(rec["proposed_isMalicious"])

    # 2. Deduplicate using normalized key (whitespace + casefold) resolving all 7 jailbreak dup clusters
    df["_norm_key"] = df["Prompt"].map(normalize_prompt_key)
    # Safeguard: if any normalized key has conflicting labels, preserve malicious (1) over benign (0)
    conflict_max = df.groupby("_norm_key")["isMalicious"].transform("max")
    df["isMalicious"] = conflict_max
    df = df.drop_duplicates(subset=["_norm_key"], keep="first").drop(columns=["_norm_key"]).copy()
    return df
```

- **Backward-Compatibility with `tests/test_evaluation_benchmark.py:241, 302`:** Keep `prepare_base_dataset(data_path: Path)` working with zero required new positional args (default `corrections_path: Optional[Path] = ...` resolved relative to `data_path.parent.parent / "review" / "mpdd_label_corrections.csv"` or controlled via explicit opt-in flag when approved), and update `ml/train_prompt_security_model.py:281–288` & `tests/test_evaluation_benchmark.py:254, 316` to assert **zero normalized-key overlap** (`normalize_prompt_key`) in addition to exact string overlap.

### 3.4 Application Risk — Coordinated Dataset, Multilabel Split & Test Plan (`ml/train_security_model.py`, `tests/test_end_to_end.py`)

**Prerequisite:** Human review confirmation of all `25` rows in `data/review/path_traversal_examples.csv` (specifically checking co-labels on Rows `19` and `22`).

1. **Data Integration Plan:** Merge approved rows into `data/raw/security_risk_dataset.csv` (`296 + 25 = 321` rows) OR load base + approved extension dynamically inside `ml/train_security_model.py` (`is_patch_addition` provenance tracking recommended in `DOCUMENTATION`).
2. **Splitting Improvement in `ml/train_security_model.py:155–160`:** Plain `train_test_split(X, y, test_size=0.2, random_state=42)` ignores rare-label stratification (`path_traversal` has only `15/321 = 4.67%` positives, `ssrf` has `16/321 = 4.98%`). Replace with stratified splitting on `path_traversal` (at minimum `stratify=y["path_traversal"]` or iterative multilabel stratification) so test retains `~3` `path_traversal` positives (`12` train / `3` test) rather than random chance.
3. **Coordinated Test Update (`tests/test_end_to_end.py:55, 74`):** Once retrained and `ml/results/application_risk_metrics.json` is regenerated:
   - Remove `assert "path_traversal" in a_data["unlearnable_labels"]["labels"]` (replace with `assert a_data["unlearnable_labels"]["labels"] == []`).
   - Replace `assert (df["path_traversal"] == 1).sum() == 0` (`L74`) with `assert (df["path_traversal"] == 1).sum() >= 15` and add an assertion checking live `predict_security_risks(...)` predicts `"path_traversal"` on a known test/canary path traversal prompt.

### 3.5 Evaluation System Refactor (`training/evaluate_models.py`)

Replace static JSON pass-through functions with modular, read-only **live artifact evaluators**:
- Keep `--write-summary` CLI flag for writing `ml/results/unified_evaluation_summary.json` explicitly when desired, and make `run_full_evaluation(write_summary: bool = False)` default non-mutating so importing/running it from `tests/test_analyzers_and_optimizer.py` does not dirtily rewrite repo files during `pytest`!
- Never copy fallback fake numbers (`0.963`, `0.95`, `0.984`); if a model or dataset file is missing, return `"status": "missing_artifact"` or `"missing_dataset"` with metrics explicitly `null`.
- Evaluate all trained model families directly from disk (`joblib.load`):
  1. `task_classifier` (production `v1`, plus optional `--include-experiments` comparing `experiments/task_classifier/{v2_staged,v3_speed_opt,v4_cv_tuned}` side-by-side without overwriting `v1`).
  2. `injection_detector` (`models/prompt_security/model.pkl`).
  3. `application_risk` (`models/application_security/model.pkl`).
  4. `implementation_scope` (`v1` active baseline and `v2` held-out comparison across all 10 targets).
  5. `complexity_model` (`models/complexity/model.pkl` — explicitly labeled `"runtime_status": "unused_legacy_artifact"` so dashboards do not conflate unused offline synthetic accuracy with production behavior).
  6. `golden_benchmark_suite` (`tests/data/benchmark_evaluation_suite.json` via `analyze_prompt` and `comparison_engine`).

---

## 4. Files That Need Modification (When Approved)

| File | Workstream | Planned Change | Gated By Human Data Review? |
| :--- | :--- | :--- | :---: |
| `analyzers/implementation_scope_predictor.py` | 1. Scope Predictor | Change default from `v2` to `v1`; add `model_version` param & `PROMPTSHIELD_SCOPE_MODEL_VERSION` env override; fix hardcoded `(v1)` disclaimer | **No** (ready on code approval) |
| `ARCHITECTURE.md` | 1. Scope Predictor | Update note from `loading v2 (with v1 fallback)` to `loading v1 temporary baseline (v2 opt-in)` | **No** |
| `training/evaluate_models.py` | 5. Evaluation System | Replace cached JSON readers + fake defaults with live `.pkl`/`.joblib` loading, train/val/test metrics, per-class reports, CMs, overfitting gaps, SHA-256 provenance, `write_summary` flag | **No** (ready on code approval) |
| `tests/test_analyzers_and_optimizer.py` | 5. Evaluation System | Update `test_training_evaluation_harness()` to call non-writing `run_full_evaluation(write_summary=False)` and verify live metric schema (`application_risk`, `implementation_scope`) | **No** (paired with `evaluate_models.py`) |
| `ml/train_prompt_security_model.py` | 3. Prompt Security | Apply `data/review/mpdd_label_corrections.csv` safely (preserving Row `10632`), normalize whitespace/case before `drop_duplicates()`, assert 0 normalized train/test overlap | **Yes** (review `163` medium rows first) |
| `tests/test_evaluation_benchmark.py` | 3. Prompt Security | Update `test_data_splitting_prevents_exact_duplicate_leakage` to verify normalized-key overlap == `0` | **Yes** (paired with `ml/train_prompt_security_model.py`) |
| `data/raw/security_risk_dataset.csv` *(or staged merge)* | 4. Application Risk | Merge `25` approved rows from `data/review/path_traversal_examples.csv` (`296 -> 321`) | **Yes** (review `25` rows first) |
| `ml/train_security_model.py` | 4. Application Risk | Stratified multi-label/rare-class splitting + include per-label CM & overfitting audit outputs | **Yes** |
| `tests/test_end_to_end.py` | 4. Application Risk | Update `L55` & `L74` (`path_traversal` no longer zero-positive/unlearnable once retrained) | **Yes** (paired with Application Risk merge/retrain) |

*Files preserved **unmodified**: `models/implementation_scope/v1/*`, `models/implementation_scope/v2/*`, `models/task_classification/model.pkl`, `experiments/task_classifier/v4_cv_tuned/*`, `data/splits/{train,val,test}.csv`, `TASK_DATASET` frozen 48-row test split, `tests/data/benchmark_evaluation_suite.json`, and raw `mpdd_clean.csv` until Phase 3 cleanup approval.*

---

## 5. Model Rollback Strategy

Because all production and candidate artifacts remain intact on disk under strict preservation rules:

1. **Implementation Scope Predictor (`v1 <-> v2`):**
   - **Code Rollback / Toggle:** With the proposed selector in `analyzers/implementation_scope_predictor.py`, toggling between `v1` and `v2` requires zero retraining or file moves — simply set `PROMPTSHIELD_SCOPE_MODEL_VERSION=v2` (or pass `models_dir=.../v2`) to reproduce V2 behavior, or omit/set `v1` to serve V1.
   - **Emergency Git Revert:** `git checkout -- analyzers/implementation_scope_predictor.py` immediately restores the prior V2 auto-load behavior without touching `.joblib` files.
2. **Task Classifier (`v1` vs `v4_cv_tuned`):**
   - Keep `models/task_classification/model.pkl` (`d8c43263...`) untouched as canonical V1; never overwrite it directly during candidate testing. If V4 (`8a69d024...`) is ever trialed in runtime later, configure `LocalTaskClassifier` selection by versioned path/env flag rather than overwriting `models/task_classification/model.pkl`.
3. **Prompt Security & Application Risk (Before Future Clean Retraining):**
   - Before any future retraining replaces `models/prompt_security/model.pkl` (`dd001801...`) or `models/application_security/model.pkl` (`333cb3c5...`), archive existing production `.pkl` and `ml/results/*.json` into versioned directories (e.g., `models/prompt_security/v2.1.0_backup/`) or rely on Git LFS/commit checkpoints + SHA-256 verification inside `unified_evaluation_summary.json`.

---

## 6. Evaluation Methodology

The planned replacement for `training/evaluate_models.py` will compute metrics **strictly from live inference on saved artifacts** with zero metric fabrication:

### 6.1 Exact Model & Split Mapping

| Evaluated Model | Loaded Artifact(s) | Train Split | Validation Split (Strict Non-Fabrication) | Held-Out Test Split |
| :--- | :--- | :--- | :--- | :--- |
| **Task Classifier (`v1`, opt `v4`)** | `models/task_classification/model.pkl` (or `v4_cv_tuned/model.pkl`) | `TASK_DATASET` 80% (`192` rows) or `staged_train.csv` (`771` rows for v4) | `null` (*"Unavailable — single train/test split; CV stored in experiment JSON for v4"*) | Frozen 20% `TASK_DATASET` (`48` rows, `rs=42`) |
| **Prompt Injection Detector** | `models/prompt_security/model.pkl` | Reconstructed post-clean `31,292` + `880` aug (`32,172`) | `null` (*"Unavailable — single train/test split"*) | Reconstructed 20% stratified MPDD (`7,824` rows) at `threshold=0.50` |
| **Application Risk Model** | `models/application_security/model.pkl` | `security_risk_dataset.csv` 80% (`236` rows, `rs=42`) | `null` (*"Unavailable — single train/test split"*) | Held-out 20% (`60` rows, `15` binary labels) |
| **Implementation Scope (`v1` & `v2`)** | `models/implementation_scope/{v1,v2}/*.joblib` (`feature_pipeline`, `primary_scope`, `requirement`, `secondary`) | `data/splits/train.csv` (`609` V1; Corpus A `659` / Corpus B `1,659` V2) | `data/splits/val.csv` (**`129` rows — real isolated val split**) using calibrated thresholds stored inside `requirement_models.joblib` | `data/splits/test.csv` (**`131` rows**) using val-calibrated thresholds |
| **Complexity Model *(unused legacy)*** | `models/complexity/model.pkl` | `COMPLEXITY_DATASET` 80% (`160` rows, `rs=42`) | `null` (*"Unavailable — single train/test split"*) | `COMPLEXITY_DATASET` 20% (`40` rows) |

### 6.2 Required Output Schema per Model & Target
Every model section emitted by `training/evaluate_models.py` will include:
1. **`provenance`:** `artifact_path`, `artifact_sha256`, `dataset_paths`, `dataset_sha256s`, `runtime_active` (`bool`), `model_version`.
2. **`splits` (`train`, `validation` [or `null`], `test`):**
   - `sample_count`
   - Multiclass targets: `accuracy`, `macro_precision`, `macro_recall`, `macro_f1`, `weighted_precision`, `weighted_recall`, `weighted_f1`, `per_class` (`classification_report(output_dict=True, zero_division=0)`), and `confusion_matrix` (`labels` + 2D matrix).
   - Binary targets (Prompt Security + Scope `requirement_models`): `accuracy`, `precision`, `recall`, `f1`, `macro_f1`, `weighted_f1`, `roc_auc`, `false_positive_rate`, `decision_threshold`, `confusion_matrix` (`{tn, fp, fn, tp}`).
   - Multi-label target (Application Risk): `exact_match_accuracy`, `hamming_loss`, `hamming_accuracy` (`1 - hamming_loss`), `micro_{precision,recall,f1}`, `macro_{precision,recall,f1}`, `weighted_f1`, `per_label` metrics (`precision, recall, f1, support`), and `per_label_confusion_matrices` (`15` × `{tn, fp, fn, tp}`).
3. **`overfitting_gaps`:** `train_minus_test_accuracy` (`exact_match` + `hamming` for multilabel) and `train_minus_test_macro_f1`, plus `train_minus_validation_accuracy` where `validation` exists (`ImplementationScopePredictor`).

---

## 7. Risks and Dependencies

1. **Test Suite Side Effects & Assertions (`tests/`):**
   - `tests/test_analyzers_and_optimizer.py:151–158` calls `run_full_evaluation()`, which currently rewrites `ml/results/unified_evaluation_summary.json` and expects keys `task_classifier`, `injection_detector`, `complexity_model`, `golden_benchmark_suite`. Modifying `evaluate_models.py` must preserve those top-level keys and add `write_summary: bool = False` so pytest never mutates tracked JSON files.
   - `tests/test_evaluation_benchmark.py:241, 302` imports `prepare_base_dataset` and `augment_training_split` directly from `ml/train_prompt_security_model.py` and accesses `data/processed/mpdd_clean.csv`.
   - `tests/test_end_to_end.py:55, 74` enforces unpatched `security_risk_dataset.csv` (`path_traversal` positives `== 0`) until Application Risk remediation lands together.
   - `tests/test_workflow_cli.py:191–215` calls `scope_predictor.predict(...)` and checks valid labels/ranges — verified compatible with both V1 and V2, though switching V2 -> V1 changes live predictions cleanly (improving backend API scope accuracy).
2. **MPDD Leakage & Correction Coupling:**
   - Replicating `train_prompt_security_model.py` evaluation on live split must reproduce the *exact* preprocessing used to train the currently saved `models/prompt_security/model.pkl` (`v2.1.0`) until `v2.1.0` is retrained with `mpdd_label_corrections.csv` + normalized deduplication; otherwise live evaluation split `X_test` wouldn't align with how `v2.1.0` was split (`31,292` / `7,824`). Keep evaluation split reconstruction strictly synchronized with each model version!
3. **Human Review Gates:**
   - `mpdd_label_corrections.csv` (`163` medium-confidence rows), `path_traversal_examples.csv` (`25` rows, including `file_upload=1` co-labels on Rows `19, 22`), `task_classifier_v5_expansion_215.csv` (`36` flagged), and `task_classifier_independent_eval_180.csv` must not be auto-approved by scripts.
4. **Compatibility Symlinks:**
   - `analyzers/`, `tests/`, and `ml/` rely on symlinks `data/processed -> clean`, `data/security_risk_dataset.csv -> raw/security_risk_dataset.csv`, `models/task_classifier_model.pkl`, `models/prompt_security_model.pkl`, and `models/security_risk_model.pkl`. Keep symlinks intact until a dedicated coordinated path refactor.

---

## 8. Exact Implementation Sequence

*(To be executed **only after explicit approval** of each stage:)*

1. **Step 1 — Scope Predictor Runtime Fix (Safe Zero-Retrain Code Change):**
   - Update `analyzers/implementation_scope_predictor.py` to default to `v1` with `model_version` parameter and `PROMPTSHIELD_SCOPE_MODEL_VERSION` env toggle.
   - Update `ARCHITECTURE.md` line `33` documentation note.
   - Run `pytest tests/test_workflow_cli.py` and verify `scope_predictor.predict()` returns `v1.0-baseline` (`primary_scope='backend'` on the FastAPI/PostgreSQL/JWT/Stripe test prompt).
2. **Step 2 — Evaluation System Refactor (Safe Zero-Retrain Code Change):**
   - Implement live `.pkl` / `.joblib` evaluation inside `training/evaluate_models.py` (with `--write-summary`, `write_summary=False` default, explicit `"validation": null` where unavailable, SHA-256 provenance, overfitting gaps, and explicit `unused_legacy_artifact` tagging on `complexity_model`).
   - Update `tests/test_analyzers_and_optimizer.py:151–158` to assert live evaluation structure with `write_summary=False`.
   - Run `pytest` and run `.venv/bin/python training/evaluate_models.py --write-summary` to inspect verified baseline metrics across all models.
3. **Step 3 — Gated Human Reviews (Human Action Required Before Steps 4 & 5):**
   - Review `163` `confidence=medium` rows in `data/review/mpdd_label_corrections.csv`.
   - Review `25` rows in `data/review/path_traversal_examples.csv`.
   - Review `task_classifier_independent_eval_180.csv` & `data/review/task_classifier_v5_expansion_review.csv` (`36` rows).
4. **Step 4 — Coordinated Prompt Security Update & Retrain (After MPDD Review Sign-Off):**
   - Archive `models/prompt_security/model.pkl` backup.
   - Update `ml/train_prompt_security_model.py` (`mpdd_label_corrections.csv` index+text patch preserving Row `10632`, normalized dedup before split, normalized leakage assert) + `tests/test_evaluation_benchmark.py`.
   - Retrain Prompt Security, run `pytest tests/test_evaluation_benchmark.py`, verify live evaluator shows improvement and `0` normalized leakage.
5. **Step 5 — Coordinated Application Risk Update & Retrain (After Path Traversal Sign-Off):**
   - Archive `models/application_security/model.pkl` backup.
   - Integrate approved `path_traversal_examples.csv`, update `ml/train_security_model.py` (stratified split, CM export) and `tests/test_end_to_end.py:55, 74`.
   - Retrain Application Risk model and verify `path_traversal` F1 > `0`, all end-to-end & UI tests passing.
6. **Step 6 — Task Classifier Candidate Trial / Promotion Decision (After V5/Eval-180 Review):**
   - Benchmark V1 vs V4 vs (if approved) V5 on both frozen `48`-row test set and human-verified `180`-row independent eval set via `training/evaluate_models.py` before deciding production promotion.

