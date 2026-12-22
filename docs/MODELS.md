# Model Catalog & Artifact Governance

All registered model artifacts are indexed in [models/registry.json](../models/registry.json) and checksum-verified via `analyzers/model_registry.py::verify_all_registry_artifacts()`.

---

## 1. Active Production Defaults & Registered Candidates (`14` Entries)

| Model ID | Status | Task Type | Artifact Path | Key Decision Contract / Thresholds |
| :--- | :--- | :--- | :--- | :--- |
| `prompt-security-v1` | `active_default` | Binary classification (`benign`, `malicious`) | `models/prompt_security/model.pkl` | `threshold=0.50`; MPDD TF-IDF `(1,2)` + LogReg |
| `application-security-v1` | `active_default` | 15-label OvR risk classification | `models/application_security/model.pkl` | `default=0.50` + deterministic rule & negation layer |
| `task-classifier-v1` | `active_default` | 6-class task categorization | `models/task_classification/model.pkl` | Hybrid ML + `DOMAIN_PATTERNS` |
| `implementation-scope-v1` | `active_default` | Multi-head scope (10 heads) | `models/implementation_scope/v1/*.joblib` | `14,628` Word+Char features; 6 req thresholds |
| `complexity-standalone-v2` | `preserved_reference` | 4-tier complexity (`simple`..`extreme`) | `models/complexity/model.pkl` | Selectable via `--complexity-version v2` |
| `implementation-scope-v2` | `active_selectable` | Multi-head scope (10 heads) | `models/implementation_scope/v2/*.joblib` | `15,000` features; selectable via `--scope-version v2` |
| `task-classifier-v4` | `active_selectable` | 6-class task categorization | `experiments/task_classifier/v4_cv_tuned/model.pkl` | Staged `771` + domain weighting `3.0`; `--task-version v4` |
| `prompt-security-v2` | `experimental_selectable` | Binary injection (`linsvc_cal_union`) | `experiments/prompt_security/v2_m4/model.pkl` | `threshold=0.55`; Word `(1,2)` + Char `(3,5)` |
| `task-classifier-v5` | `experimental_selectable` | 6-class task categorization | `experiments/task_classification/v5_m4/model.pkl` | Calibrated linear model; `--task-version v5` |
| `implementation-scope-v4` | `experimental_selectable` | Multi-head scope (10 heads) | `experiments/implementation_scope/v4_next/*.joblib` | `25,000` features + per-head thresholds |
| `complexity-v4` | `experimental_selectable` | 3-tier complexity (`low`, `medium`, `high`) | `experiments/complexity/v4_next/model.pkl` | Independent candidate; `--complexity-version v4` |
| `application-security-v7` | `experimental_selectable` | 15-label multi-label classification | `experiments/application_security/v7_m4/model.pkl` | Per-label calibrated thresholds, `prompt_only` contract |
| `application-security-v8` | `experimental_selectable` | 15-label independent binary classifiers | `experiments/application_security/v8_next/model.pkl` | `{feat_pipe, label_models, thresholds}` adapter |
| `application-security-v6-exp` | `experimental_unpromoted` | Legacy metadata-concatenated artifact | `experiments/application_security/v6/model.pkl` | Preserved for audit only; missing runtime metadata features |

---

## 2. Archived Superseded Artifacts & Obsolete Ranker Files

Superseded historical experimental directories, one-off runners, and unused heuristic ranker files were verified and moved out of the active repository into the external research archive (`PromptShield-Research-Archive`) with SHA-256 provenance preserved:
- `experiments/task_classifier/v2_staged/` and `experiments/task_classifier/v3_speed_opt/`
- `experiments/complexity/v3_m4/`
- `experiments/implementation_scope/v3_m4/`
- `experiments/run_m4_all.py` and `experiments/run_phase_next_all.py`
- `training/train_ranker.py` and `models/ranker/ranker_weights.json` (runtime `analyzers/model_comparison/ranker.py` uses code-defined `PRESET_WEIGHTS`)

Only active default/selectable/preserved reference artifacts (`14` registered entries) remain in the repository.

---

## 3. Artifact Tracking & Portability Policy

- **Tracked vs. Gitignored Policy:** Scope `.joblib` bundles under `models/implementation_scope/{v1,v2}/` are tracked in Git so scope structure tests pass out-of-the-box, whereas `.pkl` binaries (`*.pkl`) are excluded by `.gitignore` to keep Git history lightweight without introducing Git LFS.
- **Explicit Missing-Artifact Errors:** All runtime loaders (`prompt_security_analyzer.py`, `prompt_analyzer.py`, `complexity_predictor.py`, `implementation_scope_predictor.py`, `task_classifier.py`) **refuse silent cross-version fallback** when an explicit version (`v2`, `v4`, `v5`, `v7`, `v8`) is requested and its artifact is missing, returning `status="model_unavailable"` (or raising `HTTP 422`/`503`).
- **Portable Relative Paths:** Legacy symlinks in `models/` (`prompt_security_model.pkl`, `security_risk_model.pkl`, `task_classifier_model.pkl`) are relative symlinks inside `models/` (zero hardcoded machine home paths). Canonical loaders check `models/<family>/model.pkl` first.

### Checking, Installing & Verifying Artifacts Safely

`analyzers/model_registry.py` validates exact byte sizes and SHA-256 digests from `models/registry.json` **before** writing or loading any artifact:

```bash
# Inspect present vs missing registered models
.venv/bin/python -m analyzers.model_registry status

# Install verified artifacts from a local bundle directory or pinned HTTPS mirror
.venv/bin/python -m analyzers.model_registry install --source /path/to/model_bundle --scope production
.venv/bin/python -m analyzers.model_registry verify
```

Alternatively, rebuild reproducible defaults locally from canonical scripts:

```bash
.venv/bin/python training/train_prompt_security_model.py
.venv/bin/python training/train_security_model.py
.venv/bin/python training/train_task_classifier.py
.venv/bin/python training/train_complexity_model.py
```

### Hugging Face Artifact Distribution Feasibility
- **Readiness:** `models/registry.json` already defines `huggingface_export` descriptors (`repo_subdir`, `license`, `tags`) across all `14` models (`~4.3 MB` total for the `4` production defaults; `~26 MB` for all `14` entries), and `install_artifacts_from_source` supports `https://` downloads gated by mandatory SHA-256 verification before writing bytes.
- **Publish Prerequisites (Requires Approval):** Confirm redistribution terms for model weights derived from `mpdd_clean.csv` (`CC BY-NC 4.0`) and internal `adaption_labs` scope exports before pushing public artifacts to Hugging Face Hub.


