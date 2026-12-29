# Model Catalog & Artifact Governance

All registered model artifacts (`15` entries) and the authoritative `default_configuration` are indexed in [models/registry.json](../models/registry.json) and checksum-verified via `analyzers/model_registry.py::verify_all_registry_artifacts()`.

---

## 1. Promoted Production Defaults & Selectable Catalog (`15` Entries)

| Model ID | Status | Task Type | Production / Active Path | Key Decision Contract / Evidence Summary |
| :--- | :--- | :--- | :--- | :--- |
| **`prompt-security-v3`** | **`active_default`** | Binary classification (`benign`, `malicious`) | `models/prompt_security/v3/model.pkl` *(src: `experiments/prompt_security/v3_final/model.pkl`)* | **`th=0.55`**; Word `(1,2)` + Char `(3,5)` + LogReg (`C=1.5`); trained on MPDD staged train + `1,513` approved leak-checked benign technical prompts + train-only optimizer variants (`94.82%` MPDD test Acc, `1.83%` FPR, `100%` Golden `N=30`) |
| **`task-classifier-v5`** | **`active_default`** | 6-class task categorization | `models/task_classification/v5/model.pkl` *(src: `experiments/task_classification/v5_m4/model.pkl`)* | Word+Char TF-IDF Union LogReg (`C=3.0`); `93.75%` raw / **`95.83%` hybrid** on frozen `48` (with content-token OOV guard & UI styling protection) |
| **`application-security-v1`** | **`active_default`** *(retained)* | 15-label OvR risk classification | `models/application_security/model.pkl` | **`default=0.50`** + deterministic rule/control layer; **retained over `v7`/`v8`** after `v8` failed `11` and `v7` failed `6` holdout/FP security gates (`0` failures on `v1`) |
| **`implementation-scope-v4`** | **`active_default`** *(primary + backend/db/api/ext)* | Multi-head scope (10 heads) | `models/implementation_scope/v4/*.joblib` *(src: `experiments/implementation_scope/v4_next/`)* | `25,000` features + per-head thresholds (`87.79%` primary on `131`, `80.56%` on `36`); strongest justified `external_integration_required` (`81.68%` Acc `131`, `83.33%` Acc `36`) |
| **`implementation-scope-v1`** | `active_selectable` + **`production_required`** *(hybrid `frontend`/`auth`)* | Multi-head scope (10 heads) | `models/implementation_scope/v1/*.joblib` | Used by default Hybrid Scope routing for **`frontend_required`** (`0.9167` F1) and **`authentication_required`** (`0.3902` F1) + deterministic `_resolve_scope_requirements()` |
| **`complexity-v4`** | **`active_default`** | 3-tier complexity (`low`, `medium`, `high`) | `models/complexity/v4/model.pkl` *(src: `experiments/complexity/v4_next/model.pkl`)* | Calibrated LinearSVC (`C=0.6`, `82.5%` on internal `40`, `0.44` provisional contrastive pair accuracy) |
| `prompt-security-v1` | `active_selectable` | Binary injection (`v1`) | `models/prompt_security/model.pkl` | `th=0.50`; selectable fallback via `--prompt-security-version v1` |
| `task-classifier-v1` / `v4` | `active_selectable` | 6-class task categorization | `models/task_classification/model.pkl`, `experiments/task_classifier/v4_cv_tuned/model.pkl` | Selectable via `--task-version v1|v4` |
| `implementation-scope-v2` | `active_selectable` | Multi-head scope (10 heads) | `models/implementation_scope/v2/*.joblib` | Selectable via `--scope-version v2` |
| `complexity-standalone-v2` | `preserved_reference` | 4-tier complexity (`simple`..`extreme`) | `models/complexity/model.pkl` | Selectable via `--complexity-version v2` (also `scope_head`) |
| `prompt-security-v2` | `experimental_selectable` | Binary injection (`linsvc_cal_union`) | `experiments/prompt_security/v2_m4/model.pkl` | `th=0.55`; preserved selectable (`70%` provisional technical FPR) |
| `application-security-v7` / `v8` | `experimental_selectable` | 15-label multi-label classification | `experiments/application_security/{v7_m4,v8_next}/model.pkl` | Selectable via `--app-security-version v7|v8`; blocked from default due to holdout FP gates (`v7`: `6` failures; `v8`: `11` failures + unapproved `expansion_01`) |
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


