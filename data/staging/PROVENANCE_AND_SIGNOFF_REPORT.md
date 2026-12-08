# PromptShield AI — Dataset Staging Provenance & Sign-Off Report

Generated: `2026-12-08T04:44:58.464353+00:00`

All staged datasets live strictly under `data/staging/` leaving every original dataset, frozen test split (`TASK_DATASET` N=48, `data/splits/test.csv`, `data/clean/independent_eval_dataset.csv`, `data/clean/task_classifier_independent_eval_180.csv`, `tests/data/benchmark_evaluation_suite.json`), and production model untouched.

## 1. Staging Summary

- **Prompt Security (`data/staging/prompt_security/`)**:
  - Normalized deduplication: `39,116` -> `39,107` unique prompts (`0` benchmark overlap).
  - Corrections reviewed: `3,282` confirmed AG News (standard + security news) & StackOverflow rows relabeled `0`, while **Row 10632** (`adversarial_jailbreak_misclassified_as_so_code`) and confirmed jailbreaks are **strictly preserved as `1`**.
  - Splits: Train `27,374` (augmented: `28,034`), Val `3,911`, Test `7,822`.

- **Task Classification (`data/staging/task_classification/`)**:
  - Merged `task_classifier_staged_train.csv` (`771`) + clean unflagged `v5_expansion` rows (`179`) -> `950` unique records (split `807` train / `143` val).
  - Quarantined `36` borderline items (`task_classifier_pending_review_36.csv`) pending human sign-off.
  - Zero overlap with frozen `TASK_DATASET N=48` or `independent_eval_180`.

- **Application Security (`data/staging/application_security/`)**:
  - Preserved exact frozen split `test_frozen_60.csv` (`60` rows) and `train_baseline_236.csv` (`236` rows).
  - Expanded staged training (`285` rows) using prompt-only `path_traversal_examples.csv` + curated multi-label & defensive-negative prompts (`path_traversal` positives: `0 -> 21`, `ssrf` positives: `15`).

- **Implementation Scope (`data/staging/implementation_scope/`)**:
  - Merged `data/splits/train.csv` (`609`) + `implementation_scope_batch_01_clean.csv` (applying documented `ISC_000034 design_emphasis=low` correction in staged copy) + curated minority organic examples -> `667` rows, plus weight-controlled (`0.35`) `auth_integration_downsampled_200` (`200` rows).

## 2. Human Verification & Provenance Sign-Off Gates

1. **`task_classifier_independent_eval_180.csv` (180 rows)** and **`task_classifier_pending_review_36.csv` (36 rows)** remain `ai_authored_pending_independent_human_review` / `pending_human_review` — requiring independent human sign-off before external benchmark claims or promotion into canonical releases.
2. **`adaption_labs_export` records** inside `data/clean/implementation_scope_cleaned.csv` and `data/splits/*.csv` (`609` rows in `train.csv`) remain internal project data excluded from public dataset redistribution unless upstream licensing is explicitly cleared.
3. **`ISC_000034` label adjustment (`design_emphasis`: high -> low)** applied only in `data/staging/implementation_scope/` matching prior user publication approval; original `data/clean/implementation_scope_batch_01_clean.csv` untouched.
