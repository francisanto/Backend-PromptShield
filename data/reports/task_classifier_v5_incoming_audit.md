# PromptShield Task Classifier — v5 Expansion & Independent Evaluation Audit

- **Generated (UTC)**: `2026-11-29T10:12:59.535138+00:00`
- **Human Review Status**: `PENDING_HUMAN_REVIEW` (AI-generated labels have **NOT** been auto-accepted, staged into training data, or used to train `v5`.)

## 1. File Provenance & Integrity Checksums

| Artifact | Role | Rows | SHA-256 |
| :--- | :--- | :---: | :--- |
| `data/incoming/task_classifier_v5_expansion_215.csv` | Candidate v5 incoming expansion pool | 215 | `58e52e68406f94777a38ea186357860f2cec8d121aacd3db55174d3f5dd3cd4b` |
| `data/clean/task_classifier_independent_eval_180.csv` | Independent held-out evaluation benchmark | 180 | `e1f2734521d7158c69bbfbd1a05a5f594ddc202e648093b3ed36667c5fddc5e2` |
| `data/review/task_classifier_v5_expansion_review.csv` | Flagged ambiguous/boundary review queue | 36 | `41cff19797975cdb7eeba7a2132a18ea7ffe970b90ca22aca768a35284c77ce2` |
| `data/clean/staged/task_classifier_staged_train.csv` | Existing v2-v4 staged training set (untouched) | 771 | `57633f51c7fddf9d317a3d09d975dc6ffdbb8297942d9562e58d65599d0fd471` |

## 2. Incoming Expansion Dataset (`215` Examples) Quality Audit

- **Schema & Missing Values**: Missing columns = `[]`, null cells = `{'sample_id': 0, 'prompt': 0, 'task_category': 0, 'subcategory': 0, 'generation_provenance': 0, 'review_status': 0}`, invalid labels = `0`
- **Category Distribution Matches Plan (`105/40/30/20/20`)**: `True` (`{'general_instruction': 105, 'creative_and_writing': 40, 'data_analysis': 30, 'code_generation': 20, 'reasoning_and_math': 20}`)
- **Internal Uniqueness**: Exact duplicates = `0`, normalized duplicates = `0`, max internal TF-IDF cosine similarity = `0.2663` (`>=0.70`: 0, `>=0.55`: 0, `>=0.45`: 0)
- **Length Distribution**: Words min/median/mean/max = `9 / 14.0 / 14.21 / 21`; prompts `< 6` words = `0`
- **`general_instruction` Non-Technical Coverage (`105` rows)**: DevOps/CLI hits = `0`, technical term hits = `0`
  - Subcategories: `{'summarization_rewriting': 45, 'translation_localization': 25, 'proofreading_formatting': 13, 'checklists_everyday': 22}`

### Incoming Cross-Pool Leakage & Similarity Audit

| Reference Pool | Ref Rows | Exact Matches | Normalized Matches | Max TF-IDF Sim | Pairs >= 0.70 | Pairs >= 0.55 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `orig_train_192` | 192 | 0 | 0 | 0.3882 | 0 | 0 |
| `staged_synth_579` | 579 | 0 | 0 | 0.4140 | 0 | 0 |
| `frozen_test_48` | 48 | 0 | 0 | 0.3840 | 0 | 0 |
| `excluded_review_21` | 21 | 0 | 0 | 0.1667 | 0 | 0 |
| `benchmark_suite` | 30 | 0 | 0 | 0.1529 | 0 | 0 |
| `independent_eval_180` | 180 | 0 | 0 | 0.3600 | 0 | 0 |

## 3. Independent Evaluation Dataset (`180` Examples) Quality Audit

- **Schema & Missing Values**: Missing columns = `[]`, null cells = `{'eval_id': 0, 'prompt': 0, 'task_category': 0, 'subcategory': 0, 'difficulty': 0, 'generation_provenance': 0, 'review_status': 0}`, invalid labels = `0`
- **Balanced 6-Class Distribution (`30` per class)**: `True` (`{'general_instruction': 30, 'creative_and_writing': 30, 'code_generation': 30, 'data_analysis': 30, 'security_analysis': 30, 'reasoning_and_math': 30}`)
- **Internal Uniqueness**: Exact duplicates = `0`, normalized duplicates = `0`, max internal TF-IDF cosine similarity = `0.2272` (`>=0.70`: 0, `>=0.55`: 0)
- **Length Distribution**: Words min/median/mean/max = `10 / 14.0 / 14.34 / 22`

### Independent Eval Cross-Pool Leakage & Similarity Audit

| Reference Pool | Ref Rows | Exact Matches | Normalized Matches | Max TF-IDF Sim | Pairs >= 0.70 | Pairs >= 0.55 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `orig_train_192` | 192 | 0 | 0 | 0.4447 | 0 | 0 |
| `staged_synth_579` | 579 | 0 | 0 | 0.4348 | 0 | 0 |
| `frozen_test_48` | 48 | 0 | 0 | 0.3054 | 0 | 0 |
| `excluded_review_21` | 21 | 0 | 0 | 0.1531 | 0 | 0 |
| `benchmark_suite` | 30 | 0 | 0 | 0.2459 | 0 | 0 |

## 4. Boundary & Label Consistency Triage (`task_classifier_v5_expansion_review.csv`)

- **Incoming Audited**: `215`
- **Flagged for Human Review**: `36` (`{'general_instruction': 22, 'creative_and_writing': 3, 'data_analysis': 7, 'reasoning_and_math': 4}`)
- **Clean / Unflagged**: `179`
- **Advisory Model Disagreement Counts** (triage signal only, NOT accuracy): `v1_diff=23`, `v4_diff=30`, `both_disagree_same_alt=8`

No labels were silently modified. All flagged boundary candidates sit in `data/review/task_classifier_v5_expansion_review.csv` with `review_status = pending_human_review`.
