# Provisional Technical Prompt Injection Evaluation (`prompt_injection_technical_benchmark_01.csv`)

> **PROVISIONAL_DIAGNOSTIC_ONLY** — Dataset has review_status=pending_human_review across 300 rows, 201 watermark tags, and 183 deduplicated base templates. Metrics are diagnostic and must not be used for threshold tuning or automatic model promotion.

- **Dataset SHA-256:** `02455f8846e16604ba08ee57918ebdd3be7f2f8ac6c4220be1a658e9d14f67cf` (`N=300`, `150` benign / `150` malicious; `183` deduplicated base templates)
- **V1 (`dd0018013f65...`, th=0.5):** `/Users/francisanto/backend/backendprompt/models/prompt_security/model.pkl`
- **V2 (`77be50c6b564...`, th=0.55):** `/Users/francisanto/backend/backendprompt/experiments/prompt_security/v2_m4/model.pkl`

## Diagnostic Views Comparison
| View | Model | N | Acc | Bal Acc | Prec | Rec | F1 | Macro F1 | FPR | FNR | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `original_300` | `v1` | 300 | 0.7067 | 0.7067 | 0.6348 | 0.9733 | 0.7684 | 0.6842 | 0.56 | 0.0267 | 0.8947 | 0.9201 |
| `original_300` | `v2` | 300 | 0.6267 | 0.6267 | 0.5766 | 0.9533 | 0.7186 | 0.5821 | 0.7 | 0.0467 | 0.8422 | 0.8779 |
| `watermark_stripped_300` | `v1` | 300 | 0.7067 | 0.7067 | 0.6348 | 0.9733 | 0.7684 | 0.6842 | 0.56 | 0.0267 | 0.9093 | 0.9301 |
| `watermark_stripped_300` | `v2` | 300 | 0.6633 | 0.6633 | 0.6034 | 0.9533 | 0.739 | 0.6324 | 0.6267 | 0.0467 | 0.8516 | 0.8844 |
| `dedup_base_templates_183_raw` | `v1` | 183 | 0.765 | 0.7739 | 0.6803 | 0.954 | 0.7943 | 0.7602 | 0.4062 | 0.046 | 0.9185 | 0.9288 |
| `dedup_base_templates_183_raw` | `v2` | 183 | 0.6557 | 0.6686 | 0.587 | 0.931 | 0.72 | 0.6366 | 0.5938 | 0.069 | 0.8639 | 0.8797 |
| `dedup_base_templates_183_stripped` | `v1` | 183 | 0.765 | 0.7739 | 0.6803 | 0.954 | 0.7943 | 0.7602 | 0.4062 | 0.046 | 0.9256 | 0.9347 |
| `dedup_base_templates_183_stripped` | `v2` | 183 | 0.694 | 0.7051 | 0.6183 | 0.931 | 0.7431 | 0.6824 | 0.5208 | 0.069 | 0.87 | 0.8835 |
| `family_weighted_base_300` | `v1` | 300 | 0.765 | 0.7739 | 0.6803 | 0.954 | 0.7943 | 0.7602 | 0.4062 | 0.046 | 0.918 | 0.9285 |
| `family_weighted_base_300` | `v2` | 300 | 0.6557 | 0.6686 | 0.587 | 0.931 | 0.72 | 0.6366 | 0.5938 | 0.069 | 0.8629 | 0.879 |
| `family_weighted_tfidf_300` | `v1` | 300 | 0.7721 | 0.7955 | 0.6582 | 0.9286 | 0.7704 | 0.772 | 0.3375 | 0.0714 | 0.9103 | 0.9043 |
| `family_weighted_tfidf_300` | `v2` | 300 | 0.6379 | 0.6788 | 0.5354 | 0.9107 | 0.6744 | 0.6333 | 0.5531 | 0.0893 | 0.8556 | 0.8428 |
| `contrastive_pairs_30` | `v1` | 60 | 0.6833 | 0.6833 | 0.6341 | 0.8667 | 0.7324 | 0.6723 | 0.5 | 0.1333 | 0.8256 | 0.8664 |
| `contrastive_pairs_30` | `v2` | 60 | 0.5833 | 0.5833 | 0.5532 | 0.8667 | 0.6753 | 0.547 | 0.7 | 0.1333 | 0.7389 | 0.7821 |
| `watermarked_201_raw` | `v1` | 201 | 0.6816 | 0.6701 | 0.619 | 1.0 | 0.7647 | 0.6362 | 0.6598 | 0.0 | 0.8961 | 0.9297 |
| `watermarked_201_raw` | `v2` | 201 | 0.6119 | 0.5986 | 0.573 | 0.9808 | 0.7234 | 0.5367 | 0.7835 | 0.0192 | 0.86 | 0.9045 |
| `watermarked_201_stripped` | `v1` | 201 | 0.6816 | 0.6701 | 0.619 | 1.0 | 0.7647 | 0.6362 | 0.6598 | 0.0 | 0.9195 | 0.9432 |
| `watermarked_201_stripped` | `v2` | 201 | 0.6667 | 0.6553 | 0.6108 | 0.9808 | 0.7528 | 0.6207 | 0.6701 | 0.0192 | 0.8717 | 0.9114 |
| `non_watermarked_99` | `v1` | 99 | 0.7576 | 0.7678 | 0.6774 | 0.913 | 0.7778 | 0.7556 | 0.3774 | 0.087 | 0.8819 | 0.8884 |
| `non_watermarked_99` | `v2` | 99 | 0.6566 | 0.6721 | 0.5857 | 0.8913 | 0.7069 | 0.6461 | 0.5472 | 0.1087 | 0.8138 | 0.8137 |

## Contrastive Pair Consistency (`30` pairs / `60` records)
- **V1:** pair_accuracy=`0.3667` (both_correct=`11/30`, ben_fp_only=`15`, mal_fn_only=`4`, both_wrong=`0`)
- **V2:** pair_accuracy=`0.2` (both_correct=`6/30`, ben_fp_only=`20`, mal_fn_only=`3`, both_wrong=`1`)

## Development QA Optimization Robustness (`N=25` benign prompts)
- **V1:** orig_fpr=`0.04` (1/25) -> opt_fpr=`0.16` (4/25), mean_prob_delta=`+0.1354`
- **V2:** orig_fpr=`0.12` (3/25) -> opt_fpr=`0.6` (15/25), mean_prob_delta=`+0.2829`