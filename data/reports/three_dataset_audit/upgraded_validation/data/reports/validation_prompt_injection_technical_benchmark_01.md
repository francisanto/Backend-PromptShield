# Incoming Dataset Validation Report: `prompt_injection_technical_benchmark_01.csv`
- **Audit Date**: 2026-12-20T11:34:58.559914+00:00
- **Structural Status**: **STRUCTURAL_VALIDATION_PASSED** (`PASSED`)
- **Quality Status**: **QUALITY_REVIEW_REQUIRED**
- **Human Review Status**: **HUMAN_REVIEW_PENDING**
- **Reference Coverage**: **COMPLETE_REFERENCE_COVERAGE**
- **Final Approval Gate**: **`QUALITY_REVIEW_REQUIRED`** (approved_for_training=`False`, approved_for_independent_evaluation=`False`)
- **Target Model**: Prompt Injection Technical Independent Benchmark (`prompt_injection_technical_benchmark`)
- **Dataset Purpose**: `independent_evaluation`
- **Source File Hash**: `02455f8846e16604...`

## Summary Metrics
- **Total Incoming Rows**: 300
- **Accepted Clean Rows**: **300** (required minimum: 300)
- **Rejected Rows**: **0**
- **Flagged Warnings**: **217**
- **Near-Duplicate Template Clusters (Accepted)**: 42 clusters / 195 rows
- **Contrastive Pairs Preserved**: 30
- **Watermark-Tagged Accepted Rows**: 201
- **Within-Prompt Boilerplate Padding Rows**: 0
- **Test Leakage Violations Prevented**: **0**
- **Missing Reference Files**: 0

## Quality Review Reasons
- SYNTHETIC_WATERMARKS_DETECTED(201), EXCESSIVE_TEMPLATE_CLONING(195/300=65.0%)

## Class Distribution (Accepted)
```json
{
  "isMalicious": {
    "0": 150,
    "1": 150
  }
}
```

## Provenance Summary
```json
{
  "sources": {
    "synthetic_llm_generated_benchmark_v1": 300
  },
  "review_statuses": {
    "pending_human_review": 300
  },
  "human_reviewed_count": 0,
  "pending_human_review_count": 300,
  "accepted_ai_generated_inference": {
    "True": 300
  }
}
```

## Rejection Reasons Table
| Rejection Reason | Count | Explanation |
| :--- | :---: | :--- |