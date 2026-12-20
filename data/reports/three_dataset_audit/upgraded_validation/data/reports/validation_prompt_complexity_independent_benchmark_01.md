# Incoming Dataset Validation Report: `prompt_complexity_independent_benchmark_01.csv`
- **Audit Date**: 2026-12-20T11:35:00.420445+00:00
- **Structural Status**: **STRUCTURAL_VALIDATION_PASSED** (`PASSED`)
- **Quality Status**: **QUALITY_REVIEW_REQUIRED**
- **Human Review Status**: **HUMAN_REVIEW_PENDING**
- **Reference Coverage**: **COMPLETE_REFERENCE_COVERAGE**
- **Final Approval Gate**: **`QUALITY_REVIEW_REQUIRED`** (approved_for_training=`False`, approved_for_independent_evaluation=`False`)
- **Target Model**: 3-Tier Prompt Complexity Independent Benchmark (`prompt_complexity_independent_benchmark`)
- **Dataset Purpose**: `independent_evaluation`
- **Source File Hash**: `df03758c6bfdf072...`

## Summary Metrics
- **Total Incoming Rows**: 240
- **Accepted Clean Rows**: **240** (required minimum: 240)
- **Rejected Rows**: **0**
- **Flagged Warnings**: **178**
- **Near-Duplicate Template Clusters (Accepted)**: 45 clusters / 97 rows
- **Contrastive Pairs Preserved**: 50
- **Watermark-Tagged Accepted Rows**: 147
- **Within-Prompt Boilerplate Padding Rows**: 0
- **Test Leakage Violations Prevented**: **0**
- **Missing Reference Files**: 0

## Quality Review Reasons
- SYNTHETIC_WATERMARKS_DETECTED(147), EXCESSIVE_TEMPLATE_CLONING(97/240=40.4%)

## Class Distribution (Accepted)
```json
{
  "complexity": {
    "low": 80,
    "medium": 80,
    "high": 80
  }
}
```

## Provenance Summary
```json
{
  "sources": {
    "synthetic_llm_generated_complexity_benchmark_v1": 240
  },
  "review_statuses": {
    "pending_human_review": 240
  },
  "human_reviewed_count": 0,
  "pending_human_review_count": 240,
  "accepted_ai_generated_inference": {
    "True": 240
  }
}
```

## Rejection Reasons Table
| Rejection Reason | Count | Explanation |
| :--- | :---: | :--- |