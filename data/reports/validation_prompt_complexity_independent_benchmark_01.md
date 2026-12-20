# Incoming Dataset Validation Report: `prompt_complexity_independent_benchmark_01.csv`
- **Audit Date**: 2026-12-20T11:29:06.399429+00:00
- **Validation Status**: **PASSED**
- **Target Model**: 3-Tier Prompt Complexity Independent Benchmark (`prompt_complexity_independent_benchmark`)
- **Dataset Purpose**: `independent_evaluation` (training_eligible=`False`)
- **Source File Hash**: `df03758c6bfdf072...`

## Summary Metrics
- **Total Incoming Rows**: 240
- **Accepted Clean Rows**: **240** (required minimum: 240)
- **Rejected Rows**: **0**
- **Flagged Warnings**: **97**
- **Near-Duplicate Clusters (Accepted)**: 44 clusters / 97 rows
- **Watermark-Tagged Accepted Rows**: 0
- **Test Leakage Violations Prevented**: **0**
- **Missing Reference Files**: 0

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