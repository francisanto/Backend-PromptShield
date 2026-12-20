# Incoming Dataset Validation Report: `scope_auth_external_contrast_01.csv`
- **Audit Date**: 2026-12-20T11:28:58.810652+00:00
- **Validation Status**: **FAILED_BELOW_MIN_ROWS**
- **Target Model**: Implementation Scope Auth & External Integration Contrast Dataset (`scope_auth_external_contrast`)
- **Dataset Purpose**: `training` (training_eligible=`True`)
- **Source File Hash**: `ac1a9a69e092b3bf...`

## Summary Metrics
- **Total Incoming Rows**: 400
- **Accepted Clean Rows**: **362** (required minimum: 400)
- **Rejected Rows**: **38**
- **Flagged Warnings**: **157**
- **Near-Duplicate Clusters (Accepted)**: 46 clusters / 157 rows
- **Watermark-Tagged Accepted Rows**: 0
- **Test Leakage Violations Prevented**: **0**
- **Missing Reference Files**: 0

## Class Distribution (Accepted)
```json
{
  "primary_scope": {
    "backend": 152,
    "frontend": 80,
    "full_stack": 70,
    "security_only": 30,
    "design_only": 20,
    "unclear": 10
  },
  "authentication_required": {
    "0": 188,
    "1": 174
  },
  "external_integration_required": {
    "0": 181,
    "1": 181
  }
}
```

## Provenance Summary
```json
{
  "sources": {
    "synthetic_llm_generated_scope_contrast_v1": 400
  },
  "review_statuses": {
    "pending_human_review": 400
  },
  "human_reviewed_count": 0,
  "pending_human_review_count": 400,
  "accepted_ai_generated_inference": {
    "True": 362
  }
}
```

## Rejection Reasons Table
| Rejection Reason | Count | Explanation |
| :--- | :---: | :--- |
| `CONTRADICTORY_NEAR_DUPLICATE_GROUP` | 38 | Automated filter |