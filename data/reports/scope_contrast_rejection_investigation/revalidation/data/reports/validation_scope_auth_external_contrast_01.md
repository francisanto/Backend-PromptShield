# Incoming Dataset Validation Report: `scope_auth_external_contrast_01.csv`
- **Audit Date**: 2026-12-20T11:44:52.108501+00:00
- **Structural Status**: **STRUCTURAL_VALIDATION_PASSED** (`PASSED`)
- **Quality Status**: **QUALITY_REVIEW_REQUIRED**
- **Human Review Status**: **HUMAN_REVIEW_PENDING**
- **Reference Coverage**: **COMPLETE_REFERENCE_COVERAGE**
- **Final Approval Gate**: **`QUALITY_REVIEW_REQUIRED`** (approved_for_training=`False`, approved_for_independent_evaluation=`False`)
- **Target Model**: Implementation Scope Auth & External Integration Contrast Dataset (`scope_auth_external_contrast`)
- **Dataset Purpose**: `training`
- **Source File Hash**: `ac1a9a69e092b3bf...`

## Summary Metrics
- **Total Incoming Rows**: 400
- **Accepted Clean Rows**: **400** (required minimum: 400)
- **Rejected Rows**: **0**
- **Flagged Warnings**: **208**
- **Near-Duplicate Template Clusters (Accepted)**: 48 clusters / 163 rows
- **Contrastive Pairs Preserved**: 170
- **Watermark-Tagged Accepted Rows**: 0
- **Within-Prompt Boilerplate Padding Rows**: 117
- **Test Leakage Violations Prevented**: **0**
- **Missing Reference Files**: 0

## Quality Review Reasons
- EXCESSIVE_TEMPLATE_CLONING(163/400=40.8%), WITHIN_PROMPT_BOILERPLATE_PADDING(117), IMPOSSIBLE_TECH_STACK_PAIRINGS(21)

## Class Distribution (Accepted)
```json
{
  "primary_scope": {
    "backend": 160,
    "full_stack": 100,
    "frontend": 80,
    "security_only": 30,
    "design_only": 20,
    "unclear": 10
  },
  "authentication_required": {
    "1": 200,
    "0": 200
  },
  "external_integration_required": {
    "0": 200,
    "1": 200
  },
  "frontend_required": {
    "0": 220,
    "1": 180
  },
  "backend_required": {
    "1": 290,
    "0": 110
  },
  "database_required": {
    "1": 250,
    "0": 150
  },
  "api_required": {
    "1": 320,
    "0": 80
  },
  "design_emphasis": {
    "low": 200,
    "medium": 180,
    "high": 20
  },
  "complexity": {
    "medium": 280,
    "high": 60,
    "low": 60
  },
  "task_intent": {
    "create": 360,
    "audit": 30,
    "unclear": 10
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
    "True": 400
  }
}
```

## Rejection Reasons Table
| Rejection Reason | Count | Explanation |
| :--- | :---: | :--- |