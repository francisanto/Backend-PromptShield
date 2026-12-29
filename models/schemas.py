from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field, field_validator

from analyzers.model_registry import get_default_model_configuration


def _default_cfg() -> Dict[str, Any]:
    return get_default_model_configuration()


def _validate_version_flag(value: Optional[str], field_name: str, supported: Tuple[str, ...]) -> str:
    """Normalize and validate an optional model version selector against registry defaults."""
    default_val = _default_cfg().get(field_name, supported[0])
    norm = (value if value is not None and str(value).strip() else str(default_val)).strip().lower()
    if norm not in supported:
        choices = ", ".join(f"'{v}'" for v in supported)
        raise ValueError(f"Unsupported {field_name} '{value}'. Supported values: {choices}.")
    return norm


def _validate_scope_id(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    norm = value.strip().lower()
    supported = ("frontend", "backend", "full_stack", "design_only", "security_only", "unclear")
    if norm not in supported:
        raise ValueError(f"Unsupported selected_scope_id '{value}'. Supported: {', '.join(supported)}.")
    return norm


def _validate_preset(value: Optional[str]) -> str:
    norm = (value or "balanced").strip().lower()
    supported = {
        "balanced", "cost_optimized", "quality_optimized", "long_context",
        "agentic_power", "ecosystem_integration", "privacy_enterprise", "privacy_focused",
        "full_stack", "frontend_ui", "code_ownership",
    }
    if norm not in supported:
        raise ValueError(f"Unsupported preset '{value}'. Supported: {', '.join(sorted(supported))}.")
    return norm


def _validate_requirement_head_versions(value: Optional[Dict[str, str]]) -> Optional[Dict[str, str]]:
    if value is None:
        return None
    valid_heads = {
        "frontend_required",
        "backend_required",
        "database_required",
        "api_required",
        "authentication_required",
        "external_integration_required",
    }
    valid_versions = {"v1", "v2", "v4"}
    cleaned: Dict[str, str] = {}
    for k, v in value.items():
        if k not in valid_heads:
            raise ValueError(f"Unknown requirement head '{k}'. Valid heads: {', '.join(sorted(valid_heads))}.")
        norm_v = str(v or "").strip().lower()
        if norm_v not in valid_versions:
            raise ValueError(f"Unsupported version '{v}' for requirement head '{k}'. Supported: 'v1', 'v2', 'v4'.")
        cleaned[k] = norm_v
    return cleaned


class AnalysisMode(str, Enum):
    PROMPT_SECURITY = "prompt_security"
    APPLICATION_RISK = "application_risk"
    BOTH = "both"


class PromptRequest(BaseModel):
    prompt: str = Field(
        ...,
        description="The prompt text to analyze"
    )
    analysis_mode: Optional[AnalysisMode] = Field(
        default=AnalysisMode.BOTH,
        description="Analysis mode: 'prompt_security', 'application_risk', or 'both'"
    )
    task_version: Optional[str] = Field(
        default_factory=lambda: str(_default_cfg().get("task_version", "v5")),
        description="Task Classifier version: 'v5' (default), 'v4', or 'v1'"
    )
    prompt_security_version: Optional[str] = Field(
        default_factory=lambda: str(_default_cfg().get("prompt_security_version", "v3")),
        description="Prompt Security model version: 'v3' (default), 'v2', or 'v1'"
    )
    app_security_version: Optional[str] = Field(
        default_factory=lambda: str(_default_cfg().get("app_security_version", "v1")),
        description="Application Security model version: 'v1' (default), 'v7', or 'v8' candidate"
    )

    @field_validator("prompt")
    @classmethod
    def check_prompt(cls, v: str) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("Prompt cannot be empty or contain only whitespace.")
        return v

    @field_validator("task_version")
    @classmethod
    def check_task_version(cls, v: Optional[str]) -> str:
        return _validate_version_flag(v, "task_version", ("v1", "v4", "v5"))

    @field_validator("prompt_security_version")
    @classmethod
    def check_prompt_security_version(cls, v: Optional[str]) -> str:
        return _validate_version_flag(v, "prompt_security_version", ("v1", "v2", "v3"))

    @field_validator("app_security_version")
    @classmethod
    def check_app_security_version(cls, v: Optional[str]) -> str:
        return _validate_version_flag(v, "app_security_version", ("v1", "v7", "v8"))


# ---------------------------------------------------------------------------
# Model & Product Comparison Schemas
# ---------------------------------------------------------------------------

class ProductCategoryEnum(str, Enum):
    FOUNDATION_MODEL = "foundation_model"
    IDE_ASSISTANT = "ide_assistant"
    APP_BUILDER = "app_builder"


class RankingMethodEnum(str, Enum):
    WEIGHTED_SUM = "weighted_sum"
    TOPSIS = "topsis"


class RankingPresetEnum(str, Enum):
    BALANCED = "balanced"
    COST_OPTIMIZED = "cost_optimized"
    QUALITY_OPTIMIZED = "quality_optimized"
    LONG_CONTEXT = "long_context"


class ModelComparisonRequest(BaseModel):
    prompt: str = Field(
        ...,
        description="The prompt text to analyze and evaluate"
    )
    category: Optional[ProductCategoryEnum] = Field(
        default=ProductCategoryEnum.FOUNDATION_MODEL,
        description="Product category to compare: 'foundation_model', 'ide_assistant', or 'app_builder'"
    )
    method: Optional[RankingMethodEnum] = Field(
        default=RankingMethodEnum.WEIGHTED_SUM,
        description="Ranking methodology: 'weighted_sum' or 'topsis'"
    )
    preset: Optional[str] = Field(
        default="balanced",
        description="Weighting preset (e.g. 'balanced', 'cost_optimized', 'quality_optimized', 'agentic_power', 'full_stack')"
    )
    custom_weights: Optional[Dict[str, float]] = Field(
        default=None,
        description="Optional custom weights for ranking criteria"
    )
    models: Optional[List[str]] = Field(
        default=None,
        description="Optional list of specific model or product IDs to compare"
    )
    expected_output_tokens: Optional[int] = Field(
        default=None,
        description="Optional manual override for expected response length in tokens (for foundation models)"
    )
    include_deprecated: Optional[bool] = Field(
        default=False,
        description="Whether to include deprecated, retired, or discontinued items in comparison pool"
    )
    include_preview: Optional[bool] = Field(
        default=False,
        description="Whether to include preview models in comparison pool"
    )
    task_version: Optional[str] = Field(
        default_factory=lambda: str(_default_cfg().get("task_version", "v5")),
        description="Task Classifier version: 'v5' (default), 'v4', or 'v1'"
    )

    @field_validator("prompt")
    @classmethod
    def check_comp_prompt(cls, v: str) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("Prompt cannot be empty or contain only whitespace.")
        return v

    @field_validator("task_version")
    @classmethod
    def check_task_version(cls, v: Optional[str]) -> str:
        return _validate_version_flag(v, "task_version", ("v1", "v4", "v5"))

    @field_validator("preset")
    @classmethod
    def check_preset(cls, v: Optional[str]) -> str:
        return _validate_preset(v)


class CostBreakdownSchema(BaseModel):
    input_tokens: int
    estimated_output_tokens: int
    input_cost_usd: Optional[float] = None
    output_cost_usd: Optional[float] = None
    total_estimated_cost_usd: Optional[float] = None
    input_cost_per_m: Optional[float] = None
    output_cost_per_m: Optional[float] = None
    pricing_effective_date: str
    currency: str = "USD"
    pricing_status: str = "known"
    is_estimate: bool = True
    cached_input_tokens: int = 0
    cached_input_cost_per_m: Optional[float] = None
    cached_input_cost_usd: Optional[float] = None
    long_context_applied: bool = False
    long_context_threshold_tokens: Optional[int] = None
    active_rate_tier: str = "standard"
    pricing_source_url: Optional[str] = ""
    thinking_tokens_note: Optional[str] = ""
    assumptions: List[str] = []
    limitations: List[str] = []


class ModelComparisonItemSchema(BaseModel):
    model_id: str
    display_name: str
    provider: str
    context_window_tokens: int
    token_count: int
    token_count_method: str
    is_exact_token_count: bool
    estimated_output_tokens: int
    cost_breakdown: CostBreakdownSchema
    suitability_score: float
    capabilities: List[str]
    strengths: List[str]
    provenance: Dict[str, str]
    lifecycle_status: str
    source_url: Optional[str] = ""
    verification_date: Optional[str] = ""
    last_audit_date: Optional[str] = "2026-12-02"
    unverified_fields: List[str] = []
    token_count_confidence: Optional[float] = None
    token_count_disclaimer: Optional[str] = None
    token_fallback_used: bool = False
    token_error_message: Optional[str] = None
    official_api_method: Optional[str] = ""
    output_token_source: str = "heuristic_rule_estimate"


class RankedModelSchema(BaseModel):
    rank: int
    model_id: str
    display_name: str
    provider: str
    score: float
    suitability_score: float
    estimated_cost_usd: Optional[float] = None
    token_count: int
    token_count_provenance: str
    latency_status: str
    benchmark_status: str
    reasoning: str
    lifecycle_status: str
    score_type: Optional[str] = "heuristic_recommendation_score"
    score_basis: Optional[str] = "heuristic_mcdm_composite"
    score_breakdown: Dict[str, float] = {}
    score_disclaimer: Optional[str] = None
    token_count_method: Optional[str] = "exact"
    token_count_confidence: Optional[float] = None
    token_count_disclaimer: Optional[str] = None


class RankedProductSchema(BaseModel):
    rank: int
    product_id: str
    display_name: str
    vendor: str
    category: str
    score: float
    availability: str
    pricing_summary: str
    key_strengths: List[str]
    reasoning: str
    supported_models_or_stacks: List[str]
    source_url: str
    verification_date: str
    score_type: Optional[str] = "heuristic_recommendation_score"
    score_basis: Optional[str] = "manual_rubric_heuristic_evaluation"
    score_breakdown: Dict[str, float] = {}
    score_disclaimer: Optional[str] = None


class ProductComparisonItemSchema(BaseModel):
    product_id: str
    display_name: str
    vendor: str
    category: str
    availability: str
    pricing_tier_summary: str
    pricing_model: str
    free_tier: str
    paid_tiers: List[str]
    key_capabilities: List[str]
    context_or_stack_details: List[str]
    privacy_or_limitations: str
    description: str
    source_url: str
    verification_date: str
    provenance: Dict[str, str]
    last_audit_date: Optional[str] = "2026-12-02"
    unverified_fields: List[str] = []
    score_basis: Optional[str] = "manual_rubric_heuristic_evaluation"


class PromptFeaturesSchema(BaseModel):
    char_length: int
    word_count: int
    line_count: int
    code_proportion: float
    has_code_block: bool
    complexity_score: float
    technical_keyword_density: float
    security_sensitivity: float
    estimated_output_tokens: int
    detected_indicators: List[str]
    output_token_estimation_method: str = "heuristic_rule_estimate"
    output_token_assumptions: List[str] = []
    output_token_limitations: List[str] = []


class TaskClassificationSchema(BaseModel):
    predicted_category: str
    primary_domain: Optional[str] = None
    confidence: float
    category_probabilities: Dict[str, float]
    model_source: str
    model_version: Optional[str] = "v1"
    ml_predicted_category: Optional[str] = None
    is_low_confidence: Optional[bool] = False
    top_categories: Optional[List[str]] = None
    confidence_status: Optional[str] = "confident"


class ModelComparisonResponse(BaseModel):
    status: str = "success"
    category: str = "foundation_model"
    prompt_text: str
    prompt_features: PromptFeaturesSchema
    task_classification: TaskClassificationSchema
    ranking_method: str
    ranking_preset: str
    applied_weights: Dict[str, float]
    ranked_models: List[RankedModelSchema] = []
    model_details: Dict[str, ModelComparisonItemSchema] = {}
    ranked_products: Optional[List[RankedProductSchema]] = None
    product_details: Optional[Dict[str, ProductComparisonItemSchema]] = None
    scope_context_applied: Optional[Dict[str, Any]] = None
    provenance_declarations: Dict[str, str]


class ModelMetadataSchema(BaseModel):
    model_id: str
    api_model_id: Optional[str] = None
    aliases: List[str] = []
    display_name: str
    provider: str
    family: str
    category: str = "foundation_model"
    context_window_tokens: Optional[int] = None
    max_output_tokens: Optional[int] = None
    input_cost_per_m: Optional[float] = None
    output_cost_per_m: Optional[float] = None
    cached_input_cost_per_m: Optional[float] = None
    pricing_effective_date: Optional[str] = None
    currency: Optional[str] = "USD"
    tokenizer_name: Optional[str] = None
    capabilities: List[str] = []
    strengths: List[str] = []
    description: str = ""
    lifecycle_status: str
    source_url: Optional[str] = ""
    verification_date: Optional[str] = ""
    last_verified_at: Optional[str] = None
    deprecation_date: Optional[str] = None
    retirement_date: Optional[str] = None
    replacement_model_id: Optional[str] = None
    pricing_tier_summary: Optional[str] = None
    supported_options: Optional[List[str]] = None
    last_audit_date: Optional[str] = "2026-12-02"
    unverified_fields: List[str] = []
    is_stale_pricing: Optional[bool] = False
    pricing_verification_date: Optional[str] = None


# ---------------------------------------------------------------------------
# Unified Workflow & Optimization Schemas
# ---------------------------------------------------------------------------

class WorkflowRequest(BaseModel):
    prompt: str = Field(..., description="The prompt text to run through the unified Guardvane workflow")
    analysis_mode: Optional[AnalysisMode] = Field(default=AnalysisMode.BOTH)
    scope_version: Optional[str] = Field(default_factory=lambda: str(_default_cfg().get("scope_version", "v4")), description="Implementation Scope Predictor version: 'v4' (default), 'v2', or 'v1'")
    task_version: Optional[str] = Field(default_factory=lambda: str(_default_cfg().get("task_version", "v5")), description="Task Classifier version: 'v5' (default), 'v4', or 'v1'")
    prompt_security_version: Optional[str] = Field(default_factory=lambda: str(_default_cfg().get("prompt_security_version", "v3")), description="Prompt Security version: 'v3' (default), 'v2', or 'v1'")
    app_security_version: Optional[str] = Field(default_factory=lambda: str(_default_cfg().get("app_security_version", "v1")), description="Application Security version: 'v1' (default), 'v7', or 'v8'")
    complexity_version: Optional[str] = Field(default_factory=lambda: str(_default_cfg().get("complexity_version", "v4")), description="Complexity model version: 'v4' (default), 'v2', or 'scope_head'")
    requirement_head_versions: Optional[Dict[str, str]] = Field(default=None, description="Optional per-requirement head version mapping (defaults to hybrid v4/v1 policy from registry.json)")
    selected_scope_id: Optional[str] = Field(default=None, description="Optional user-confirmed scope ID (frontend, backend, full_stack)")
    user_clarification: Optional[str] = Field(default=None, description="Optional objective clarification for prompt optimization")
    method: Optional[RankingMethodEnum] = Field(default=RankingMethodEnum.WEIGHTED_SUM)
    preset: Optional[str] = Field(default="balanced")
    custom_weights: Optional[Dict[str, float]] = Field(default=None)
    models: Optional[List[str]] = Field(default=None, description="Optional foundation model IDs")
    ide_ids: Optional[List[str]] = Field(default=None, description="Optional IDE product IDs")
    app_builder_ids: Optional[List[str]] = Field(default=None, description="Optional AI app builder product IDs")
    expected_output_tokens: Optional[int] = Field(default=None, ge=1)
    include_deprecated: Optional[bool] = Field(default=False)
    include_preview: Optional[bool] = Field(default=False)
    include_foundation_models: Optional[bool] = Field(default=True)
    include_ide_comparison: Optional[bool] = Field(default=None, description="Null uses relevance detection; true/false forces inclusion/exclusion")
    include_app_builder_comparison: Optional[bool] = Field(default=None, description="Null uses relevance detection; true/false forces inclusion/exclusion")
    selected_model_id: Optional[str] = Field(default=None, description="Optional selected foundation model ID passed into optimizer budget checks")

    @field_validator("prompt")
    @classmethod
    def check_prompt(cls, v: str) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("Prompt cannot be empty or contain only whitespace.")
        return v

    @field_validator("scope_version")
    @classmethod
    def check_scope_version(cls, v: Optional[str]) -> str:
        return _validate_version_flag(v, "scope_version", ("v1", "v2", "v4"))

    @field_validator("task_version")
    @classmethod
    def check_task_version(cls, v: Optional[str]) -> str:
        return _validate_version_flag(v, "task_version", ("v1", "v4", "v5"))

    @field_validator("prompt_security_version")
    @classmethod
    def check_prompt_security_version(cls, v: Optional[str]) -> str:
        return _validate_version_flag(v, "prompt_security_version", ("v1", "v2", "v3"))

    @field_validator("app_security_version")
    @classmethod
    def check_app_security_version(cls, v: Optional[str]) -> str:
        return _validate_version_flag(v, "app_security_version", ("v1", "v7", "v8"))

    @field_validator("complexity_version")
    @classmethod
    def check_complexity_version(cls, v: Optional[str]) -> str:
        return _validate_version_flag(v, "complexity_version", ("scope_head", "v2", "v4"))

    @field_validator("requirement_head_versions")
    @classmethod
    def check_requirement_head_versions(cls, v: Optional[Dict[str, str]]) -> Optional[Dict[str, str]]:
        return _validate_requirement_head_versions(v)

    @field_validator("selected_scope_id")
    @classmethod
    def check_selected_scope_id(cls, v: Optional[str]) -> Optional[str]:
        return _validate_scope_id(v)

    @field_validator("preset")
    @classmethod
    def check_preset(cls, v: Optional[str]) -> str:
        return _validate_preset(v)


class OptimizeRequest(BaseModel):
    prompt: str = Field(..., description="The prompt text to analyze and deterministically optimize")
    scope_version: Optional[str] = Field(default_factory=lambda: str(_default_cfg().get("scope_version", "v4")))
    task_version: Optional[str] = Field(default_factory=lambda: str(_default_cfg().get("task_version", "v5")))
    prompt_security_version: Optional[str] = Field(default_factory=lambda: str(_default_cfg().get("prompt_security_version", "v3")))
    app_security_version: Optional[str] = Field(default_factory=lambda: str(_default_cfg().get("app_security_version", "v1")))
    complexity_version: Optional[str] = Field(default_factory=lambda: str(_default_cfg().get("complexity_version", "v4")))
    requirement_head_versions: Optional[Dict[str, str]] = Field(default=None)
    task_category: Optional[str] = Field(default=None)
    user_clarification: Optional[str] = Field(default=None)
    selected_model_id: Optional[str] = Field(default=None)

    @field_validator("prompt")
    @classmethod
    def check_prompt(cls, v: str) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("Prompt cannot be empty or contain only whitespace.")
        return v

    @field_validator("scope_version")
    @classmethod
    def check_scope_version(cls, v: Optional[str]) -> str:
        return _validate_version_flag(v, "scope_version", ("v1", "v2", "v4"))

    @field_validator("task_version")
    @classmethod
    def check_task_version(cls, v: Optional[str]) -> str:
        return _validate_version_flag(v, "task_version", ("v1", "v4", "v5"))

    @field_validator("prompt_security_version")
    @classmethod
    def check_prompt_security_version(cls, v: Optional[str]) -> str:
        return _validate_version_flag(v, "prompt_security_version", ("v1", "v2", "v3"))

    @field_validator("app_security_version")
    @classmethod
    def check_app_security_version(cls, v: Optional[str]) -> str:
        return _validate_version_flag(v, "app_security_version", ("v1", "v7", "v8"))

    @field_validator("complexity_version")
    @classmethod
    def check_complexity_version(cls, v: Optional[str]) -> str:
        return _validate_version_flag(v, "complexity_version", ("scope_head", "v2", "v4"))

    @field_validator("requirement_head_versions")
    @classmethod
    def check_requirement_head_versions(cls, v: Optional[Dict[str, str]]) -> Optional[Dict[str, str]]:
        return _validate_requirement_head_versions(v)


class WorkflowResponse(BaseModel):
    status: str = "success"
    prompt: str
    masked_prompt: str
    sensitive_data_scan: Dict[str, Any]
    security_analysis: Dict[str, Any]
    task_classification: Dict[str, Any]
    implementation_scope: Dict[str, Any]
    scope_alignment: Optional[Dict[str, Any]] = None
    complexity_and_requirements: Dict[str, Any]
    recommendations: List[Dict[str, str]]
    comparisons: Dict[str, Any]
    token_and_cost_estimates: Dict[str, Any]
    optimization: Dict[str, Any]
    post_optimization_analysis: Dict[str, Any]
    before_after_comparison: Dict[str, Any]
    warnings_or_errors: List[str] = []
    provenance: Dict[str, Any]


class OptimizeResponse(BaseModel):
    status: str = "success"
    masked_prompt: str
    implementation_scope: Dict[str, Any]
    task_classification: Dict[str, Any]
    original_security_analysis: Dict[str, Any]
    optimization: Dict[str, Any]
    post_optimization_analysis: Dict[str, Any]
    token_and_cost_estimates: Dict[str, Any]
    before_after_comparison: Dict[str, Any]
    provenance: Dict[str, Any]
