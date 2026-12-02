"""
PromptShield AI — Model Metadata, Product Registry & Freshness Catalog.
========================================================================
Audit Date: 2026-12-02
Provides a centralized, configurable registry of leading AI systems across three
distinct product categories:

1. Category A — Foundation Models (OpenAI, Google, Anthropic, xAI, DeepSeek)
2. Category B — IDEs & Coding Assistants (Cursor, Windsurf, GitHub Copilot, Google Antigravity)
3. Category C — AI App Builders (Vercel v0, Bolt.new, Lovable, Replit)

Enforces strict lifecycle and freshness verification:
- Default recommendation pools include ONLY verified, active, generally available systems.
- Retired, shut-down, deprecated, preview, and unverified systems are strictly excluded from default rankings.
- Stale or unknown pricing is flagged and never converted to free/zero-cost.
- Separates documented specifications (`api_model_id`, `aliases`, pricing tiers, capabilities)
  from subjective heuristic rubric scores (`criteria_scores`, `criteria_rationales`, `score_basis`).
- Prevents cross-category ranking: foundation models, IDEs, and app builders are evaluated
  under separate category-specific criteria, scoring models, and explanations.
- Records exact source URLs, effective dates, `last_verified_at`, audit timestamps, and field-level provenance.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Union


class LifecycleStatus(str, Enum):
    ACTIVE = "active"
    DEPRECATED = "deprecated"
    RETIRED = "retired"
    PREVIEW = "preview"
    UNVERIFIED = "unverified"


class ProductCategory(str, Enum):
    FOUNDATION_MODEL = "foundation_model"
    IDE_ASSISTANT = "ide_assistant"
    APP_BUILDER = "app_builder"


class ProductAvailability(str, Enum):
    GENERALLY_AVAILABLE = "generally_available"
    PUBLIC_BETA = "public_beta"
    WAITLIST = "waitlist"
    DISCONTINUED = "discontinued"
    UNVERIFIED = "unverified"


@dataclass
class ModelPricing:
    """Pricing metadata in USD per million tokens with freshness, tiers, and provenance tracking."""
    input_cost_per_m: Optional[float]
    output_cost_per_m: Optional[float]
    pricing_effective_date: str = "2026-12-01"
    pricing_verification_date: str = "2026-12-02"
    currency: str = "USD"
    is_known: bool = True
    is_stale: bool = False
    source_url: str = ""
    notes: Optional[str] = None
    cached_input_cost_per_m: Optional[float] = None
    cache_write_5m_cost_per_m: Optional[float] = None
    cache_write_1h_cost_per_m: Optional[float] = None
    long_context_threshold_tokens: Optional[int] = None
    long_context_input_multiplier: float = 1.0
    long_context_output_multiplier: float = 1.0
    long_context_cached_input_multiplier: float = 1.0
    peak_input_cost_per_m: Optional[float] = None
    peak_output_cost_per_m: Optional[float] = None
    peak_cached_input_cost_per_m: Optional[float] = None
    peak_hours_note: Optional[str] = None
    thinking_tokens_note: str = (
        "Reasoning/thinking models bill internal thinking tokens at output token rates."
    )


@dataclass
class ModelMetadata:
    """Specifications for a registered foundation model with audit tracking."""
    model_id: str
    display_name: str
    provider: str  # "openai", "google", "anthropic", "xai", "deepseek"
    family: str
    context_window_tokens: int
    max_output_tokens: int
    pricing: ModelPricing
    tokenizer_name: str
    category: ProductCategory = ProductCategory.FOUNDATION_MODEL
    capabilities: List[str] = field(default_factory=list)
    strengths: List[str] = field(default_factory=list)
    description: str = ""
    lifecycle_status: LifecycleStatus = LifecycleStatus.ACTIVE
    source_url: str = ""
    verification_date: str = "2026-12-02"
    last_audit_date: str = "2026-12-02"
    last_verified_at: str = ""
    api_model_id: str = ""
    aliases: List[str] = field(default_factory=list)
    deprecation_date: Optional[str] = None
    retirement_date: Optional[str] = None
    replacement_model_id: Optional[str] = None
    unverified_fields: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.api_model_id:
            self.api_model_id = self.model_id
        if not self.last_verified_at:
            self.last_verified_at = self.last_audit_date or self.verification_date


@dataclass
class IDEProductMetadata:
    """Specifications for a developer environment or coding assistant."""
    product_id: str
    display_name: str
    vendor: str
    category: ProductCategory = ProductCategory.IDE_ASSISTANT
    availability: ProductAvailability = ProductAvailability.GENERALLY_AVAILABLE
    supported_os: List[str] = field(default_factory=list)
    editor_integration: List[str] = field(default_factory=list)
    supported_models: List[str] = field(default_factory=list)
    key_capabilities: List[str] = field(default_factory=list)
    documented_capabilities: List[str] = field(default_factory=list)
    context_features: List[str] = field(default_factory=list)
    execution_capabilities: List[str] = field(default_factory=list)
    pricing_tier_summary: str = ""
    pricing_model: str = "freemium_subscription"
    free_tier: str = ""
    paid_tiers: List[str] = field(default_factory=list)
    privacy_statement: str = ""
    documented_limitations: List[str] = field(default_factory=list)
    description: str = ""
    source_url: str = ""
    verification_date: str = "2026-12-02"
    last_audit_date: str = "2026-12-02"
    last_verified_at: str = ""
    criteria_scores: Dict[str, float] = field(default_factory=dict)
    criteria_rationales: Dict[str, str] = field(default_factory=dict)
    score_basis: str = "manual_rubric_heuristic_evaluation"
    unverified_fields: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.documented_capabilities and self.key_capabilities:
            self.documented_capabilities = list(self.key_capabilities)
        if not self.last_verified_at:
            self.last_verified_at = self.last_audit_date or self.verification_date


@dataclass
class AppBuilderMetadata:
    """Specifications for an AI application builder or prototyping platform."""
    product_id: str
    display_name: str
    vendor: str
    category: ProductCategory = ProductCategory.APP_BUILDER
    availability: ProductAvailability = ProductAvailability.GENERALLY_AVAILABLE
    primary_stacks: List[str] = field(default_factory=list)
    supported_backends: List[str] = field(default_factory=list)
    database_auth_support: List[str] = field(default_factory=list)
    deployment_options: List[str] = field(default_factory=list)
    github_integration: str = ""
    source_code_export: str = ""
    key_capabilities: List[str] = field(default_factory=list)
    documented_capabilities: List[str] = field(default_factory=list)
    supported_models: List[str] = field(default_factory=list)
    pricing_tier_summary: str = ""
    pricing_model: str = "freemium_credits"
    free_tier: str = ""
    paid_tiers: List[str] = field(default_factory=list)
    documented_limitations: List[str] = field(default_factory=list)
    description: str = ""
    source_url: str = ""
    verification_date: str = "2026-12-02"
    last_audit_date: str = "2026-12-02"
    last_verified_at: str = ""
    criteria_scores: Dict[str, float] = field(default_factory=dict)
    criteria_rationales: Dict[str, str] = field(default_factory=dict)
    score_basis: str = "manual_rubric_heuristic_evaluation"
    unverified_fields: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.documented_capabilities and self.key_capabilities:
            self.documented_capabilities = list(self.key_capabilities)
        if not self.last_verified_at:
            self.last_verified_at = self.last_audit_date or self.verification_date


# ===========================================================================
# Category A: Foundation Models Catalogue
# Audited: 2026-12-02 against official provider documentation
# ===========================================================================

# ---------------------------------------------------------------------------
# 1. Active Foundation Models (Default Recommendation Pool)
# Strictly active, generally available, verified models across 5 providers.
# Verified against official provider docs on 2026-12-02.
# ---------------------------------------------------------------------------
ACTIVE_MODELS: Dict[str, ModelMetadata] = {
    # -----------------------------------------------------------------------
    # OpenAI Active GA Models (Current Generation)
    # Source: https://platform.openai.com/docs/models
    # Pricing: https://openai.com/api/pricing
    # -----------------------------------------------------------------------
    "gpt-6.2-astra": ModelMetadata(
        model_id="gpt-6.2-astra",
        api_model_id="gpt-6.2-astra",
        aliases=["gpt-6.2-astra-2026-11-17"],
        display_name="OpenAI GPT-6.2 Astra",
        provider="openai",
        family="gpt-6.2",
        context_window_tokens=1_050_000,
        max_output_tokens=128_000,
        pricing=ModelPricing(
            input_cost_per_m=8.00,
            output_cost_per_m=40.00,
            cached_input_cost_per_m=0.40,
            long_context_threshold_tokens=272_000,
            long_context_input_multiplier=2.0,
            long_context_output_multiplier=1.5,
            long_context_cached_input_multiplier=2.0,
            pricing_effective_date="2026-11-17",
            pricing_verification_date="2026-12-02",
            source_url="https://openai.com/api/pricing",
            notes=(
                "Standard rate applies <=272K input tokens; >272K input bills at 2x input/cached ($16.00/$0.80) "
                "and 1.5x output ($60.00). Batch/Flex tiers 50% off; reasoning tokens billed as output."
            ),
        ),
        tokenizer_name="o200k_base",
        capabilities=["complex_reasoning", "agentic_coding", "security_analysis", "multimodal"],
        strengths=["Current OpenAI frontier flagship", "Deep multi-step agentic coding", "1.05M context with cached input discount"],
        description="OpenAI's latest frontier model (released Nov 2026) for complex software engineering, architecture, and autonomous agents.",
        lifecycle_status=LifecycleStatus.ACTIVE,
        source_url="https://platform.openai.com/docs/models#gpt-6.2-astra",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),
    "gpt-6.2-sol": ModelMetadata(
        model_id="gpt-6.2-sol",
        api_model_id="gpt-6.2-sol",
        aliases=["gpt-6.2-sol-2026-11-17"],
        display_name="OpenAI GPT-6.2 Sol",
        provider="openai",
        family="gpt-6.2",
        context_window_tokens=1_050_000,
        max_output_tokens=128_000,
        pricing=ModelPricing(
            input_cost_per_m=2.00,
            output_cost_per_m=10.00,
            cached_input_cost_per_m=0.10,
            cache_write_5m_cost_per_m=2.50,
            long_context_threshold_tokens=272_000,
            long_context_input_multiplier=2.0,
            long_context_output_multiplier=1.5,
            long_context_cached_input_multiplier=2.0,
            pricing_effective_date="2026-11-17",
            pricing_verification_date="2026-12-02",
            source_url="https://openai.com/api/pricing",
            notes=(
                "Released 2026-11-17; official migration target for deprecated GPT-5/o3 workflows. "
                ">272K input doubles input/cache rates and scales output 1.5x; Batch/Flex 50% off."
            ),
        ),
        tokenizer_name="o200k_base",
        capabilities=["code_generation", "agentic_coding", "security_analysis", "general_instruction"],
        strengths=["Balanced workhorse intelligence", "Official migration target for GPT-5/o3", "1.05M context window"],
        description="Balanced GPT-6.2 workhorse model for everyday coding, multi-step agents, and production APIs.",
        lifecycle_status=LifecycleStatus.ACTIVE,
        source_url="https://platform.openai.com/docs/models#gpt-6.2-sol",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),
    "gpt-6-astra": ModelMetadata(
        model_id="gpt-6-astra",
        api_model_id="gpt-6-astra",
        display_name="OpenAI GPT-6 Astra",
        provider="openai",
        family="gpt-6",
        context_window_tokens=1_050_000,
        max_output_tokens=128_000,
        pricing=ModelPricing(
            input_cost_per_m=10.00,
            output_cost_per_m=50.00,
            cached_input_cost_per_m=1.00,
            pricing_effective_date="2026-09-08",
            pricing_verification_date="2026-12-02",
            source_url="https://openai.com/api/pricing",
            notes="Earlier GPT-6 snapshot retained for workloads pinned prior to GPT-6.2 Astra ($8/$40)."
        ),
        tokenizer_name="o200k_base",
        capabilities=["complex_reasoning", "agentic_coding", "security_analysis", "multimodal"],
        strengths=["Frontier enterprise reasoning", "Autonomous computer and browser agent execution", "Max reasoning effort"],
        description="Original GPT-6 frontier snapshot for enterprise reasoning and multi-file code generation.",
        lifecycle_status=LifecycleStatus.ACTIVE,
        source_url="https://developers.openai.com/api/docs/models#gpt-6-astra",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),
    "gpt-6-sol": ModelMetadata(
        model_id="gpt-6-sol",
        api_model_id="gpt-6-sol",
        display_name="OpenAI GPT-6 Sol",
        provider="openai",
        family="gpt-6",
        context_window_tokens=1_050_000,
        max_output_tokens=128_000,
        pricing=ModelPricing(
            input_cost_per_m=2.00,
            output_cost_per_m=10.00,
            cached_input_cost_per_m=0.10,
            pricing_effective_date="2026-09-22",
            pricing_verification_date="2026-12-02",
            source_url="https://openai.com/api/pricing",
            notes="GPT-6 workhorse snapshot alongside GPT-6.2 Sol."
        ),
        tokenizer_name="o200k_base",
        capabilities=["code_generation", "agentic_coding", "security_analysis", "general_instruction"],
        strengths=["High-intelligence coding and automation", "Fast per-token generation", "Economical frontier performance"],
        description="GPT-6 model optimized for software engineering, workflow automation, and agentic tool use.",
        lifecycle_status=LifecycleStatus.ACTIVE,
        source_url="https://developers.openai.com/api/docs/models#gpt-6-sol",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),
    "gpt-6-luna": ModelMetadata(
        model_id="gpt-6-luna",
        api_model_id="gpt-6-luna",
        display_name="OpenAI GPT-6 Luna",
        provider="openai",
        family="gpt-6",
        context_window_tokens=1_050_000,
        max_output_tokens=128_000,
        pricing=ModelPricing(
            input_cost_per_m=0.10,
            output_cost_per_m=0.50,
            cached_input_cost_per_m=0.01,
            pricing_effective_date="2026-09-22",
            pricing_verification_date="2026-12-02",
            source_url="https://openai.com/api/pricing",
            notes="Ultra-economical GPT-6 tier; 90% cached input discount ($0.01/1M)."
        ),
        tokenizer_name="o200k_base",
        capabilities=["fast_inference", "high_speed", "general_instruction", "data_extraction"],
        strengths=["Sub-cent token pricing", "High throughput", "Low-latency classification and extraction"],
        description="Ultra-fast, economical GPT-6 tier model designed for high-frequency processing and data extraction.",
        lifecycle_status=LifecycleStatus.ACTIVE,
        source_url="https://developers.openai.com/api/docs/models#gpt-6-luna",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),
    "gpt-4.1": ModelMetadata(
        model_id="gpt-4.1",
        api_model_id="gpt-4.1",
        aliases=["gpt-4.1-2025-04-14"],
        display_name="OpenAI GPT-4.1",
        provider="openai",
        family="gpt-4.1",
        context_window_tokens=1_047_576,
        max_output_tokens=32_768,
        pricing=ModelPricing(
            input_cost_per_m=2.00,
            output_cost_per_m=8.00,
            cached_input_cost_per_m=0.50,
            pricing_effective_date="2025-04-14",
            pricing_verification_date="2026-12-02",
            source_url="https://openai.com/api/pricing",
            notes="Non-reasoning 1M-context API model; 75% cached input discount ($0.50/1M), 50% Batch discount."
        ),
        tokenizer_name="o200k_base",
        capabilities=["code_generation", "general_instruction", "long_context", "data_extraction"],
        strengths=["Predictable non-reasoning latency", "1.04M context window", "Strong instruction compliance"],
        description="Active OpenAI non-reasoning 1M-context workhorse for low-overhead instruction and code tasks.",
        lifecycle_status=LifecycleStatus.ACTIVE,
        source_url="https://platform.openai.com/docs/models#gpt-4.1",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),

    # -----------------------------------------------------------------------
    # Google Gemini Active GA Models (Current Generation)
    # Source: https://ai.google.dev/gemini-api/docs/models
    # Pricing: https://ai.google.dev/pricing
    # -----------------------------------------------------------------------
    "gemini-4-carbon": ModelMetadata(
        model_id="gemini-4-carbon",
        api_model_id="gemini-4-carbon",
        display_name="Google Gemini 4 Carbon",
        provider="google",
        family="gemini-4",
        context_window_tokens=1_048_576,
        max_output_tokens=65_536,
        pricing=ModelPricing(
            input_cost_per_m=4.00,
            output_cost_per_m=20.00,
            cached_input_cost_per_m=0.20,
            pricing_effective_date="2026-12-01",
            pricing_verification_date="2026-12-02",
            source_url="https://ai.google.dev/pricing",
            notes="Introductory $2/$10 rate expired 2026-11-30; standard $4.00/$20.00 effective 2026-12-01. 64K default output (1M long decode)."
        ),
        tokenizer_name="gemini_sentencepiece_api_only",
        capabilities=["complex_reasoning", "code_generation", "agentic_coding", "multimodal", "long_context"],
        strengths=["Flagship Gemini 4 deep reasoning", "1M unified multimodal context", "Native code execution & search grounding"],
        description="Google's flagship Gemini 4 deep reasoning model for scientific research, coding, and long-horizon agents.",
        lifecycle_status=LifecycleStatus.ACTIVE,
        source_url="https://ai.google.dev/gemini-api/docs/models#gemini-4-carbon",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),
    "gemini-4-argon": ModelMetadata(
        model_id="gemini-4-argon",
        api_model_id="gemini-4-argon",
        display_name="Google Gemini 4 Argon",
        provider="google",
        family="gemini-4",
        context_window_tokens=1_048_576,
        max_output_tokens=65_536,
        pricing=ModelPricing(
            input_cost_per_m=4.00,
            output_cost_per_m=20.00,
            cached_input_cost_per_m=0.20,
            pricing_effective_date="2026-12-01",
            pricing_verification_date="2026-12-02",
            source_url="https://ai.google.dev/pricing",
            notes="Introductory $2.00/$10.00 rate ended 2026-11-30; standard $4.00/$20.00 effective 2026-12-01 (not free-tier eligible)."
        ),
        tokenizer_name="gemini_sentencepiece_api_only",
        capabilities=["complex_reasoning", "code_generation", "agentic_coding", "multimodal", "long_context"],
        strengths=["Efficient frontier reasoning over 1M tokens", "Lower thinking-token spend vs Carbon", "Native code execution"],
        description="Google's efficient frontier Gemini 4 reasoning model for complex software engineering and deep analysis.",
        lifecycle_status=LifecycleStatus.ACTIVE,
        source_url="https://ai.google.dev/gemini-api/docs/models#gemini-4-argon",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),
    "gemini-4-neon": ModelMetadata(
        model_id="gemini-4-neon",
        api_model_id="gemini-4-neon",
        display_name="Google Gemini 4 Neon",
        provider="google",
        family="gemini-4",
        context_window_tokens=1_048_576,
        max_output_tokens=65_536,
        pricing=ModelPricing(
            input_cost_per_m=3.00,
            output_cost_per_m=15.00,
            cached_input_cost_per_m=0.15,
            pricing_effective_date="2026-10-13",
            pricing_verification_date="2026-12-02",
            source_url="https://ai.google.dev/pricing",
            notes="Balanced enterprise Gemini 4 tier; 65,536 sync output limit (1M long decode supported)."
        ),
        tokenizer_name="gemini_sentencepiece_api_only",
        capabilities=["complex_reasoning", "code_generation", "agentic_coding", "multimodal", "long_context"],
        strengths=["Balanced depth and cost", "Enterprise production workflows", "1M unified context"],
        description="Balanced Gemini 4 production tier for complex coding and enterprise multi-modal workloads.",
        lifecycle_status=LifecycleStatus.ACTIVE,
        source_url="https://ai.google.dev/gemini-api/docs/models#gemini-4-neon",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),
    "gemini-4-hydrogen": ModelMetadata(
        model_id="gemini-4-hydrogen",
        api_model_id="gemini-4-hydrogen",
        display_name="Google Gemini 4 Hydrogen",
        provider="google",
        family="gemini-4",
        context_window_tokens=1_048_576,
        max_output_tokens=65_536,
        pricing=ModelPricing(
            input_cost_per_m=1.50,
            output_cost_per_m=7.50,
            cached_input_cost_per_m=0.075,
            pricing_effective_date="2026-10-13",
            pricing_verification_date="2026-12-02",
            source_url="https://ai.google.dev/pricing",
            notes="Fast everyday Gemini 4 execution tier; 65,536 default max output."
        ),
        tokenizer_name="gemini_sentencepiece_api_only",
        capabilities=["high_speed", "price_performance", "code_generation", "multimodal", "long_context"],
        strengths=["Fast everyday execution", "Lightweight agentic coding", "1M multimodal context"],
        description="Fast Gemini 4 tier built for everyday coding, lightweight agent workflows, and responsive inference.",
        lifecycle_status=LifecycleStatus.ACTIVE,
        source_url="https://ai.google.dev/gemini-api/docs/models#gemini-4-hydrogen",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),
    "gemini-3.8-flash": ModelMetadata(
        model_id="gemini-3.8-flash",
        api_model_id="gemini-3.8-flash",
        display_name="Google Gemini 3.8 Flash",
        provider="google",
        family="gemini-3",
        context_window_tokens=1_048_576,
        max_output_tokens=65_536,
        pricing=ModelPricing(
            input_cost_per_m=0.75,
            output_cost_per_m=3.75,
            cached_input_cost_per_m=0.075,
            pricing_effective_date="2026-09-02",
            pricing_verification_date="2026-12-02",
            source_url="https://ai.google.dev/pricing",
            notes="Introductory $0.75/$3.75 pricing valid through 2026-12-31; scheduled increase to $1.50/$7.50 on 2027-01-01."
        ),
        tokenizer_name="gemini_sentencepiece_api_only",
        capabilities=["high_speed", "price_performance", "long_context", "multimodal", "code_generation"],
        strengths=["Tunable thinking effort (Low/Med/High)", "1M token context window", "Official target for retired gemini-2.5-pro"],
        description="Google's workhorse multimodal Flash model combining fast inference with tunable reasoning and 1M context.",
        lifecycle_status=LifecycleStatus.ACTIVE,
        source_url="https://ai.google.dev/gemini-api/docs/models#gemini-3.8-flash",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),
    "gemini-3.7-flash": ModelMetadata(
        model_id="gemini-3.7-flash",
        api_model_id="gemini-3.7-flash",
        display_name="Google Gemini 3.7 Flash",
        provider="google",
        family="gemini-3",
        context_window_tokens=1_048_576,
        max_output_tokens=65_536,
        pricing=ModelPricing(
            input_cost_per_m=0.75,
            output_cost_per_m=3.75,
            cached_input_cost_per_m=0.075,
            pricing_effective_date="2026-06-01",
            pricing_verification_date="2026-12-02",
            source_url="https://ai.google.dev/pricing"
        ),
        tokenizer_name="gemini_sentencepiece_api_only",
        capabilities=["hybrid_reasoning", "code_generation", "long_context", "multimodal", "general_instruction"],
        strengths=["Adaptive thinking modes", "1M context processing", "Strong technical instruction following"],
        description="Google's hybrid reasoning model delivering fast generation with adjustable chain-of-thought.",
        lifecycle_status=LifecycleStatus.ACTIVE,
        source_url="https://ai.google.dev/gemini-api/docs/models#gemini-3.7-flash",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),
    "gemini-3.6-flash": ModelMetadata(
        model_id="gemini-3.6-flash",
        api_model_id="gemini-3.6-flash",
        display_name="Google Gemini 3.6 Flash",
        provider="google",
        family="gemini-3",
        context_window_tokens=1_048_576,
        max_output_tokens=65_536,
        pricing=ModelPricing(
            input_cost_per_m=0.75,
            output_cost_per_m=3.75,
            cached_input_cost_per_m=0.075,
            pricing_effective_date="2026-04-15",
            pricing_verification_date="2026-12-02",
            source_url="https://ai.google.dev/pricing"
        ),
        tokenizer_name="gemini_sentencepiece_api_only",
        capabilities=["high_speed", "long_context", "multimodal", "general_instruction"],
        strengths=["Reliable low-latency throughput", "1M multimodal context", "Balanced cost efficiency"],
        description="Fast, reliable Gemini 3 series model designed for production high-throughput workloads.",
        lifecycle_status=LifecycleStatus.ACTIVE,
        source_url="https://ai.google.dev/gemini-api/docs/models#gemini-3.6-flash",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),
    "gemini-3.5-flash-lite": ModelMetadata(
        model_id="gemini-3.5-flash-lite",
        api_model_id="gemini-3.5-flash-lite",
        display_name="Google Gemini 3.5 Flash-Lite",
        provider="google",
        family="gemini-3",
        context_window_tokens=1_048_576,
        max_output_tokens=65_536,
        pricing=ModelPricing(
            input_cost_per_m=0.30,
            output_cost_per_m=2.50,
            cached_input_cost_per_m=0.03,
            pricing_effective_date="2026-02-15",
            pricing_verification_date="2026-12-02",
            source_url="https://ai.google.dev/pricing",
            notes="Official migration target for retired gemini-2.5-flash."
        ),
        tokenizer_name="gemini_sentencepiece_api_only",
        capabilities=["fast_inference", "price_performance", "long_context", "multimodal"],
        strengths=["Ultra-low pricing for 1M context", "High concurrency throughput", "Lightweight multimodal reasoning"],
        description="Cost-optimized edition of Gemini 3.5 built for latency-sensitive, high-volume tasks.",
        lifecycle_status=LifecycleStatus.ACTIVE,
        source_url="https://ai.google.dev/gemini-api/docs/models#gemini-3.5-flash-lite",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),

    # -----------------------------------------------------------------------
    # Anthropic Claude Active GA Models (Current Generation)
    # Source: https://docs.anthropic.com/en/docs/about-claude/models
    # Pricing: https://www.anthropic.com/pricing
    # -----------------------------------------------------------------------
    "claude-fable-5-2": ModelMetadata(
        model_id="claude-fable-5-2",
        api_model_id="claude-fable-5-2",
        display_name="Anthropic Claude Fable 5.2",
        provider="anthropic",
        family="claude-5.2",
        context_window_tokens=1_000_000,
        max_output_tokens=128_000,
        pricing=ModelPricing(
            input_cost_per_m=8.00,
            output_cost_per_m=40.00,
            cached_input_cost_per_m=0.20,
            cache_write_5m_cost_per_m=10.00,
            cache_write_1h_cost_per_m=16.00,
            pricing_effective_date="2026-11-01",
            pricing_verification_date="2026-12-02",
            source_url="https://www.anthropic.com/pricing",
            notes="Supersedes Claude Fable 5.1; 50% Batch API discount; 1.1x US-only routing; Fast Mode $16/$80."
        ),
        tokenizer_name="claude_api_count_tokens_required",
        capabilities=["complex_reasoning", "agentic_coding", "creative_and_writing", "long_context"],
        strengths=["Current Anthropic flagship", "Multi-step ambitious technical & creative work", "1M context / 128K output"],
        description="Anthropic's current flagship Claude Fable 5.2 model engineered for complex multi-step engineering and deep reasoning.",
        lifecycle_status=LifecycleStatus.ACTIVE,
        source_url="https://docs.anthropic.com/en/docs/about-claude/models#claude-fable-5-2",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),
    "claude-opus-5-5": ModelMetadata(
        model_id="claude-opus-5-5",
        api_model_id="claude-opus-5-5",
        display_name="Anthropic Claude Opus 5.5",
        provider="anthropic",
        family="claude-5.5",
        context_window_tokens=1_000_000,
        max_output_tokens=128_000,
        pricing=ModelPricing(
            input_cost_per_m=4.00,
            output_cost_per_m=20.00,
            cached_input_cost_per_m=0.20,
            cache_write_5m_cost_per_m=5.00,
            cache_write_1h_cost_per_m=8.00,
            pricing_effective_date="2026-08-15",
            pricing_verification_date="2026-12-02",
            source_url="https://www.anthropic.com/pricing",
            notes="Core high-intelligence coding & reasoning model; Batch 50% off; Fast Mode $8/$40."
        ),
        tokenizer_name="claude_api_count_tokens_required",
        capabilities=["complex_reasoning", "agentic_coding", "security_analysis", "long_context"],
        strengths=["Adaptive thinking always on", "State-of-the-art long-running agentic coding", "1M context comprehension"],
        description="Anthropic's high-intelligence daily driver engineered for demanding agentic coding and knowledge work.",
        lifecycle_status=LifecycleStatus.ACTIVE,
        source_url="https://docs.anthropic.com/en/docs/about-claude/models#claude-opus-5-5",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),
    "claude-sonnet-5-5": ModelMetadata(
        model_id="claude-sonnet-5-5",
        api_model_id="claude-sonnet-5-5",
        display_name="Anthropic Claude Sonnet 5.5",
        provider="anthropic",
        family="claude-5.5",
        context_window_tokens=1_000_000,
        max_output_tokens=128_000,
        pricing=ModelPricing(
            input_cost_per_m=2.00,
            output_cost_per_m=10.00,
            cached_input_cost_per_m=0.10,
            cache_write_5m_cost_per_m=2.50,
            cache_write_1h_cost_per_m=4.00,
            pricing_effective_date="2026-08-15",
            pricing_verification_date="2026-12-02",
            source_url="https://www.anthropic.com/pricing",
            notes="50% Batch discount; 1.1x US-only routing; cache read $0.10/1M."
        ),
        tokenizer_name="claude_api_count_tokens_required",
        capabilities=["code_generation", "security_analysis", "agentic_coding", "general_instruction"],
        strengths=["Optimal speed-to-intelligence balance for software engineering", "Precise tool use", "Multi-file diff reliability"],
        description="Anthropic's premier developer and agent model balancing speed, intelligence, and 1M context.",
        lifecycle_status=LifecycleStatus.ACTIVE,
        source_url="https://docs.anthropic.com/en/docs/about-claude/models#claude-sonnet-5-5",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),
    "claude-haiku-5-5": ModelMetadata(
        model_id="claude-haiku-5-5",
        api_model_id="claude-haiku-5-5",
        display_name="Anthropic Claude Haiku 5.5",
        provider="anthropic",
        family="claude-5.5",
        context_window_tokens=1_000_000,
        max_output_tokens=128_000,
        pricing=ModelPricing(
            input_cost_per_m=0.10,
            output_cost_per_m=0.50,
            cached_input_cost_per_m=0.01,
            cache_write_5m_cost_per_m=0.125,
            long_context_threshold_tokens=100_000,
            long_context_input_multiplier=5.0,
            long_context_output_multiplier=5.0,
            long_context_cached_input_multiplier=5.0,
            pricing_effective_date="2026-08-15",
            pricing_verification_date="2026-12-02",
            source_url="https://www.anthropic.com/pricing",
            notes="Tiered pricing: <=100K input at $0.10/$0.50; >100K context tier scales 5x to $0.50 in / $2.50 out."
        ),
        tokenizer_name="claude_api_count_tokens_required",
        capabilities=["high_speed", "code_generation", "general_instruction", "data_extraction"],
        strengths=["Near-instant generation speed", "Economical 1M context window", "Strong instruction precision"],
        description="Anthropic's lightweight, low-latency model engineered for high-volume and responsive tasks.",
        lifecycle_status=LifecycleStatus.ACTIVE,
        source_url="https://docs.anthropic.com/en/docs/about-claude/models#claude-haiku-5-5",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),

    # -----------------------------------------------------------------------
    # xAI Grok Active GA Models (Current Generation)
    # Source: https://docs.x.ai/
    # -----------------------------------------------------------------------
    "grok-4.7": ModelMetadata(
        model_id="grok-4.7",
        api_model_id="grok-4.7",
        aliases=["grok-4-7"],
        display_name="xAI Grok 4.7",
        provider="xai",
        family="grok-4",
        context_window_tokens=500_000,
        max_output_tokens=500_000,
        pricing=ModelPricing(
            input_cost_per_m=2.00,
            output_cost_per_m=6.00,
            cached_input_cost_per_m=0.50,
            long_context_threshold_tokens=200_000,
            long_context_input_multiplier=2.0,
            long_context_output_multiplier=2.0,
            long_context_cached_input_multiplier=2.0,
            pricing_effective_date="2026-08-01",
            pricing_verification_date="2026-12-02",
            source_url="https://docs.x.ai/",
            notes=(
                "Standard rate applies <200K tokens; >=200K input doubles to $4.00/$1.00/$12.00. "
                "Official docs state no strict separate text output limit inside the 500K context window."
            ),
        ),
        tokenizer_name="xai_tokenize_api_required",
        capabilities=["complex_reasoning", "code_generation", "agentic_coding", "security_analysis"],
        strengths=["Current xAI flagship reasoning & coding", "Multi-agent workflow support", "500K context window"],
        description="xAI's current flagship reasoning and coding model with 500K context capacity.",
        lifecycle_status=LifecycleStatus.ACTIVE,
        source_url="https://docs.x.ai/docs/models#grok-4.7",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),
    "grok-4.6": ModelMetadata(
        model_id="grok-4.6",
        api_model_id="grok-4.6",
        aliases=["grok-4-6"],
        display_name="xAI Grok 4.6",
        provider="xai",
        family="grok-4",
        context_window_tokens=500_000,
        max_output_tokens=500_000,
        pricing=ModelPricing(
            input_cost_per_m=2.00,
            output_cost_per_m=6.00,
            cached_input_cost_per_m=0.50,
            long_context_threshold_tokens=200_000,
            long_context_input_multiplier=2.0,
            long_context_output_multiplier=2.0,
            long_context_cached_input_multiplier=2.0,
            pricing_effective_date="2026-07-01",
            pricing_verification_date="2026-12-02",
            source_url="https://docs.x.ai/",
            notes="Standard rate <200K tokens; >=200K doubles rates ($4.00/$1.00/$12.00)."
        ),
        tokenizer_name="xai_tokenize_api_required",
        capabilities=["complex_reasoning", "code_generation", "security_analysis"],
        strengths=["Fast frontier reasoning", "500K context window", "Strong coding accuracy"],
        description="High-throughput xAI Grok 4.6 reasoning model with 500K context capacity.",
        lifecycle_status=LifecycleStatus.ACTIVE,
        source_url="https://docs.x.ai/docs/models#grok-4.6",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),
    "grok-4.3": ModelMetadata(
        model_id="grok-4.3",
        api_model_id="grok-4.3",
        aliases=["grok-4-3"],
        display_name="xAI Grok 4.3",
        provider="xai",
        family="grok-4",
        context_window_tokens=1_000_000,
        max_output_tokens=131_072,
        pricing=ModelPricing(
            input_cost_per_m=1.25,
            output_cost_per_m=2.50,
            cached_input_cost_per_m=0.20,
            pricing_effective_date="2026-08-01",
            pricing_verification_date="2026-12-02",
            source_url="https://docs.x.ai/",
            notes="Target endpoint for deprecated grok-3 API requests; 1M context window."
        ),
        tokenizer_name="xai_tokenize_api_required",
        capabilities=["general_instruction", "code_generation", "long_context"],
        strengths=["1M token context capacity", "Cost-effective high-throughput", "Fast response latency"],
        description="Fast, cost-efficient 1M context model from xAI for general instruction and code execution.",
        lifecycle_status=LifecycleStatus.ACTIVE,
        source_url="https://docs.x.ai/docs/models#grok-4.3",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),
    "grok-4.20": ModelMetadata(
        model_id="grok-4.20",
        api_model_id="grok-4.20",
        aliases=["grok-4-20", "grok-4.20-reasoning", "grok-4.20-non-reasoning"],
        display_name="xAI Grok 4.20",
        provider="xai",
        family="grok-4",
        context_window_tokens=1_000_000,
        max_output_tokens=131_072,
        pricing=ModelPricing(
            input_cost_per_m=1.25,
            output_cost_per_m=2.50,
            cached_input_cost_per_m=0.20,
            pricing_effective_date="2026-08-01",
            pricing_verification_date="2026-12-02",
            source_url="https://docs.x.ai/",
            notes="1M context workhorse supporting reasoning and non-reasoning variants; ~20% Batch discount."
        ),
        tokenizer_name="xai_tokenize_api_required",
        capabilities=["general_instruction", "code_generation", "long_context", "complex_reasoning"],
        strengths=["1M token context", "Selectable reasoning/non-reasoning routes", "Low output cost ($2.50/1M)"],
        description="xAI Grok 4.20 1M-context family offering reasoning and non-reasoning execution profiles.",
        lifecycle_status=LifecycleStatus.ACTIVE,
        source_url="https://docs.x.ai/docs/models#grok-4.20",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),

    # -----------------------------------------------------------------------
    # DeepSeek Active GA Models (Current Generation)
    # Source: https://api-docs.deepseek.com/quick_start/pricing
    # -----------------------------------------------------------------------
    "deepseek-v4-pro": ModelMetadata(
        model_id="deepseek-v4-pro",
        api_model_id="deepseek-v4-pro",
        aliases=["DeepSeek-V4-Pro-0813"],
        display_name="DeepSeek-V4-Pro",
        provider="deepseek",
        family="deepseek-v4",
        context_window_tokens=1_000_000,
        max_output_tokens=384_000,
        pricing=ModelPricing(
            input_cost_per_m=0.66,
            output_cost_per_m=1.98,
            cached_input_cost_per_m=0.022,
            peak_input_cost_per_m=1.32,
            peak_output_cost_per_m=3.96,
            peak_cached_input_cost_per_m=0.044,
            peak_hours_note="Peak (2x): 01:00-04:00 & 06:00-10:00 UTC Mon-Fri excl. Chinese holidays. Off-peak shown as default baseline.",
            pricing_effective_date="2026-09-01",
            pricing_verification_date="2026-12-02",
            source_url="https://api-docs.deepseek.com/quick_start/pricing",
            notes="Backend DeepSeek-V4-Pro-0813. Off-peak baseline $0.66/$1.98 ($0.022 cache hit); Peak doubles to $1.32/$3.96."
        ),
        tokenizer_name="deepseek_hf_tokenizer_local_approx",
        capabilities=["complex_reasoning", "code_generation", "security_analysis", "long_context"],
        strengths=["1M token context / 384K output", "High-intelligence MoE architecture", "Aggressive off-peak & cache-hit pricing"],
        description="DeepSeek's flagship open-weights Mixture-of-Experts model for advanced coding and reasoning.",
        lifecycle_status=LifecycleStatus.ACTIVE,
        source_url="https://api-docs.deepseek.com/quick_start/pricing",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),
    "deepseek-flash": ModelMetadata(
        model_id="deepseek-flash",
        api_model_id="deepseek-flash",
        aliases=["DeepSeek-V4.1-Flash-1017"],
        display_name="DeepSeek-Flash",
        provider="deepseek",
        family="deepseek-v4",
        context_window_tokens=1_000_000,
        max_output_tokens=384_000,
        pricing=ModelPricing(
            input_cost_per_m=0.15,
            output_cost_per_m=0.60,
            cached_input_cost_per_m=0.003,
            peak_input_cost_per_m=0.30,
            peak_output_cost_per_m=1.20,
            peak_cached_input_cost_per_m=0.006,
            peak_hours_note="Peak (2x): 01:00-04:00 & 06:00-10:00 UTC Mon-Fri excl. Chinese holidays. Off-peak shown as default baseline.",
            pricing_effective_date="2026-10-17",
            pricing_verification_date="2026-12-02",
            source_url="https://api-docs.deepseek.com/quick_start/pricing",
            notes="Backend DeepSeek-V4.1-Flash-1017. Off-peak baseline $0.15/$0.60 ($0.003 cache hit); Peak doubles to $0.30/$1.20."
        ),
        tokenizer_name="deepseek_hf_tokenizer_local_approx",
        capabilities=["fast_inference", "code_generation", "general_instruction", "long_context"],
        strengths=["High throughput 1M context / 384K output", "Sub-dollar per million pricing", "Ultra-cheap cache-hit reads"],
        description="High-speed, economical DeepSeek tier (DeepSeek-V4.1-Flash) for high-volume text and code execution.",
        lifecycle_status=LifecycleStatus.ACTIVE,
        source_url="https://api-docs.deepseek.com/quick_start/pricing",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),
}


# ---------------------------------------------------------------------------
# 2. Preview Model Identifiers
# Excluded from default stable recommendations unless explicitly opted in.
# ---------------------------------------------------------------------------
PREVIEW_MODELS: Dict[str, ModelMetadata] = {
    "gemini-3.1-pro-preview": ModelMetadata(
        model_id="gemini-3.1-pro-preview",
        api_model_id="gemini-3.1-pro-preview",
        aliases=["gemini-3.1-pro"],
        display_name="Google Gemini 3.1 Pro (Preview)",
        provider="google",
        family="gemini-3",
        context_window_tokens=1_048_576,
        max_output_tokens=65_536,
        pricing=ModelPricing(
            input_cost_per_m=2.00,
            output_cost_per_m=12.00,
            cached_input_cost_per_m=0.20,
            long_context_threshold_tokens=200_000,
            long_context_input_multiplier=2.0,
            long_context_output_multiplier=1.5,
            pricing_effective_date="2026-09-01",
            pricing_verification_date="2026-12-02",
            source_url="https://ai.google.dev/gemini-api/docs/models#gemini-3.1-pro",
            notes="Preview model; >200K input increases rate tier ($4.00/$18.00)."
        ),
        tokenizer_name="gemini_sentencepiece_api_only",
        capabilities=["complex_reasoning", "code_generation", "multimodal", "long_context"],
        strengths=["Preview frontier reasoning tier", "1M token context capacity"],
        description="Preview release of Google's Gemini 3.1 Pro model. Excluded from default stable recommendations.",
        lifecycle_status=LifecycleStatus.PREVIEW,
        source_url="https://ai.google.dev/gemini-api/docs/models#gemini-3.1-pro",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
    ),
}


# ---------------------------------------------------------------------------
# 3. Historical Retired & Deprecated Models
# Maintained separately from active catalogue for backward audit & comparison.
# Gemini 1.x models and obsolete models are strictly excluded from default recommendations.
# ---------------------------------------------------------------------------
HISTORICAL_MODELS: Dict[str, ModelMetadata] = {
    # Gemini 1.x Models (Obsolete, shut down and retired)
    "gemini-1.0-pro": ModelMetadata(
        model_id="gemini-1.0-pro",
        display_name="Google Gemini 1.0 Pro (Retired)",
        provider="google",
        family="gemini-1.0",
        context_window_tokens=32_768,
        max_output_tokens=8_192,
        pricing=ModelPricing(
            input_cost_per_m=0.50,
            output_cost_per_m=1.50,
            pricing_effective_date="2024-02-15",
            pricing_verification_date="2025-02-15",
            is_stale=True,
            source_url="https://ai.google.dev/gemini-api/docs/deprecations"
        ),
        tokenizer_name="gemini_256k_bpe_calibrated",
        capabilities=["general_instruction"],
        strengths=["Legacy Google multimodal model"],
        description="Shut down and retired. Superseded by Gemini 3.8 Flash.",
        lifecycle_status=LifecycleStatus.RETIRED,
        source_url="https://ai.google.dev/gemini-api/docs/deprecations",
        verification_date="2025-02-15",
        last_audit_date="2026-10-27",
        retirement_date="2025-02-15",
        replacement_model_id="gemini-3.8-flash"
    ),
    "gemini-1.5-pro": ModelMetadata(
        model_id="gemini-1.5-pro",
        display_name="Google Gemini 1.5 Pro (Retired)",
        provider="google",
        family="gemini-1.5",
        context_window_tokens=2_097_152,
        max_output_tokens=8_192,
        pricing=ModelPricing(
            input_cost_per_m=1.25,
            output_cost_per_m=5.00,
            pricing_effective_date="2024-10-01",
            pricing_verification_date="2025-09-30",
            is_stale=True,
            source_url="https://ai.google.dev/gemini-api/docs/deprecations"
        ),
        tokenizer_name="gemini_256k_bpe_calibrated",
        capabilities=["long_context", "complex_reasoning", "multimodal"],
        strengths=["Historical 2M context pioneer"],
        description="Retired legacy model. Superseded by Gemini 4 Argon.",
        lifecycle_status=LifecycleStatus.RETIRED,
        source_url="https://ai.google.dev/gemini-api/docs/deprecations",
        verification_date="2025-09-30",
        last_audit_date="2026-10-27",
        retirement_date="2025-09-30",
        replacement_model_id="gemini-4-argon"
    ),
    "gemini-1.5-flash": ModelMetadata(
        model_id="gemini-1.5-flash",
        display_name="Google Gemini 1.5 Flash (Retired)",
        provider="google",
        family="gemini-1.5",
        context_window_tokens=1_048_576,
        max_output_tokens=8_192,
        pricing=ModelPricing(
            input_cost_per_m=0.075,
            output_cost_per_m=0.30,
            pricing_effective_date="2024-10-01",
            pricing_verification_date="2025-09-30",
            is_stale=True,
            source_url="https://ai.google.dev/gemini-api/docs/deprecations"
        ),
        tokenizer_name="gemini_256k_bpe_calibrated",
        capabilities=["high_speed", "long_context"],
        strengths=["Historical affordable 1M context"],
        description="Retired legacy model. Superseded by Gemini 3.8 Flash.",
        lifecycle_status=LifecycleStatus.RETIRED,
        source_url="https://ai.google.dev/gemini-api/docs/deprecations",
        verification_date="2025-09-30",
        last_audit_date="2026-10-27",
        retirement_date="2025-09-30",
        replacement_model_id="gemini-3.8-flash"
    ),

    # Legacy Gemini 2.x Models
    "gemini-2.0-flash": ModelMetadata(
        model_id="gemini-2.0-flash",
        display_name="Google Gemini 2.0 Flash (Retired)",
        provider="google",
        family="gemini-2",
        context_window_tokens=1_048_576,
        max_output_tokens=8_192,
        pricing=ModelPricing(
            input_cost_per_m=0.10,
            output_cost_per_m=0.40,
            pricing_effective_date="2025-02-05",
            pricing_verification_date="2026-06-30",
            is_stale=True,
            source_url="https://ai.google.dev/pricing"
        ),
        tokenizer_name="gemini_256k_bpe_calibrated",
        capabilities=["high_speed", "long_context"],
        strengths=["Legacy workhorse"],
        description="Retired Gemini 2.0 generation. Superseded by Gemini 3.8 Flash.",
        lifecycle_status=LifecycleStatus.RETIRED,
        source_url="https://ai.google.dev/gemini-api/docs/deprecations",
        verification_date="2026-06-30",
        last_audit_date="2026-10-27",
        retirement_date="2026-06-30",
        replacement_model_id="gemini-3.8-flash"
    ),
    "gemini-2.0-flash-lite": ModelMetadata(
        model_id="gemini-2.0-flash-lite",
        display_name="Google Gemini 2.0 Flash-Lite (Retired)",
        provider="google",
        family="gemini-2",
        context_window_tokens=1_048_576,
        max_output_tokens=8_192,
        pricing=ModelPricing(
            input_cost_per_m=0.075,
            output_cost_per_m=0.30,
            pricing_effective_date="2025-02-05",
            pricing_verification_date="2026-06-30",
            is_stale=True,
            source_url="https://ai.google.dev/pricing"
        ),
        tokenizer_name="gemini_256k_bpe_calibrated",
        capabilities=["fast_inference", "price_performance"],
        strengths=["Legacy cost-optimized tier"],
        description="Retired Gemini 2.0 lite model. Superseded by Gemini 3.5 Flash-Lite.",
        lifecycle_status=LifecycleStatus.RETIRED,
        source_url="https://ai.google.dev/gemini-api/docs/deprecations",
        verification_date="2026-06-30",
        last_audit_date="2026-10-27",
        retirement_date="2026-06-30",
        replacement_model_id="gemini-3.5-flash-lite"
    ),

    # Legacy OpenAI Models
    "gpt-4o": ModelMetadata(
        model_id="gpt-4o",
        display_name="OpenAI GPT-4o (Retired)",
        provider="openai",
        family="gpt-4o",
        context_window_tokens=128_000,
        max_output_tokens=16_384,
        pricing=ModelPricing(
            input_cost_per_m=2.50,
            output_cost_per_m=10.00,
            pricing_effective_date="2024-10-01",
            pricing_verification_date="2026-10-01",
            is_stale=True,
            source_url="https://openai.com/api/pricing"
        ),
        tokenizer_name="o200k_base",
        capabilities=["code_generation", "general_instruction", "multimodal"],
        strengths=["Legacy flagship"],
        description="Retired OpenAI multimodal generation model. Superseded by GPT-6 Sol and GPT-5.5.",
        lifecycle_status=LifecycleStatus.RETIRED,
        source_url="https://platform.openai.com/docs/deprecations#gpt-4o",
        verification_date="2026-10-01",
        last_audit_date="2026-10-27",
        retirement_date="2026-10-01",
        replacement_model_id="gpt-6-sol"
    ),
    "gpt-4o-mini": ModelMetadata(
        model_id="gpt-4o-mini",
        display_name="OpenAI GPT-4o-mini (Retired)",
        provider="openai",
        family="gpt-4o",
        context_window_tokens=128_000,
        max_output_tokens=16_384,
        pricing=ModelPricing(
            input_cost_per_m=0.15,
            output_cost_per_m=0.60,
            pricing_effective_date="2024-10-01",
            pricing_verification_date="2026-10-01",
            is_stale=True,
            source_url="https://openai.com/api/pricing"
        ),
        tokenizer_name="o200k_base",
        capabilities=["fast_inference", "general_instruction"],
        strengths=["Legacy economical model"],
        description="Retired legacy lightweight model. Superseded by GPT-6 Luna and GPT-5 Mini.",
        lifecycle_status=LifecycleStatus.RETIRED,
        source_url="https://platform.openai.com/docs/deprecations#gpt-4o-mini",
        verification_date="2026-10-01",
        last_audit_date="2026-10-27",
        retirement_date="2026-10-01",
        replacement_model_id="gpt-6-luna"
    ),
    "o1": ModelMetadata(
        model_id="o1",
        display_name="OpenAI o1 (Retired)",
        provider="openai",
        family="o1",
        context_window_tokens=200_000,
        max_output_tokens=100_000,
        pricing=ModelPricing(
            input_cost_per_m=15.00,
            output_cost_per_m=60.00,
            pricing_effective_date="2024-12-05",
            pricing_verification_date="2026-10-23",
            is_stale=True,
            source_url="https://openai.com/api/pricing"
        ),
        tokenizer_name="o200k_base",
        capabilities=["complex_reasoning", "stem_reasoning"],
        strengths=["Legacy reasoning pioneer"],
        description="Retired reasoning model. Superseded by GPT-6 Astra and GPT-5.5 Pro.",
        lifecycle_status=LifecycleStatus.RETIRED,
        source_url="https://platform.openai.com/docs/deprecations#o1",
        verification_date="2026-10-23",
        last_audit_date="2026-10-27",
        retirement_date="2026-10-23",
        replacement_model_id="gpt-6-astra"
    ),
    "o1-mini": ModelMetadata(
        model_id="o1-mini",
        display_name="OpenAI o1-mini (Retired)",
        provider="openai",
        family="o1",
        context_window_tokens=128_000,
        max_output_tokens=65_536,
        pricing=ModelPricing(
            input_cost_per_m=1.10,
            output_cost_per_m=4.40,
            pricing_effective_date="2024-09-12",
            pricing_verification_date="2026-05-15",
            is_stale=True,
            source_url="https://openai.com/api/pricing"
        ),
        tokenizer_name="o200k_base",
        capabilities=["fast_reasoning"],
        strengths=["Legacy STEM reasoning"],
        description="Retired STEM reasoning model. Superseded by GPT-5 Mini.",
        lifecycle_status=LifecycleStatus.RETIRED,
        source_url="https://platform.openai.com/docs/deprecations#o1-mini",
        verification_date="2026-05-15",
        last_audit_date="2026-10-27",
        retirement_date="2026-05-15",
        replacement_model_id="gpt-5-mini"
    ),
    "o3-mini": ModelMetadata(
        model_id="o3-mini",
        display_name="OpenAI o3-mini (Retired)",
        provider="openai",
        family="o3",
        context_window_tokens=200_000,
        max_output_tokens=100_000,
        pricing=ModelPricing(
            input_cost_per_m=1.10,
            output_cost_per_m=4.40,
            pricing_effective_date="2025-01-31",
            pricing_verification_date="2026-10-23",
            is_stale=True,
            source_url="https://openai.com/api/pricing"
        ),
        tokenizer_name="o200k_base",
        capabilities=["complex_reasoning", "code_generation"],
        strengths=["Legacy STEM reasoning"],
        description="Retired reasoning model. Superseded by GPT-6 Sol.",
        lifecycle_status=LifecycleStatus.RETIRED,
        source_url="https://platform.openai.com/docs/deprecations#o3-mini",
        verification_date="2026-10-23",
        last_audit_date="2026-10-27",
        retirement_date="2026-10-23",
        replacement_model_id="gpt-6-sol"
    ),
    "gpt-4-turbo": ModelMetadata(
        model_id="gpt-4-turbo",
        display_name="OpenAI GPT-4 Turbo (Deprecated)",
        provider="openai",
        family="gpt-4",
        context_window_tokens=128_000,
        max_output_tokens=4_096,
        pricing=ModelPricing(
            input_cost_per_m=10.00,
            output_cost_per_m=30.00,
            pricing_effective_date="2024-04-09",
            pricing_verification_date="2024-10-01",
            is_stale=True,
            source_url="https://platform.openai.com/docs/deprecations#gpt-4-turbo"
        ),
        tokenizer_name="cl100k_base",
        capabilities=["complex_reasoning", "code_generation"],
        strengths=["Historical architectural reasoning"],
        description="Deprecated by OpenAI. Superseded by GPT-4o.",
        lifecycle_status=LifecycleStatus.DEPRECATED,
        source_url="https://platform.openai.com/docs/deprecations#gpt-4-turbo",
        verification_date="2024-10-01",
        last_audit_date="2026-10-27",
        deprecation_date="2024-10-01",
        replacement_model_id="gpt-4o"
    ),
    "gpt-3.5-turbo": ModelMetadata(
        model_id="gpt-3.5-turbo",
        display_name="OpenAI GPT-3.5 Turbo (Retired)",
        provider="openai",
        family="gpt-3.5",
        context_window_tokens=16_385,
        max_output_tokens=4_096,
        pricing=ModelPricing(
            input_cost_per_m=0.50,
            output_cost_per_m=1.50,
            pricing_effective_date="2024-07-01",
            pricing_verification_date="2024-07-01",
            is_stale=True,
            source_url="https://platform.openai.com/docs/deprecations"
        ),
        tokenizer_name="cl100k_base",
        capabilities=["general_instruction"],
        strengths=["Legacy compatibility"],
        description="Retired legacy model. Superseded by GPT-4o-mini.",
        lifecycle_status=LifecycleStatus.RETIRED,
        source_url="https://platform.openai.com/docs/deprecations",
        verification_date="2024-07-01",
        last_audit_date="2026-10-27",
        retirement_date="2024-07-01",
        replacement_model_id="gpt-4o-mini"
    ),

    # Legacy Anthropic Models
    "claude-3-7-sonnet": ModelMetadata(
        model_id="claude-3-7-sonnet",
        display_name="Anthropic Claude 3.7 Sonnet (Retired)",
        provider="anthropic",
        family="claude-3.7",
        context_window_tokens=200_000,
        max_output_tokens=64_000,
        pricing=ModelPricing(
            input_cost_per_m=3.00,
            output_cost_per_m=15.00,
            pricing_effective_date="2025-02-24",
            pricing_verification_date="2026-02-19",
            is_stale=True,
            source_url="https://www.anthropic.com/pricing"
        ),
        tokenizer_name="claude_calibrated_heuristic",
        capabilities=["hybrid_reasoning", "code_generation"],
        strengths=["Legacy hybrid reasoning"],
        description="Retired Anthropic hybrid reasoning model. Superseded by Claude Sonnet 5.5.",
        lifecycle_status=LifecycleStatus.RETIRED,
        source_url="https://docs.anthropic.com/en/docs/about-claude/model-deprecations",
        verification_date="2026-02-19",
        last_audit_date="2026-10-27",
        retirement_date="2026-02-19",
        replacement_model_id="claude-sonnet-5-5"
    ),
    "claude-3-5-sonnet": ModelMetadata(
        model_id="claude-3-5-sonnet",
        display_name="Anthropic Claude 3.5 Sonnet (Retired)",
        provider="anthropic",
        family="claude-3.5",
        context_window_tokens=200_000,
        max_output_tokens=8_192,
        pricing=ModelPricing(
            input_cost_per_m=3.00,
            output_cost_per_m=15.00,
            pricing_effective_date="2024-10-22",
            pricing_verification_date="2025-10-22",
            is_stale=True,
            source_url="https://www.anthropic.com/pricing"
        ),
        tokenizer_name="claude_calibrated_heuristic",
        capabilities=["code_generation", "agentic_coding"],
        strengths=["Historical benchmark leader"],
        description="Retired Anthropic coding model. Superseded by Claude Sonnet 5.5.",
        lifecycle_status=LifecycleStatus.RETIRED,
        source_url="https://docs.anthropic.com/en/docs/about-claude/model-deprecations",
        verification_date="2025-10-22",
        last_audit_date="2026-10-27",
        retirement_date="2025-10-22",
        replacement_model_id="claude-sonnet-5-5"
    ),
    "claude-3-5-haiku": ModelMetadata(
        model_id="claude-3-5-haiku",
        display_name="Anthropic Claude 3.5 Haiku (Retired)",
        provider="anthropic",
        family="claude-3.5",
        context_window_tokens=200_000,
        max_output_tokens=8_192,
        pricing=ModelPricing(
            input_cost_per_m=0.80,
            output_cost_per_m=4.00,
            pricing_effective_date="2024-11-04",
            pricing_verification_date="2026-02-15",
            is_stale=True,
            source_url="https://www.anthropic.com/pricing"
        ),
        tokenizer_name="claude_calibrated_heuristic",
        capabilities=["high_speed", "code_generation"],
        strengths=["Legacy fast response"],
        description="Retired lightweight model. Superseded by Claude Haiku 5.5.",
        lifecycle_status=LifecycleStatus.RETIRED,
        source_url="https://docs.anthropic.com/en/docs/about-claude/model-deprecations",
        verification_date="2026-02-15",
        last_audit_date="2026-10-27",
        retirement_date="2026-02-15",
        replacement_model_id="claude-haiku-5-5"
    ),
    "claude-3-opus": ModelMetadata(
        model_id="claude-3-opus",
        display_name="Anthropic Claude 3 Opus (Retired)",
        provider="anthropic",
        family="claude-3",
        context_window_tokens=200_000,
        max_output_tokens=4_096,
        pricing=ModelPricing(
            input_cost_per_m=15.00,
            output_cost_per_m=75.00,
            pricing_effective_date="2024-03-04",
            pricing_verification_date="2026-01-15",
            is_stale=True,
            source_url="https://www.anthropic.com/pricing"
        ),
        tokenizer_name="claude_calibrated_heuristic",
        capabilities=["complex_reasoning", "creative_and_writing"],
        strengths=["Legacy creative intelligence"],
        description="Retired heavy model. Superseded by Claude Opus 5.5.",
        lifecycle_status=LifecycleStatus.RETIRED,
        source_url="https://docs.anthropic.com/en/docs/about-claude/model-deprecations",
        verification_date="2026-01-15",
        last_audit_date="2026-10-27",
        retirement_date="2026-01-15",
        replacement_model_id="claude-opus-5-5"
    ),

    # Legacy xAI Models
    "grok-2": ModelMetadata(
        model_id="grok-2",
        display_name="xAI Grok 2 (Retired)",
        provider="xai",
        family="grok-2",
        context_window_tokens=131_072,
        max_output_tokens=4_096,
        pricing=ModelPricing(
            input_cost_per_m=2.00,
            output_cost_per_m=10.00,
            pricing_effective_date="2024-12-12",
            pricing_verification_date="2026-04-15",
            is_stale=True,
            source_url="https://docs.x.ai/"
        ),
        tokenizer_name="grok_calibrated_heuristic",
        capabilities=["general_instruction", "code_generation"],
        strengths=["Legacy xAI model"],
        description="Retired xAI generation. Superseded by Grok 4.7.",
        lifecycle_status=LifecycleStatus.RETIRED,
        source_url="https://docs.x.ai/docs/deprecations",
        verification_date="2026-04-15",
        last_audit_date="2026-10-28",
        retirement_date="2026-04-15",
        replacement_model_id="grok-4.7"
    ),
    "grok-2-vision": ModelMetadata(
        model_id="grok-2-vision",
        display_name="xAI Grok 2 Vision (Retired)",
        provider="xai",
        family="grok-2",
        context_window_tokens=32_768,
        max_output_tokens=4_096,
        pricing=ModelPricing(
            input_cost_per_m=2.00,
            output_cost_per_m=10.00,
            pricing_effective_date="2024-12-12",
            pricing_verification_date="2026-04-15",
            is_stale=True,
            source_url="https://docs.x.ai/"
        ),
        tokenizer_name="grok_calibrated_heuristic",
        capabilities=["multimodal", "code_generation"],
        strengths=["Legacy xAI vision model"],
        description="Retired multimodal model from xAI. Superseded by Grok 4.7.",
        lifecycle_status=LifecycleStatus.RETIRED,
        source_url="https://docs.x.ai/docs/deprecations",
        verification_date="2026-04-15",
        last_audit_date="2026-10-28",
        retirement_date="2026-04-15",
        replacement_model_id="grok-4.7"
    ),

    # Legacy DeepSeek Models
    "deepseek-chat": ModelMetadata(
        model_id="deepseek-chat",
        display_name="DeepSeek-V3 (Retired)",
        provider="deepseek",
        family="deepseek-v3",
        context_window_tokens=64_000,
        max_output_tokens=8_000,
        pricing=ModelPricing(
            input_cost_per_m=0.14,
            output_cost_per_m=0.28,
            pricing_effective_date="2024-12-26",
            pricing_verification_date="2026-07-24",
            is_stale=True,
            source_url="https://api-docs.deepseek.com/quick_start/pricing"
        ),
        tokenizer_name="deepseek_calibrated_heuristic",
        capabilities=["code_generation", "general_instruction", "data_analysis", "structured_output"],
        strengths=["Historical open-weights MoE milestone"],
        description="Retired legacy foundation model. Superseded by DeepSeek-Flash.",
        lifecycle_status=LifecycleStatus.RETIRED,
        source_url="https://api-docs.deepseek.com/quick_start/pricing",
        verification_date="2026-07-24",
        last_audit_date="2026-10-28",
        retirement_date="2026-07-24",
        replacement_model_id="deepseek-flash"
    ),
    "deepseek-reasoner": ModelMetadata(
        model_id="deepseek-reasoner",
        display_name="DeepSeek-R1 (Retired)",
        provider="deepseek",
        family="deepseek-r1",
        context_window_tokens=64_000,
        max_output_tokens=8_000,
        pricing=ModelPricing(
            input_cost_per_m=0.55,
            output_cost_per_m=2.19,
            pricing_effective_date="2025-01-20",
            pricing_verification_date="2026-07-24",
            is_stale=True,
            source_url="https://api-docs.deepseek.com/quick_start/pricing"
        ),
        tokenizer_name="deepseek_calibrated_heuristic",
        capabilities=["complex_reasoning", "stem_reasoning", "code_generation"],
        strengths=["Historical open-weights RL reasoning pioneer"],
        description="Retired legacy reasoning model. Superseded by DeepSeek-V4-Pro.",
        lifecycle_status=LifecycleStatus.RETIRED,
        source_url="https://api-docs.deepseek.com/quick_start/pricing",
        verification_date="2026-07-24",
        last_audit_date="2026-12-02",
        retirement_date="2026-07-24",
        replacement_model_id="deepseek-v4-pro"
    ),
    # Recently deprecated / retired 2026 models (verified 2026-12-02)
    "gpt-5.5": ModelMetadata(
        model_id="gpt-5.5",
        api_model_id="gpt-5.5",
        display_name="OpenAI GPT-5.5 (Deprecated)",
        provider="openai",
        family="gpt-5.5",
        context_window_tokens=1_050_000,
        max_output_tokens=128_000,
        pricing=ModelPricing(
            input_cost_per_m=5.00,
            output_cost_per_m=30.00,
            cached_input_cost_per_m=0.50,
            pricing_effective_date="2026-04-23",
            pricing_verification_date="2026-12-02",
            source_url="https://openai.com/api/pricing",
            notes="Superseded by GPT-6 / GPT-6.2 Sol and Astra line."
        ),
        tokenizer_name="o200k_base",
        capabilities=["complex_reasoning", "code_generation", "agentic_coding"],
        strengths=["Prior-generation GPT-5 flagship"],
        description="Prior-generation OpenAI model superseded by GPT-6.2 Sol/Astra. Retained for historical baseline audit.",
        lifecycle_status=LifecycleStatus.DEPRECATED,
        source_url="https://platform.openai.com/docs/models#gpt-5-5",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
        deprecation_date="2026-09-22",
        replacement_model_id="gpt-6.2-sol"
    ),
    "gpt-5.5-pro": ModelMetadata(
        model_id="gpt-5.5-pro",
        api_model_id="gpt-5.5-pro",
        display_name="OpenAI GPT-5.5 Pro (Deprecated)",
        provider="openai",
        family="gpt-5.5",
        context_window_tokens=1_050_000,
        max_output_tokens=128_000,
        pricing=ModelPricing(
            input_cost_per_m=30.00,
            output_cost_per_m=180.00,
            long_context_threshold_tokens=272_000,
            long_context_input_multiplier=2.0,
            long_context_output_multiplier=1.5,
            pricing_effective_date="2026-04-24",
            pricing_verification_date="2026-12-02",
            source_url="https://openai.com/api/pricing",
            notes="Superseded by GPT-6.2 Astra; no cached input discount."
        ),
        tokenizer_name="o200k_base",
        capabilities=["complex_reasoning", "security_analysis", "stem_reasoning"],
        strengths=["Legacy high-compute reasoning tier"],
        description="Deprecated prior-generation high-compute tier superseded by GPT-6.2 Astra.",
        lifecycle_status=LifecycleStatus.DEPRECATED,
        source_url="https://platform.openai.com/docs/models#gpt-5-5-pro",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
        deprecation_date="2026-09-22",
        replacement_model_id="gpt-6.2-astra"
    ),
    "gpt-5": ModelMetadata(
        model_id="gpt-5",
        api_model_id="gpt-5",
        display_name="OpenAI GPT-5 (Deprecated - Dec 11 Shutdown)",
        provider="openai",
        family="gpt-5",
        context_window_tokens=400_000,
        max_output_tokens=128_000,
        pricing=ModelPricing(
            input_cost_per_m=1.25,
            output_cost_per_m=10.00,
            cached_input_cost_per_m=0.125,
            pricing_effective_date="2025-08-07",
            pricing_verification_date="2026-12-02",
            source_url="https://openai.com/api/pricing",
            notes="Formally deprecated 2026-06-11 with scheduled API shutdown on 2026-12-11; migrate to gpt-6.2-sol."
        ),
        tokenizer_name="o200k_base",
        capabilities=["code_generation", "general_instruction", "complex_reasoning"],
        strengths=["Foundational GPT-5 model"],
        description="Formally deprecated by OpenAI (shutdown scheduled 2026-12-11). Migrate to GPT-6.2 Sol.",
        lifecycle_status=LifecycleStatus.DEPRECATED,
        source_url="https://platform.openai.com/docs/deprecations",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
        deprecation_date="2026-06-11",
        retirement_date="2026-12-11",
        replacement_model_id="gpt-6.2-sol"
    ),
    "gpt-5-mini": ModelMetadata(
        model_id="gpt-5-mini",
        api_model_id="gpt-5-mini",
        display_name="OpenAI GPT-5 Mini (Deprecated - Dec 11 Shutdown)",
        provider="openai",
        family="gpt-5",
        context_window_tokens=400_000,
        max_output_tokens=128_000,
        pricing=ModelPricing(
            input_cost_per_m=0.25,
            output_cost_per_m=2.00,
            cached_input_cost_per_m=0.025,
            pricing_effective_date="2025-08-07",
            pricing_verification_date="2026-12-02",
            source_url="https://openai.com/api/pricing",
            notes="Formally deprecated 2026-06-11 with scheduled API shutdown on 2026-12-11; migrate to gpt-6-luna or gpt-6.2-sol."
        ),
        tokenizer_name="o200k_base",
        capabilities=["fast_inference", "code_generation", "general_instruction"],
        strengths=["Legacy fast tier"],
        description="Formally deprecated by OpenAI (shutdown scheduled 2026-12-11). Migrate to GPT-6 Luna or GPT-6.2 Sol.",
        lifecycle_status=LifecycleStatus.DEPRECATED,
        source_url="https://platform.openai.com/docs/deprecations",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
        deprecation_date="2026-06-11",
        retirement_date="2026-12-11",
        replacement_model_id="gpt-6-luna"
    ),
    "gemini-3.5-flash": ModelMetadata(
        model_id="gemini-3.5-flash",
        api_model_id="gemini-3.5-flash",
        display_name="Google Gemini 3.5 Flash (Deprecated)",
        provider="google",
        family="gemini-3",
        context_window_tokens=1_048_576,
        max_output_tokens=65_536,
        pricing=ModelPricing(
            input_cost_per_m=1.50,
            output_cost_per_m=9.00,
            cached_input_cost_per_m=0.15,
            pricing_effective_date="2026-02-15",
            pricing_verification_date="2026-12-02",
            source_url="https://ai.google.dev/pricing",
            notes="Superseded by Gemini 3.6/3.8 Flash."
        ),
        tokenizer_name="gemini_sentencepiece_api_only",
        capabilities=["high_speed", "long_context", "multimodal"],
        strengths=["Prior Gemini 3 Flash tier"],
        description="Deprecated Gemini 3.5 Flash model; superseded by Gemini 3.8 Flash ($0.75/$3.75).",
        lifecycle_status=LifecycleStatus.DEPRECATED,
        source_url="https://ai.google.dev/gemini-api/docs/models#gemini-3.5-flash",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
        deprecation_date="2026-09-02",
        replacement_model_id="gemini-3.8-flash"
    ),
    "gemini-2.5-pro": ModelMetadata(
        model_id="gemini-2.5-pro",
        api_model_id="gemini-2.5-pro",
        display_name="Google Gemini 2.5 Pro (Retired - Auto-Routed)",
        provider="google",
        family="gemini-2.5",
        context_window_tokens=1_048_576,
        max_output_tokens=65_536,
        pricing=ModelPricing(
            input_cost_per_m=1.25,
            output_cost_per_m=10.00,
            cached_input_cost_per_m=0.125,
            pricing_effective_date="2025-06-17",
            pricing_verification_date="2026-12-02",
            is_stale=True,
            source_url="https://ai.google.dev/gemini-api/docs/deprecations",
            notes="Retired from AI Studio; effective 2026-12-01 API calls auto-route to gemini-3.8-flash at 3.8-flash billing rates."
        ),
        tokenizer_name="gemini_sentencepiece_api_only",
        capabilities=["complex_reasoning", "code_generation", "long_context"],
        strengths=["Legacy Gemini 2.5 reasoning"],
        description="Retired Gemini 2.5 Pro model. Effective 2026-12-01, API calls auto-route to gemini-3.8-flash.",
        lifecycle_status=LifecycleStatus.RETIRED,
        source_url="https://ai.google.dev/gemini-api/docs/deprecations",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
        retirement_date="2026-12-01",
        replacement_model_id="gemini-3.8-flash"
    ),
    "gemini-2.5-flash": ModelMetadata(
        model_id="gemini-2.5-flash",
        api_model_id="gemini-2.5-flash",
        display_name="Google Gemini 2.5 Flash (Retired - Auto-Routed)",
        provider="google",
        family="gemini-2.5",
        context_window_tokens=1_048_576,
        max_output_tokens=65_536,
        pricing=ModelPricing(
            input_cost_per_m=0.30,
            output_cost_per_m=2.50,
            cached_input_cost_per_m=0.03,
            pricing_effective_date="2025-06-17",
            pricing_verification_date="2026-12-02",
            is_stale=True,
            source_url="https://ai.google.dev/gemini-api/docs/deprecations",
            notes="Retired from AI Studio; effective 2026-12-01 API calls auto-route to gemini-3.5-flash-lite."
        ),
        tokenizer_name="gemini_sentencepiece_api_only",
        capabilities=["high_speed", "long_context"],
        strengths=["Legacy Gemini 2.5 Flash tier"],
        description="Retired Gemini 2.5 Flash model. Effective 2026-12-01, API calls auto-route to gemini-3.5-flash-lite.",
        lifecycle_status=LifecycleStatus.RETIRED,
        source_url="https://ai.google.dev/gemini-api/docs/deprecations",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
        retirement_date="2026-12-01",
        replacement_model_id="gemini-3.5-flash-lite"
    ),
    "claude-fable-5-1": ModelMetadata(
        model_id="claude-fable-5-1",
        api_model_id="claude-fable-5-1",
        display_name="Anthropic Claude Fable 5.1 (Deprecated)",
        provider="anthropic",
        family="claude-5",
        context_window_tokens=1_000_000,
        max_output_tokens=128_000,
        pricing=ModelPricing(
            input_cost_per_m=10.00,
            output_cost_per_m=50.00,
            pricing_effective_date="2026-09-15",
            pricing_verification_date="2026-12-02",
            source_url="https://www.anthropic.com/pricing",
            notes="Superseded by Claude Fable 5.2 ($8/$40)."
        ),
        tokenizer_name="claude_api_count_tokens_required",
        capabilities=["complex_reasoning", "agentic_coding", "creative_and_writing"],
        strengths=["Prior Fable flagship"],
        description="Deprecated Anthropic Fable 5.1 tier superseded by Claude Fable 5.2.",
        lifecycle_status=LifecycleStatus.DEPRECATED,
        source_url="https://docs.anthropic.com/en/docs/about-claude/models",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
        deprecation_date="2026-11-01",
        replacement_model_id="claude-fable-5-2"
    ),
    "grok-3": ModelMetadata(
        model_id="grok-3",
        api_model_id="grok-3",
        display_name="xAI Grok 3 (Retired / Auto-Routed)",
        provider="xai",
        family="grok-3",
        context_window_tokens=131_072,
        max_output_tokens=8_192,
        pricing=ModelPricing(
            input_cost_per_m=3.00,
            output_cost_per_m=15.00,
            pricing_effective_date="2025-04-09",
            pricing_verification_date="2026-12-02",
            is_stale=True,
            source_url="https://docs.x.ai/",
            notes="Retired legacy tier; docs note grok-3 requests auto-route to grok-4.3."
        ),
        tokenizer_name="xai_tokenize_api_required",
        capabilities=["complex_reasoning"],
        strengths=["Legacy xAI flagship"],
        description="Retired Grok 3 identifier; legacy traffic routes to Grok 4.3.",
        lifecycle_status=LifecycleStatus.RETIRED,
        source_url="https://docs.x.ai/",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
        retirement_date="2026-11-01",
        replacement_model_id="grok-4.3"
    ),
    "grok-3-mini": ModelMetadata(
        model_id="grok-3-mini",
        api_model_id="grok-3-mini",
        display_name="xAI Grok 3 Mini (Retired)",
        provider="xai",
        family="grok-3",
        context_window_tokens=131_072,
        max_output_tokens=8_192,
        pricing=ModelPricing(
            input_cost_per_m=0.30,
            output_cost_per_m=0.50,
            pricing_effective_date="2025-04-09",
            pricing_verification_date="2026-12-02",
            is_stale=True,
            source_url="https://docs.x.ai/",
            notes="Retired lightweight Grok 3 tier; superseded by Grok 4.20."
        ),
        tokenizer_name="xai_tokenize_api_required",
        capabilities=["fast_inference"],
        strengths=["Legacy compact reasoning"],
        description="Retired compact Grok 3 Mini tier; superseded by Grok 4.20.",
        lifecycle_status=LifecycleStatus.RETIRED,
        source_url="https://docs.x.ai/",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
        retirement_date="2026-11-01",
        replacement_model_id="grok-4.20"
    ),
}

# Unified registry map preserving full lookup capabilities across active, preview, and historical models
DEFAULT_MODELS: Dict[str, ModelMetadata] = {
    **ACTIVE_MODELS,
    **PREVIEW_MODELS,
    **HISTORICAL_MODELS
}


# ===========================================================================
# Category B: IDEs & Coding Assistants Catalogue
# Audited: 2026-12-02 against official product documentation
# ===========================================================================
DEFAULT_IDES: Dict[str, IDEProductMetadata] = {
    "cursor": IDEProductMetadata(
        product_id="cursor",
        display_name="Cursor",
        vendor="Anysphere",
        category=ProductCategory.IDE_ASSISTANT,
        availability=ProductAvailability.GENERALLY_AVAILABLE,
        supported_os=["macOS", "Windows", "Linux"],
        editor_integration=["VS Code Fork (Native Editor)"],
        supported_models=["Claude Fable 5.2", "Claude Opus 5.5", "Claude Sonnet 5.5", "GPT-6.2 Sol", "GPT-6.2 Astra", "Gemini 4 Carbon", "Cursor Fast Models", "Custom API Key"],
        key_capabilities=[
            "Composer multi-file agent",
            "Local codebase vector indexing",
            "Inline code edits",
            "Cloud Agents, Automations, and Bugbot code review",
            "Terminal command generation and execution",
            "Usage-pool billing plus third-party API credits"
        ],
        context_features=[
            "Manual developer context curation (@files, @folders, @docs, @git)",
            "Local embedding indexing of entire repository",
            "Automatic relevance reranking"
        ],
        execution_capabilities=[
            "Direct terminal command generation and execution",
            "Interactive multi-file diff application",
            "Cloud Agents and autonomous background workflows"
        ],
        pricing_tier_summary="Free ($0); Plus ($8/mo); Premium ($30/mo); Super ($100/mo); Ultra ($200/mo); Teams ($30-$200/seat/mo)",
        pricing_model="freemium_usage_pools",
        free_tier="Free ($0, limited AI completions and starter agent usage)",
        paid_tiers=["Plus ($8/mo or $80/yr)", "Premium ($30/mo or $300/yr)", "Super ($100/mo)", "Ultra ($200/mo)", "Teams ($30-$200/seat/mo)"],
        privacy_statement="Privacy Mode by default on Teams/Enterprise; customer code not retained or used for model training. SOC 2 certified.",
        documented_limitations=[
            "Weekly usage pools throttle high-frequency third-party frontier model calls on lower plans",
            "Third-party premium models require prepaid API credits beyond included usage pool"
        ],
        description="AI-first fork of VS Code featuring Composer, Cloud Agents, Bugbot code reviews, and local repository indexing.",
        source_url="https://cursor.com/pricing",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
        criteria_scores={
            "multi_file_agent": 0.95,
            "repo_indexing": 0.94,
            "terminal_execution": 0.89,
            "model_flexibility": 0.95,
            "ecosystem_integration": 0.85,
            "privacy_controls": 0.90,
            "plan_affordability": 0.86
        },
        criteria_rationales={
            "multi_file_agent": "Manual rubric score reflecting Composer + Cloud Agents multi-file workflows.",
            "repo_indexing": "Local vector embedding index with explicit @-symbol context curation.",
            "terminal_execution": "Direct integrated terminal command synthesis and execution.",
            "model_flexibility": "Supports Frontier Anthropic, OpenAI, Gemini, built-in fast models, and BYO API keys.",
            "ecosystem_integration": "VS Code extension ecosystem compatible, though requires adopting separate fork.",
            "privacy_controls": "Privacy Mode + SOC 2 documented guarantees.",
            "plan_affordability": "$8 Plus entry tier offsets $30 Premium and $100/$200 power pools."
        },
        score_basis="manual_rubric_heuristic_evaluation",
        unverified_fields=[]
    ),
    "windsurf": IDEProductMetadata(
        product_id="windsurf",
        display_name="Windsurf",
        vendor="Codeium",
        category=ProductCategory.IDE_ASSISTANT,
        availability=ProductAvailability.GENERALLY_AVAILABLE,
        supported_os=["macOS", "Windows", "Linux"],
        editor_integration=["AI-first Editor (VS Code Compatible)"],
        supported_models=["SWE-1 Cascade proprietary agent", "Claude Opus 5.5", "Claude Sonnet 5.5", "GPT-6.2 Sol", "Gemini 4 Neon"],
        key_capabilities=[
            "Cascade autonomous flow agent",
            "Fast Context automatic routing",
            "Multi-file collaborative editing",
            "Integrated terminal execution and auto-debugging",
            "Codemaps deep architectural navigation",
            "Inline completions (Supercomplete)"
        ],
        context_features=[
            "Proactive context routing without manual @ tagging",
            "Cursor position and terminal error context tracking",
            "Deep semantic repository mapping (Codemaps)"
        ],
        execution_capabilities=[
            "Autonomous multi-step terminal execution",
            "Automatic compile error resolution",
            "Live web preview environments"
        ],
        pricing_tier_summary="Free ($0, basic completions + limited Cascade); Pro ($20/mo); Max ($200/mo); Teams ($40/user/mo)",
        pricing_model="freemium_rolling_quotas",
        free_tier="Free ($0, basic completions and limited rolling Cascade agent quota)",
        paid_tiers=["Pro ($20/mo)", "Max ($200/mo)", "Teams ($40/user/mo)", "Enterprise (Custom)"],
        privacy_statement="Zero data retention option available for enterprise; paid accounts do not train models on customer code.",
        documented_limitations=[
            "Transitioned from pure fixed credits to rolling daily/weekly usage quotas on Cascade agent flows",
            "Dedicated VS Code fork rather than native JetBrains full-IDE agent parity"
        ],
        description="Agent-first IDE by Codeium built around Cascade continuous flow, Codemaps, and proactive context routing.",
        source_url="https://windsurf.com/pricing",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
        criteria_scores={
            "multi_file_agent": 0.94,
            "repo_indexing": 0.92,
            "terminal_execution": 0.93,
            "model_flexibility": 0.88,
            "ecosystem_integration": 0.84,
            "privacy_controls": 0.88,
            "plan_affordability": 0.90
        },
        criteria_rationales={
            "multi_file_agent": "Cascade agent automatically plans and edits multi-file changes.",
            "repo_indexing": "Fast Context + Codemaps trace call graphs across workspace files.",
            "terminal_execution": "Built-in compile/error watch loop inside IDE terminal.",
            "model_flexibility": "Mixes SWE-1 proprietary agent models with Claude/GPT/Gemini frontier options.",
            "ecosystem_integration": "VS Code fork compatibility.",
            "privacy_controls": "Zero data retention option documented for enterprise deployments.",
            "plan_affordability": "Permanent Free tier and $20 Pro plan before $200 Max jump."
        },
        score_basis="manual_rubric_heuristic_evaluation",
        unverified_fields=[]
    ),
    "github-copilot": IDEProductMetadata(
        product_id="github-copilot",
        display_name="GitHub Copilot",
        vendor="GitHub / Microsoft",
        category=ProductCategory.IDE_ASSISTANT,
        availability=ProductAvailability.GENERALLY_AVAILABLE,
        supported_os=["macOS", "Windows", "Linux"],
        editor_integration=["VS Code", "Visual Studio", "JetBrains IDEs", "Xcode", "Neovim", "GitHub Web / CLI"],
        supported_models=["GPT-6.2 Sol", "Claude Opus 5.5", "Claude Sonnet 5.5", "Gemini 4 Hydrogen", "Gemini 3.8 Flash"],
        key_capabilities=[
            "Copilot Chat side-panel & inline",
            "Agent Mode multi-file editing & coding agent",
            "Automated PR code reviews on GitHub",
            "Copilot CLI terminal assistance",
            "Next-edit suggestions",
            "Enterprise policy controls, audit logs, and pooled AI Credits ($0.01/credit)"
        ],
        context_features=[
            "Implicit workspace scanning across open tabs and project trees",
            "Copilot Spaces repository grounding",
            "GitHub remote repository & issue indexing"
        ],
        execution_capabilities=[
            "Terminal CLI command synthesis",
            "Workspace Agent multi-file planning",
            "PR generation and automated review comments"
        ],
        pricing_tier_summary="Free ($0); Pro ($10/mo); Pro+ ($39/mo); Max ($100/mo); Business ($19/user/mo); Enterprise ($39/user/mo)",
        pricing_model="freemium_ai_credits",
        free_tier="Free ($0, community tier with monthly AI credit / completion cap)",
        paid_tiers=["Pro ($10/mo)", "Pro+ ($39/mo)", "Max ($100/mo)", "Business ($19/user/mo)", "Enterprise ($39/user/mo)"],
        privacy_statement="Business and Enterprise plans guarantee zero data retention for public/private codebases and audit logs.",
        documented_limitations=[
            "Frontier model & agent requests consume GitHub AI Credits ($0.01/credit) across plans",
            "Agentic IDE autonomy relies primarily on GitHub/VS Code extension host rather than custom desktop OS agent surface"
        ],
        description="Developer assistant by GitHub and Microsoft with broad multi-IDE support and AI Credits-backed agentic coding.",
        source_url="https://github.com/features/copilot/plans",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
        criteria_scores={
            "multi_file_agent": 0.89,
            "repo_indexing": 0.90,
            "terminal_execution": 0.85,
            "model_flexibility": 0.93,
            "ecosystem_integration": 0.98,
            "privacy_controls": 0.96,
            "plan_affordability": 0.94
        },
        criteria_rationales={
            "multi_file_agent": "VS Code Agent Mode and GitHub coding agent support multi-file PRs.",
            "repo_indexing": "Deep native GitHub repository, PR, and issue grounding.",
            "terminal_execution": "Copilot CLI and VS Code terminal integration.",
            "model_flexibility": "Multi-provider model switcher across OpenAI, Anthropic, and Google.",
            "ecosystem_integration": "Native plugin inside VS Code, Visual Studio, JetBrains, Xcode, Neovim, and GitHub.",
            "privacy_controls": "Strong Microsoft/GitHub Enterprise compliance and IP indemnity.",
            "plan_affordability": "Free tier plus $10/mo Pro entry plan."
        },
        score_basis="manual_rubric_heuristic_evaluation",
        unverified_fields=[]
    ),
    "google-antigravity": IDEProductMetadata(
        product_id="google-antigravity",
        display_name="Google Antigravity",
        vendor="Google",
        category=ProductCategory.IDE_ASSISTANT,
        availability=ProductAvailability.GENERALLY_AVAILABLE,
        supported_os=["macOS", "Windows", "Linux"],
        editor_integration=["Standalone Desktop Command Center", "Antigravity IDE", "Antigravity CLI", "Extensions (VS Code, JetBrains, Zed)"],
        supported_models=["Google Gemini 4 Carbon", "Google Gemini 4 Argon", "Google Gemini 4 Neon", "Google Gemini 4 Hydrogen", "Claude Opus 5.5", "Claude Sonnet 5.5"],
        key_capabilities=[
            "Autonomous multi-surface software engineering agents",
            "Asynchronous agent orchestration manager & swarm workflows",
            "Verifiable artifacts, task checklists, and visual diff reviews",
            "Terminal command and headless Chrome browser subagent execution",
            "Human-in-the-loop review and approval controls",
            "Antigravity CLI (agy) and Python SDK programmatic control"
        ],
        context_features=[
            "Multi-surface workspace indexing and transcript tracking",
            "Subagent conversation transcript logging",
            "Repository-level knowledge item (KI) integration",
            "Browser DOM and terminal session state grounding"
        ],
        execution_capabilities=[
            "Autonomous shell execution with interactive approval",
            "Browser automation and live web UI verification",
            "Persistent background task management",
            "One-shot and recurring timer scheduling"
        ],
        pricing_tier_summary="Free ($0 personal); Google AI Pro ($19.99/mo); Ultra 5x ($99.99/mo); Ultra 20x ($199.99/mo); Organization (Custom)",
        pricing_model="freemium_ai_subscription",
        free_tier="Free ($0 personal Google account with capped rolling model quota)",
        paid_tiers=["Google AI Pro ($19.99/mo)", "Google AI Ultra 5x ($99.99/mo)", "Google AI Ultra 20x ($199.99/mo)", "Organization / Enterprise (Custom)"],
        privacy_statement="Enterprise/Organization plans keep workspace code private with no model training on organizational prompts.",
        documented_limitations=[
            "Free personal plan enforces rolling quota limits on heavy frontier models",
            "Advanced multi-agent browser/IDE orchestration best experienced in standalone desktop/CLI runtime"
        ],
        description="Google's agent-first development platform combining IDE, CLI, multi-agent orchestration, and browser subagents.",
        source_url="https://antigravity.google/",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
        criteria_scores={
            "multi_file_agent": 0.98,
            "repo_indexing": 0.95,
            "terminal_execution": 0.97,
            "model_flexibility": 0.87,
            "ecosystem_integration": 0.92,
            "privacy_controls": 0.94,
            "plan_affordability": 0.88
        },
        criteria_rationales={
            "multi_file_agent": "Native asynchronous multi-agent orchestration, workflows, and verifiable artifacts.",
            "repo_indexing": "Combines repository indexing with Knowledge Items and transcript search.",
            "terminal_execution": "Direct shell execution + background daemon/cron + browser automation.",
            "model_flexibility": "Supports Gemini 4 family alongside Claude Opus/Sonnet 5.5 on Pro/Ultra plans.",
            "ecosystem_integration": "Includes desktop app, Antigravity IDE, agy CLI, Python SDK, and JetBrains/Zed extensions.",
            "privacy_controls": "Google AI Organization/Cloud enterprise privacy commitments.",
            "plan_affordability": "Free personal tier + $19.99 Pro + 5x/20x Ultra scaling."
        },
        score_basis="manual_rubric_heuristic_evaluation",
        unverified_fields=[]
    )
}


# ===========================================================================
# Category C: AI App Builders Catalogue
# Audited: 2026-12-02 against official product documentation
# ===========================================================================
DEFAULT_APP_BUILDERS: Dict[str, AppBuilderMetadata] = {
    "v0-dev": AppBuilderMetadata(
        product_id="v0-dev",
        display_name="Vercel v0",
        vendor="Vercel",
        category=ProductCategory.APP_BUILDER,
        availability=ProductAvailability.GENERALLY_AVAILABLE,
        primary_stacks=["React", "Next.js (App Router)", "Tailwind CSS", "shadcn/ui", "TypeScript"],
        supported_backends=["Next.js Server Actions", "Vercel Serverless Functions", "External REST/GraphQL APIs"],
        database_auth_support=["Bring-your-own database", "External Supabase/Neon Marketplace integration"],
        deployment_options=["1-click native Vercel deployment", "Shareable preview URLs"],
        github_integration="Direct code export to GitHub repositories, copy-paste code snippets, CLI component add",
        source_code_export="100% clean Next.js React component code export with zero proprietary lock-in",
        key_capabilities=[
            "Prompt-to-component and app UI generation",
            "Visual chat iteration and element inspector",
            "Figma-to-code design fidelity",
            "Production-ready shadcn/ui components",
            "Interactive live canvas preview"
        ],
        supported_models=["Vercel v0 Frontier Model Routing (Claude, GPT, Custom UI Models)"],
        pricing_tier_summary="Free ($0, $5/mo credit); Plus ($30/user/mo); Business ($100/user/mo); Enterprise (Custom)",
        pricing_model="freemium_credits",
        free_tier="Free ($0, ~$5/mo generation credit, daily message cap ~7 messages/day)",
        paid_tiers=["Plus ($30/user/mo)", "Business ($100/user/mo)", "Enterprise (Custom)"],
        documented_limitations=[
            "Frontend-centric: does not provision full arbitrary multi-language backend servers out-of-the-box",
            "Free plan enforces tight daily message and credit caps (~$5/mo credits)"
        ],
        description="Vercel's generative UI and Next.js builder outputting production-grade React, Tailwind, and shadcn/ui apps.",
        source_url="https://v0.dev/pricing",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
        criteria_scores={
            "full_stack_backend": 0.72,
            "frontend_ui_quality": 0.98,
            "deployment_hosting": 0.95,
            "code_export_github": 0.95,
            "autonomous_iteration": 0.86,
            "pricing_accessibility": 0.85
        },
        criteria_rationales={
            "full_stack_backend": "Focused on Next.js serverless routes and external DB connectors rather than native general Linux backend.",
            "frontend_ui_quality": "Manual rubric top rating for React/Tailwind/shadcn UI polish and design accuracy.",
            "deployment_hosting": "1-click Vercel Edge deployment.",
            "code_export_github": "Clean non-proprietary Next.js code export + CLI add.",
            "autonomous_iteration": "Interactive canvas + error auto-fix within Next.js scope.",
            "pricing_accessibility": "Has Free tier ($5/mo credits), though paid collaboration starts at $30/user/mo."
        },
        score_basis="manual_rubric_heuristic_evaluation",
        unverified_fields=[]
    ),
    "bolt-new": AppBuilderMetadata(
        product_id="bolt-new",
        display_name="Bolt.new",
        vendor="StackBlitz",
        category=ProductCategory.APP_BUILDER,
        availability=ProductAvailability.GENERALLY_AVAILABLE,
        primary_stacks=["Node.js", "React", "Vite", "Next.js", "Express", "Vue", "Svelte"],
        supported_backends=["In-browser Node.js runtime (WebContainers)", "Express/Hono REST APIs"],
        database_auth_support=["Supabase integration", "SQLite local databases", "External API integrations"],
        deployment_options=["Instant .bolt.host hosting", "One-click Netlify deployment"],
        github_integration="Push to GitHub repository, fork projects, full zip download",
        source_code_export="Full zip project download and direct GitHub repo synchronization",
        key_capabilities=[
            "In-browser full-stack application execution via WebContainers",
            "Interactive Plan & Build agent modes",
            "Full container shell terminal and npm package installation",
            "Real-time live browser preview with hot-module reload",
            "Autonomous error fixing and package dependency resolution"
        ],
        supported_models=["Anthropic Claude, OpenAI GPT, DeepSeek"],
        pricing_tier_summary="Free ($0, ~1M tokens/mo); Pro ($25/mo, ~10M tokens/mo); Teams ($30/member/mo); Enterprise (Custom)",
        pricing_model="freemium_token_allotment",
        free_tier="Free ($0, ~1M monthly tokens with daily cap and Bolt branding)",
        paid_tiers=["Pro ($25/mo, ~10M tokens + rollover)", "Teams ($30/member/mo)", "Enterprise (Custom)"],
        documented_limitations=[
            "WebContainer sandbox constraints: cannot run Docker daemon, native C++ extensions, or non-JS server binaries",
            "Token-allotment consumption increases quickly during iterative multi-file bug fixing"
        ],
        description="In-browser AI app builder powered by StackBlitz WebContainers for instant full-stack web applications.",
        source_url="https://bolt.new/pricing",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
        criteria_scores={
            "full_stack_backend": 0.84,
            "frontend_ui_quality": 0.89,
            "deployment_hosting": 0.92,
            "code_export_github": 0.92,
            "autonomous_iteration": 0.92,
            "pricing_accessibility": 0.89
        },
        criteria_rationales={
            "full_stack_backend": "Runs Node.js servers live in browser WebContainers + Supabase connectors, but non-JS runtimes excluded.",
            "frontend_ui_quality": "Supports React, Next.js, Vue, Svelte, Vite cleanly.",
            "deployment_hosting": "Instant .bolt.host and Netlify publishing.",
            "code_export_github": "Full project zip + GitHub sync.",
            "autonomous_iteration": "Reads WebContainer shell/console logs to fix npm and compile errors.",
            "pricing_accessibility": "Free tier (~1M tokens) and $25/mo Pro with unused token rollover."
        },
        score_basis="manual_rubric_heuristic_evaluation",
        unverified_fields=[]
    ),
    "lovable-dev": AppBuilderMetadata(
        product_id="lovable-dev",
        display_name="Lovable",
        vendor="Lovable",
        category=ProductCategory.APP_BUILDER,
        availability=ProductAvailability.GENERALLY_AVAILABLE,
        primary_stacks=["React", "Vite", "TypeScript", "Tailwind CSS", "shadcn/ui", "Supabase", "Lovable Cloud"],
        supported_backends=["Lovable Cloud hosting", "Supabase Edge Functions", "PostgreSQL triggers", "REST APIs"],
        database_auth_support=["Native Supabase / Lovable Cloud PostgreSQL", "Auth (OAuth, Email)", "Row Level Security (RLS)", "Storage buckets"],
        deployment_options=["Lovable Cloud hosting", "Custom domain mapping", "1-click web deployment"],
        github_integration="Two-way GitHub repository synchronization with automatic pull requests and commit history",
        source_code_export="Full clean TypeScript React project export with standard Vite configuration",
        key_capabilities=[
            "Full-stack MVP generation with integrated PostgreSQL and Auth",
            "Visual canvas element selection and prompt-driven edits",
            "Automatic Supabase / Lovable Cloud schema migrations and RLS generation",
            "Two-way GitHub synchronization enabling team PR workflows",
            "Autonomous error detection and repair during build"
        ],
        supported_models=["Lovable Custom Agent routing across Claude / Frontier models"],
        pricing_tier_summary="Free ($0, 5/day capped ~30/mo); Pro (starts at $25/mo); Business (starts at $50/mo); Enterprise (Custom)",
        pricing_model="freemium_credits",
        free_tier="Free ($0, 5 daily build credits capped around 30/month, default domain publishing)",
        paid_tiers=["Pro (starts at $25/mo, 100+ credits)", "Business (starts at $50/mo)", "Enterprise (Custom)"],
        documented_limitations=[
            "Optimized tightly around React/Vite + Supabase/Lovable Cloud; arbitrary non-JS backend runtimes require custom hosting",
            "Complex multi-turn refactors consume workspace credits rapidly"
        ],
        description="Full-stack AI app builder combining React/Vite generation with Lovable Cloud/Supabase backend hosting and two-way GitHub sync.",
        source_url="https://lovable.dev/pricing",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
        criteria_scores={
            "full_stack_backend": 0.96,
            "frontend_ui_quality": 0.93,
            "deployment_hosting": 0.94,
            "code_export_github": 0.96,
            "autonomous_iteration": 0.93,
            "pricing_accessibility": 0.87
        },
        criteria_rationales={
            "full_stack_backend": "Automated Postgres schema, Auth, RLS, Edge Functions, and Lovable Cloud backend.",
            "frontend_ui_quality": "High UI consistency on Vite + shadcn/ui.",
            "deployment_hosting": "Integrated Lovable Cloud deployment + custom domains.",
            "code_export_github": "Two-way GitHub PR/commit sync.",
            "autonomous_iteration": "Visual DOM click-to-edit + automated error capture.",
            "pricing_accessibility": "Starts at $25/mo Pro with unlimited collaborators on workspace pricing."
        },
        score_basis="manual_rubric_heuristic_evaluation",
        unverified_fields=[]
    ),
    "replit-agent": AppBuilderMetadata(
        product_id="replit-agent",
        display_name="Replit",
        vendor="Replit",
        category=ProductCategory.APP_BUILDER,
        availability=ProductAvailability.GENERALLY_AVAILABLE,
        primary_stacks=["Python (FastAPI, Flask, Django)", "Node.js (Express, Next.js)", "Go", "Rust", "React", "PostgreSQL"],
        supported_backends=["Full native cloud Linux backend execution", "FastAPI / Django / Express servers", "Background workers"],
        database_auth_support=["Native Replit PostgreSQL database", "Replit Auth", "Secret management", "Persistent cloud storage"],
        deployment_options=["1-click .replit.app hosting", "Autoscale cloud deployments", "Custom domains", "Scheduled/background workers"],
        github_integration="Full git version control, import/export to GitHub, GitLab, and Bitbucket",
        source_code_export="100% full project file download, standard language runtimes without proprietary frameworks",
        key_capabilities=[
            "Autonomous Replit Agent planning, scaffolding, dependency install, and deployment",
            "Full cloud Linux container with persistent terminal and package managers",
            "Multi-language backend support beyond JavaScript/Node.js",
            "Integrated PostgreSQL database with automatic environment provisioning",
            "Real-time multiplayer collaborative coding"
        ],
        supported_models=["Replit Agent (Claude, GPT, Replit proprietary code/planning models)"],
        pricing_tier_summary="Starter Free ($0); Core ($20/mo or $18/mo annual); Pro ($100/mo or $90/mo annual); Enterprise (Custom)",
        pricing_model="freemium_subscription",
        free_tier="Starter Free ($0, minimal daily agent usage and single published app slot)",
        paid_tiers=["Core ($20/mo or $18/mo billed annually)", "Pro ($100/mo or $90/mo annual)", "Enterprise (Custom)"],
        documented_limitations=[
            "Agent checkpoints and compute/database usage overages draw down monthly AI credits quickly on large builds",
            "Starter free tier sleeps deployments when idle and caps active published apps"
        ],
        description="Cloud IDE and autonomous Replit Agent platform supporting multi-language backends, PostgreSQL, and autoscale hosting.",
        source_url="https://replit.com/pricing",
        verification_date="2026-12-02",
        last_audit_date="2026-12-02",
        criteria_scores={
            "full_stack_backend": 0.98,
            "frontend_ui_quality": 0.85,
            "deployment_hosting": 0.96,
            "code_export_github": 0.94,
            "autonomous_iteration": 0.94,
            "pricing_accessibility": 0.88
        },
        criteria_rationales={
            "full_stack_backend": "Full Linux container supporting Python, Go, Rust, Node.js, Postgres, and workers.",
            "frontend_ui_quality": "Capable UI generation, slightly less specialized design polish than v0.",
            "deployment_hosting": "Built-in autoscale/reserved VM hosting on .replit.app.",
            "code_export_github": "Standard Git + downloadable standard files.",
            "autonomous_iteration": "Replit Agent runs tests, installs system packages, and checks browser preview autonomously.",
            "pricing_accessibility": "$20/mo Core ($18 annual) includes monthly credits and 5 collaborators."
        },
        score_basis="manual_rubric_heuristic_evaluation",
        unverified_fields=[]
    )
}


class ModelRegistry:
    """
    Manages metadata across Foundation Models, IDE Assistants, and AI App Builders.
    Maintains strict category separation and lifecycle eligibility.
    """

    MODEL_ALIASES: Dict[str, str] = {
        "grok-4-7": "grok-4.7",
        "grok-4-6": "grok-4.6",
        "grok-4-3": "grok-4.3",
        "grok-4-20": "grok-4.20",
        "gemini-3.1-pro": "gemini-3.1-pro-preview",
        "deepseek-v4-pro-0813": "deepseek-v4-pro",
        "deepseek-v4.1-flash-1017": "deepseek-flash",
    }

    def __init__(self):
        self._models: Dict[str, ModelMetadata] = dict(DEFAULT_MODELS)
        self._ides: Dict[str, IDEProductMetadata] = dict(DEFAULT_IDES)
        self._app_builders: Dict[str, AppBuilderMetadata] = dict(DEFAULT_APP_BUILDERS)
        self._alias_map: Dict[str, str] = {k.lower(): v for k, v in self.MODEL_ALIASES.items()}
        for m in self._models.values():
            if m.api_model_id and m.api_model_id.lower() != m.model_id.lower():
                self._alias_map.setdefault(m.api_model_id.lower(), m.model_id)
            for alias in getattr(m, "aliases", []):
                self._alias_map.setdefault(alias.lower(), m.model_id)

    def _resolve_model_id(self, model_id: str) -> str:
        low = model_id.strip().lower()
        return self._alias_map.get(low, model_id)

    def get_model(self, item_id: str) -> Optional[Union[ModelMetadata, IDEProductMetadata, AppBuilderMetadata]]:
        """Retrieves an item by ID across all categories, resolving aliases."""
        canonical_id = self._resolve_model_id(item_id)
        if canonical_id in self._models:
            return self._models[canonical_id]
        if canonical_id in self._ides:
            return self._ides[canonical_id]
        if canonical_id in self._app_builders:
            return self._app_builders[canonical_id]
        return None

    def get_foundation_model(self, model_id: str) -> Optional[ModelMetadata]:
        """Retrieves a foundation model by ID regardless of lifecycle status, resolving aliases."""
        canonical_id = self._resolve_model_id(model_id)
        return self._models.get(canonical_id)

    def get_ide(self, product_id: str) -> Optional[IDEProductMetadata]:
        """Retrieves an IDE assistant by ID."""
        return self._ides.get(product_id)

    def get_app_builder(self, product_id: str) -> Optional[AppBuilderMetadata]:
        """Retrieves an AI app builder by ID."""
        return self._app_builders.get(product_id)

    def list_models(
        self,
        category: Optional[ProductCategory] = None,
        provider: Optional[str] = None,
        include_deprecated: bool = False,
        include_preview: bool = False,
        lifecycle_status: Optional[LifecycleStatus] = None
    ) -> List[ModelMetadata]:
        """
        Lists foundation models with lifecycle eligibility filtering.
        By default (include_deprecated=False, include_preview=False), returns ONLY verified ACTIVE models.
        Retired, deprecated, preview, and unverified models are strictly excluded by default.
        Preview models are included only when include_preview=True.
        Historical models are included only when include_deprecated=True.
        """
        models = list(self._models.values())
        if provider:
            models = [m for m in models if m.provider.lower() == provider.lower()]

        if lifecycle_status is not None:
            models = [m for m in models if m.lifecycle_status == lifecycle_status]
        elif include_deprecated:
            if not include_preview:
                models = [m for m in models if m.lifecycle_status != LifecycleStatus.PREVIEW]
        else:
            # Default recommendation pool: strictly eligible ACTIVE (and optionally PREVIEW) models
            models = [
                m for m in models
                if self.is_model_eligible(m.model_id, ProductCategory.FOUNDATION_MODEL, include_preview=include_preview)
            ]

        return models

    def list_active_models(self) -> List[ModelMetadata]:
        """Returns verified active GA foundation models eligible for default recommendations."""
        return [
            m for m in self._models.values()
            if self.is_model_eligible(m.model_id, ProductCategory.FOUNDATION_MODEL, include_preview=False)
        ]

    def list_preview_models(self) -> List[ModelMetadata]:
        """Returns preview models."""
        return [m for m in self._models.values() if m.lifecycle_status == LifecycleStatus.PREVIEW]

    def list_historical_models(self) -> List[ModelMetadata]:
        """Returns historical retired/deprecated models."""
        return [
            m for m in self._models.values()
            if m.lifecycle_status in {LifecycleStatus.DEPRECATED, LifecycleStatus.RETIRED, LifecycleStatus.UNVERIFIED}
        ]

    def list_ides(self, include_discontinued: bool = False) -> List[IDEProductMetadata]:
        """Lists IDE coding assistants with availability filtering."""
        ides = list(self._ides.values())
        if not include_discontinued:
            ides = [
                i for i in ides
                if i.availability in {ProductAvailability.GENERALLY_AVAILABLE, ProductAvailability.PUBLIC_BETA}
            ]
        return ides

    def list_app_builders(self, include_discontinued: bool = False) -> List[AppBuilderMetadata]:
        """Lists AI app builders with availability filtering."""
        builders = list(self._app_builders.values())
        if not include_discontinued:
            builders = [
                b for b in builders
                if b.availability in {ProductAvailability.GENERALLY_AVAILABLE, ProductAvailability.PUBLIC_BETA}
            ]
        return builders

    def is_model_eligible(
        self,
        item_id: str,
        category: ProductCategory = ProductCategory.FOUNDATION_MODEL,
        include_preview: bool = False
    ) -> bool:
        """
        Checks if an item is eligible for the default recommendation pool.
        Foundation models must be ACTIVE (or PREVIEW if include_preview=True), verified, with known non-stale pricing.
        Retired, deprecated, and unverified models are strictly excluded.
        Products must be GENERALLY_AVAILABLE or PUBLIC_BETA.
        """
        if category == ProductCategory.FOUNDATION_MODEL:
            m = self.get_foundation_model(item_id)
            if not m:
                return False
            # Reject if retired, deprecated, or unverified
            if m.lifecycle_status in {LifecycleStatus.RETIRED, LifecycleStatus.DEPRECATED, LifecycleStatus.UNVERIFIED}:
                return False
            # If preview, reject unless include_preview is True
            if m.lifecycle_status == LifecycleStatus.PREVIEW:
                if not include_preview:
                    return False
            elif m.lifecycle_status != LifecycleStatus.ACTIVE:
                return False

            # Reject if critical fields are unverified
            if getattr(m, "unverified_fields", []):
                critical = {"model_id", "pricing", "context_window", "api_endpoint", "public_pricing"}
                if any(f in critical for f in m.unverified_fields):
                    return False
            # Reject if pricing is unknown, stale, or missing
            if not m.pricing.is_known or m.pricing.is_stale:
                return False
            if m.pricing.input_cost_per_m is None or m.pricing.output_cost_per_m is None:
                return False
            return True

        elif category == ProductCategory.IDE_ASSISTANT:
            ide = self.get_ide(item_id)
            if not ide:
                return False
            return ide.availability in {ProductAvailability.GENERALLY_AVAILABLE, ProductAvailability.PUBLIC_BETA}

        elif category == ProductCategory.APP_BUILDER:
            builder = self.get_app_builder(item_id)
            if not builder:
                return False
            return builder.availability in {ProductAvailability.GENERALLY_AVAILABLE, ProductAvailability.PUBLIC_BETA}

        return False

    def register_model(self, model: ModelMetadata) -> None:
        """Registers or overwrites a foundation model (and its aliases) in the registry."""
        self._models[model.model_id] = model
        if model.api_model_id and model.api_model_id.lower() != model.model_id.lower():
            self._alias_map[model.api_model_id.lower()] = model.model_id
        for alias in getattr(model, "aliases", []):
            self._alias_map[alias.lower()] = model.model_id

    def register_ide(self, ide: IDEProductMetadata) -> None:
        """Registers or overwrites an IDE assistant in the registry."""
        self._ides[ide.product_id] = ide

    def register_app_builder(self, builder: AppBuilderMetadata) -> None:
        """Registers or overwrites an App Builder in the registry."""
        self._app_builders[builder.product_id] = builder


# Singleton registry instance
registry = ModelRegistry()
