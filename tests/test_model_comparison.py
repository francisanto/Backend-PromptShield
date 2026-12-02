"""
PromptShield AI — Test Suite for Multi-Category Comparison, Freshness Audit & Lifecycle Verification.
=====================================================================================================
Tests:
1. Model Registry & Strict Lifecycle Eligibility (Active vs Deprecated/Retired).
2. Deep Audit of Target Models (gpt-4o, o1, o3-mini, gemini-2.0-flash, gemini-2.5, claude-3-7-sonnet, grok-3).
3. Stale Pricing and Unverified Metadata Rejection.
4. Category Separation: Foundation Models, IDE Assistants, and AI App Builders.
5. Local Tokenizer Adapters (Exact tiktoken vs Calibrated Heuristic estimates).
6. Published Pricing & Cost Calculations (No zero-cost fabrication).
7. Multi-Criteria Ranking (WSM and TOPSIS) with Missing Value Handling.
8. IDE and App Builder Multi-Criteria Ranking.
9. Lifecycle Filtering Enforcement (Default vs Historical Access).
10. Consistency between GET /models and POST /compare-models.
11. Provenance Compliance & Absence of Fabricated Metrics.
12. FastAPI Endpoints for all categories, specific lookups, and error conditions.
13. Strict 100% Offline Operation: Outbound networking blocked to guarantee zero provider API calls.
"""

import math
from pathlib import Path
import socket
import sys
from unittest.mock import patch

# Add project root to sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pytest
from fastapi.testclient import TestClient

from main import app
from analyzers.model_comparison import (
    registry,
    LifecycleStatus,
    ProductCategory,
    ProductAvailability,
    ModelPricing,
    ModelMetadata,
    IDEProductMetadata,
    AppBuilderMetadata,
    get_tokenizer_adapter,
    OpenAITokenizerAdapter,
    GeminiTokenizerAdapter,
    ClaudeTokenizerAdapter,
    feature_extractor,
    task_classifier,
    calculate_model_cost,
    calculate_suitability,
    RankingMethod,
    RankingPreset,
    rank_models,
    comparison_engine
)
from analyzers.model_comparison.ranker import (
    CandidateEvaluation,
    validate_and_normalize_weights,
    rank_models_weighted_sum,
    rank_models_topsis,
    rank_products
)
from analyzers.model_comparison.tokenizer_adapters import (
    UnsupportedTokenizerAdapter,
    GrokTokenizerAdapter,
    DeepSeekTokenizerAdapter
)


@pytest.fixture
def client():
    return TestClient(app)


# ---------------------------------------------------------------------------
# 1. Model Registry & Strict Lifecycle Tests
# ---------------------------------------------------------------------------

def test_model_registry_coverage_and_lifecycle():
    # 1. Default recommendation pool excludes deprecated, retired, preview, and unverified models
    active_models = registry.list_models(include_deprecated=False)
    assert len(active_models) == 24, f"Expected exactly 24 active models, found {len(active_models)}"
    assert all(m.lifecycle_status == LifecycleStatus.ACTIVE for m in active_models)
    assert all(registry.is_model_eligible(m.model_id) for m in active_models)

    # Verify modern active models across 5 providers (audited 2026-12-02)
    active_ids = {m.model_id for m in active_models}

    # OpenAI (6 verified active models)
    assert "gpt-6.2-astra" in active_ids
    assert "gpt-6.2-sol" in active_ids
    assert "gpt-6-astra" in active_ids
    assert "gpt-6-sol" in active_ids
    assert "gpt-6-luna" in active_ids
    assert "gpt-4.1" in active_ids

    # Google (8 verified active models)
    assert "gemini-4-carbon" in active_ids
    assert "gemini-4-argon" in active_ids
    assert "gemini-4-neon" in active_ids
    assert "gemini-4-hydrogen" in active_ids
    assert "gemini-3.8-flash" in active_ids
    assert "gemini-3.7-flash" in active_ids
    assert "gemini-3.6-flash" in active_ids
    assert "gemini-3.5-flash-lite" in active_ids

    # Anthropic (4 verified active models)
    assert "claude-fable-5-2" in active_ids
    assert "claude-opus-5-5" in active_ids
    assert "claude-sonnet-5-5" in active_ids
    assert "claude-haiku-5-5" in active_ids

    # xAI (4 verified active models)
    assert "grok-4.7" in active_ids
    assert "grok-4.6" in active_ids
    assert "grok-4.3" in active_ids
    assert "grok-4.20" in active_ids

    # DeepSeek (2 verified active models)
    assert "deepseek-v4-pro" in active_ids
    assert "deepseek-flash" in active_ids

    # Deprecated/retired models MUST NOT be active
    for excluded_id in [
        "gemini-1.0-pro", "gemini-1.5-pro", "gemini-1.5-flash",
        "gemini-2.0-flash", "gemini-2.5-pro", "gemini-2.5-flash", "gemini-3.5-flash",
        "gpt-4o", "gpt-4o-mini", "o1", "gpt-5", "gpt-5-mini", "gpt-5.5", "gpt-5.5-pro",
        "claude-3-7-sonnet", "claude-fable-5-1", "grok-3", "grok-3-mini",
        "deepseek-reasoner", "deepseek-chat",
    ]:
        assert excluded_id not in active_ids

    # 2. Including deprecated/retired/preview exposes full historical catalogue
    all_models = registry.list_models(include_deprecated=True)
    assert len(all_models) >= 50, f"Expected at least 50 total models, found {len(all_models)}"

    providers = {m.provider for m in all_models}
    assert {"openai", "google", "anthropic", "xai", "deepseek"}.issubset(providers)


# ---------------------------------------------------------------------------
# 2. Audit Target Models Lifecycle & Provenance Verification
# ---------------------------------------------------------------------------

def test_audit_target_models_lifecycle_and_provenance():
    """
    Validates lifecycle status, exact IDs, verified pricing (as of 2026-12-02), and eligibility.
    """
    ga_targets = [
        ("gpt-6.2-astra", 1_050_000, 8.00, 40.00),
        ("gpt-6.2-sol", 1_050_000, 2.00, 10.00),
        ("gpt-6-astra", 1_050_000, 10.00, 50.00),
        ("gpt-6-sol", 1_050_000, 2.00, 10.00),
        ("gpt-6-luna", 1_050_000, 0.10, 0.50),
        ("gpt-4.1", 1_047_576, 2.00, 8.00),
        ("gemini-4-carbon", 1_048_576, 4.00, 20.00),
        ("gemini-4-argon", 1_048_576, 4.00, 20.00),
        ("gemini-4-neon", 1_048_576, 3.00, 15.00),
        ("gemini-4-hydrogen", 1_048_576, 1.50, 7.50),
        ("gemini-3.8-flash", 1_048_576, 0.75, 3.75),
        ("gemini-3.7-flash", 1_048_576, 0.75, 3.75),
        ("gemini-3.6-flash", 1_048_576, 0.75, 3.75),
        ("gemini-3.5-flash-lite", 1_048_576, 0.30, 2.50),
        ("claude-fable-5-2", 1_000_000, 8.00, 40.00),
        ("claude-opus-5-5", 1_000_000, 4.00, 20.00),
        ("claude-sonnet-5-5", 1_000_000, 2.00, 10.00),
        ("claude-haiku-5-5", 1_000_000, 0.10, 0.50),
        ("grok-4.7", 500_000, 2.00, 6.00),
        ("grok-4.6", 500_000, 2.00, 6.00),
        ("grok-4.3", 1_000_000, 1.25, 2.50),
        ("grok-4.20", 1_000_000, 1.25, 2.50),
        ("deepseek-v4-pro", 1_000_000, 0.66, 1.98),
        ("deepseek-flash", 1_000_000, 0.15, 0.60),
    ]

    for model_id, expected_ctx, exp_in_cost, exp_out_cost in ga_targets:
        m = registry.get_foundation_model(model_id)
        assert m is not None, f"Model '{model_id}' must exist in catalogue"
        assert m.lifecycle_status == LifecycleStatus.ACTIVE, f"Model '{model_id}' must be ACTIVE"
        assert registry.is_model_eligible(model_id) is True, f"Model '{model_id}' must be eligible"
        assert m.api_model_id == model_id
        assert m.last_verified_at == "2026-12-02"
        assert m.context_window_tokens == expected_ctx
        assert m.pricing.input_cost_per_m == exp_in_cost
        assert m.pricing.output_cost_per_m == exp_out_cost
        assert m.pricing.is_known is True
        assert m.pricing.is_stale is False

    # Excluded targets: preview, deprecated, or retired
    excluded_targets = [
        ("gemini-3.1-pro-preview", LifecycleStatus.PREVIEW),
        ("gemini-2.5-pro", LifecycleStatus.RETIRED),
        ("gemini-2.5-flash", LifecycleStatus.RETIRED),
        ("gemini-3.5-flash", LifecycleStatus.DEPRECATED),
        ("gpt-5.5", LifecycleStatus.DEPRECATED),
        ("gpt-5.5-pro", LifecycleStatus.DEPRECATED),
        ("gpt-5", LifecycleStatus.DEPRECATED),
        ("gpt-5-mini", LifecycleStatus.DEPRECATED),
        ("claude-fable-5-1", LifecycleStatus.DEPRECATED),
        ("grok-3", LifecycleStatus.RETIRED),
        ("grok-3-mini", LifecycleStatus.RETIRED),
        ("deepseek-chat", LifecycleStatus.RETIRED),
        ("deepseek-reasoner", LifecycleStatus.RETIRED),
        ("gemini-1.5-pro", LifecycleStatus.RETIRED),
        ("gemini-1.5-flash", LifecycleStatus.RETIRED),
        ("gemini-1.0-pro", LifecycleStatus.RETIRED),
        ("gemini-2.0-flash", LifecycleStatus.RETIRED),
        ("gpt-4o", LifecycleStatus.RETIRED),
        ("claude-3-7-sonnet", LifecycleStatus.RETIRED),
        ("gpt-4-turbo", LifecycleStatus.DEPRECATED),
        ("gpt-3.5-turbo", LifecycleStatus.RETIRED),
    ]

    for model_id, expected_status in excluded_targets:
        m = registry.get_foundation_model(model_id)
        assert m is not None, f"Target '{model_id}' must exist in full catalogue"
        assert m.lifecycle_status == expected_status
        assert registry.is_model_eligible(model_id) is False, (
            f"Target '{model_id}' ({expected_status}) must NOT be eligible for default rankings"
        )


def test_gemini_1x_exclusion_from_default_listings():
    """Regression test: Gemini 1.x models must NEVER appear in active default listings or rankings."""
    active_models = registry.list_models(include_deprecated=False)
    active_ids = {m.model_id for m in active_models}
    assert "gemini-1.0-pro" not in active_ids
    assert "gemini-1.5-pro" not in active_ids
    assert "gemini-1.5-flash" not in active_ids

    # Must be in historical catalogue marked as retired
    historical = registry.list_historical_models()
    hist_ids = {m.model_id for m in historical}
    assert "gemini-1.0-pro" in hist_ids
    assert "gemini-1.5-pro" in hist_ids
    assert "gemini-1.5-flash" in hist_ids

    assert registry.get_foundation_model("gemini-1.5-pro").lifecycle_status == LifecycleStatus.RETIRED
    assert registry.is_model_eligible("gemini-1.5-pro") is False


def test_preview_opt_in_behavior():
    """Regression test: Preview models must be excluded by default and only included on explicit opt-in."""
    # Default: preview models excluded
    default_models = registry.list_models(include_deprecated=False, include_preview=False)
    default_ids = {m.model_id for m in default_models}
    assert "gemini-3.1-pro-preview" not in default_ids
    assert registry.is_model_eligible("gemini-3.1-pro-preview", include_preview=False) is False

    # Explicit opt-in: verified preview models become eligible
    preview_models = registry.list_models(include_deprecated=False, include_preview=True)
    preview_ids = {m.model_id for m in preview_models}
    assert "gemini-3.1-pro-preview" in preview_ids
    assert registry.is_model_eligible("gemini-3.1-pro-preview", include_preview=True) is True

    # Unverified models with missing pricing remain ineligible even with include_preview=True
    assert registry.is_model_eligible("gemini-2.5-pro", include_preview=True) is False
    assert registry.is_model_eligible("grok-3", include_preview=True) is False


def test_exact_model_ids_and_pricing_freshness():
    """Regression test: All 24 active GA models have exact IDs, non-zero pricing, and 2026-12-02 audit dates."""
    active_models = registry.list_active_models()
    assert len(active_models) == 24
    for m in active_models:
        assert m.pricing.is_known is True
        assert m.pricing.input_cost_per_m is not None and m.pricing.input_cost_per_m > 0
        assert m.pricing.output_cost_per_m is not None and m.pricing.output_cost_per_m > 0
        assert m.pricing.is_stale is False
        assert m.context_window_tokens >= 64000
        assert m.last_audit_date == "2026-12-02"
        assert m.last_verified_at == "2026-12-02"
        assert m.source_url.startswith("https://")


def test_both_model_comparison_stages_and_deltas():
    """Regression test: Compare prompt across original and optimized stages, verifying delta metrics."""
    orig_prompt = "Write a basic Python function to upload user avatars to AWS S3."
    opt_prompt = (
        "Write a robust, production-ready Python function to upload user avatars to AWS S3. "
        "Validate content types (PNG/JPEG only), enforce a 5MB size limit, generate secure UUID keys, "
        "and handle botocore ClientError exceptions gracefully."
    )

    orig_report = comparison_engine.compare_prompt(orig_prompt, category=ProductCategory.FOUNDATION_MODEL)
    opt_report = comparison_engine.compare_prompt(opt_prompt, category=ProductCategory.FOUNDATION_MODEL)

    assert len(orig_report.ranked_models) == 24
    assert len(opt_report.ranked_models) == 24

    orig_top = orig_report.ranked_models[0]
    opt_top = opt_report.ranked_models[0]

    # Verify deltas can be computed properly
    tok_delta = opt_top.token_count - orig_top.token_count
    cost_delta = (opt_top.estimated_cost_usd or 0.0) - (orig_top.estimated_cost_usd or 0.0)
    assert tok_delta > 0, "Optimized prompt must have higher token count due to guardrails"
    assert cost_delta >= 0, "Optimized prompt cost delta must be non-negative"


# ---------------------------------------------------------------------------
# 3. Stale Pricing and Unverified Rejection Tests
# ---------------------------------------------------------------------------

def test_stale_pricing_and_unverified_exclusion():
    # 1. Model with stale pricing is excluded from default recommendation pool
    stale_model = ModelMetadata(
        model_id="test-stale-pricing-model",
        display_name="Test Stale Model",
        provider="openai",
        family="test",
        context_window_tokens=128000,
        max_output_tokens=4096,
        pricing=ModelPricing(
            input_cost_per_m=1.0,
            output_cost_per_m=2.0,
            is_stale=True  # Stale pricing flag
        ),
        tokenizer_name="cl100k_base",
        lifecycle_status=LifecycleStatus.ACTIVE
    )
    registry.register_model(stale_model)
    try:
        assert registry.is_model_eligible("test-stale-pricing-model") is False
        active_list = [m.model_id for m in registry.list_models(include_deprecated=False)]
        assert "test-stale-pricing-model" not in active_list
    finally:
        if "test-stale-pricing-model" in registry._models:
            del registry._models["test-stale-pricing-model"]

    # 2. Model with unverified lifecycle is excluded from default recommendation pool
    unverified_model = ModelMetadata(
        model_id="test-unverified-model",
        display_name="Test Unverified Model",
        provider="anthropic",
        family="test",
        context_window_tokens=128000,
        max_output_tokens=4096,
        pricing=ModelPricing(input_cost_per_m=1.0, output_cost_per_m=2.0),
        tokenizer_name="cl100k_base",
        lifecycle_status=LifecycleStatus.UNVERIFIED
    )
    registry.register_model(unverified_model)
    try:
        assert registry.is_model_eligible("test-unverified-model") is False
        active_list = [m.model_id for m in registry.list_models(include_deprecated=False)]
        assert "test-unverified-model" not in active_list
    finally:
        if "test-unverified-model" in registry._models:
            del registry._models["test-unverified-model"]


# ---------------------------------------------------------------------------
# 4. Category Separation & Product Catalogues
# ---------------------------------------------------------------------------

def test_category_separation_and_catalogues():
    # 1. Foundation models do not contain IDEs or App Builders
    f_models = registry.list_models()
    f_ids = {m.model_id for m in f_models}
    assert "cursor" not in f_ids
    assert "v0-dev" not in f_ids

    # 2. IDE catalogue contains verified coding assistants
    ides = registry.list_ides()
    assert len(ides) == 4
    ide_ids = {i.product_id for i in ides}
    assert "cursor" in ide_ids
    assert "windsurf" in ide_ids
    assert "github-copilot" in ide_ids
    assert "google-antigravity" in ide_ids
    assert all(i.category == ProductCategory.IDE_ASSISTANT for i in ides)
    assert all(i.availability == ProductAvailability.GENERALLY_AVAILABLE for i in ides)
    assert all(i.last_audit_date == "2026-12-02" for i in ides)
    assert all(i.score_basis == "manual_rubric_heuristic_evaluation" for i in ides)
    assert all(len(i.documented_capabilities) > 0 for i in ides)
    assert all(len(i.criteria_rationales) > 0 for i in ides)

    # 3. App Builder catalogue contains verified platforms
    builders = registry.list_app_builders()
    assert len(builders) == 4
    builder_ids = {b.product_id for b in builders}
    assert "v0-dev" in builder_ids
    assert "bolt-new" in builder_ids
    assert "lovable-dev" in builder_ids
    assert "replit-agent" in builder_ids
    assert all(b.category == ProductCategory.APP_BUILDER for b in builders)
    assert all(b.availability == ProductAvailability.GENERALLY_AVAILABLE for b in builders)
    assert all(b.last_audit_date == "2026-12-02" for b in builders)
    assert all(b.score_basis == "manual_rubric_heuristic_evaluation" for b in builders)

    # 4. Product eligibility checks
    assert registry.is_model_eligible("cursor", category=ProductCategory.IDE_ASSISTANT) is True
    assert registry.is_model_eligible("cursor", category=ProductCategory.FOUNDATION_MODEL) is False
    assert registry.is_model_eligible("v0-dev", category=ProductCategory.APP_BUILDER) is True
    assert registry.is_model_eligible("v0-dev", category=ProductCategory.FOUNDATION_MODEL) is False


# ---------------------------------------------------------------------------
# 5. Local Tokenizer Adapters Tests (Exact vs Approximate vs Unsupported)
# ---------------------------------------------------------------------------

def test_tokenizer_adapters_accuracy_and_provenance():
    test_prompt = (
        "Write a Python function to implement quicksort with in-place partitioning "
        "and explain its asymptotic time complexity."
    )

    openai_tok = get_tokenizer_adapter("gpt-6.2-astra")
    gemini_tok = get_tokenizer_adapter("gemini-3.8-flash")
    claude_tok = get_tokenizer_adapter("claude-sonnet-5-5")
    grok_tok = get_tokenizer_adapter("grok-4.7")
    deepseek_tok = get_tokenizer_adapter("deepseek-v4-pro")

    # OpenAI exact count via tiktoken
    res_openai = openai_tok.count_tokens(test_prompt)
    assert res_openai.is_exact is True
    assert res_openai.token_count_method == "exact"
    assert res_openai.token_count_confidence == 1.0
    assert res_openai.fallback_used is False
    assert res_openai.error_message is None
    assert res_openai.tokenizer_name == "o200k_base"
    assert res_openai.token_count > 0
    assert res_openai.token_count_disclaimer != ""

    # Google Gemini approximate offline count (confidence=None because unvalidated offline)
    res_gemini = gemini_tok.count_tokens(test_prompt)
    assert res_gemini.is_exact is False
    assert res_gemini.token_count_method == "approximate"
    assert res_gemini.token_count_confidence is None
    assert "countTokens" in res_gemini.official_api_method
    assert "approximate" in res_gemini.token_count_disclaimer.lower()

    # Anthropic Claude approximate count
    res_claude = claude_tok.count_tokens(test_prompt)
    assert res_claude.is_exact is False
    assert res_claude.token_count_method == "approximate"
    assert res_claude.token_count_confidence is None
    assert "count_tokens" in res_claude.official_api_method
    assert "approximate" in res_claude.token_count_disclaimer.lower()

    # xAI Grok approximate count
    res_grok = grok_tok.count_tokens(test_prompt)
    assert res_grok.is_exact is False
    assert res_grok.token_count_method == "approximate"
    assert res_grok.token_count_confidence is None
    assert "tokenize-text" in res_grok.official_api_method

    # DeepSeek approximate count
    res_ds = deepseek_tok.count_tokens(test_prompt)
    assert res_ds.is_exact is False
    assert res_ds.token_count_method == "approximate"
    assert res_ds.token_count_confidence is None
    assert "AutoTokenizer" in res_ds.official_api_method

    # Unsupported adapter fallback
    unsupported = get_tokenizer_adapter("unknown-custom-architecture-99")
    assert isinstance(unsupported, UnsupportedTokenizerAdapter)
    res_unsup = unsupported.count_tokens(test_prompt)
    assert res_unsup.token_count_method == "unsupported"
    assert res_unsup.token_count_confidence is None
    assert res_unsup.fallback_used is True
    assert res_unsup.error_message is not None


# ---------------------------------------------------------------------------
# 6. Pricing & Cost Calculations (No zero-cost fabrication)
# ---------------------------------------------------------------------------

def test_cost_calculation_freshness_and_explicit_status():
    m = registry.get_foundation_model("gpt-6.2-sol")
    assert m is not None

    cost = calculate_model_cost(model=m, input_tokens=1000, estimated_output_tokens=500)
    assert cost.pricing_status == "known"
    assert cost.is_estimate is True
    assert cost.input_cost_usd is not None
    assert cost.output_cost_usd is not None
    assert cost.total_estimated_cost_usd is not None
    assert cost.total_estimated_cost_usd > 0
    assert cost.pricing_effective_date == "2026-11-17"
    assert cost.pricing_source_url.startswith("https://")
    assert len(cost.assumptions) >= 1
    assert len(cost.limitations) >= 1

    # Unpriced model handling
    unpriced = ModelMetadata(
        model_id="unpriced-test-model",
        display_name="Unpriced Model",
        provider="custom",
        family="custom",
        context_window_tokens=128000,
        max_output_tokens=4096,
        pricing=ModelPricing(input_cost_per_m=None, output_cost_per_m=None, is_known=False),
        tokenizer_name="cl100k_base"
    )
    cost_unpriced = calculate_model_cost(model=unpriced, input_tokens=1000, estimated_output_tokens=500)
    assert cost_unpriced.pricing_status == "unknown"
    assert cost_unpriced.total_estimated_cost_usd is None
    assert cost_unpriced.is_estimate is True


# ---------------------------------------------------------------------------
# 7. Multi-Criteria Ranking: Foundation Models
# ---------------------------------------------------------------------------

def test_foundation_model_ranking_wsm_and_topsis():
    test_prompt = "Build a scalable REST API in FastAPI with PostgreSQL, Redis caching, and Docker support."

    # 1. Test Weighted Sum Ranking
    report_wsm = comparison_engine.compare_prompt(
        prompt=test_prompt,
        category=ProductCategory.FOUNDATION_MODEL,
        method=RankingMethod.WEIGHTED_SUM,
        preset=RankingPreset.BALANCED
    )

    assert report_wsm.category == "foundation_model"
    assert report_wsm.ranking_method == "weighted_sum"
    assert len(report_wsm.ranked_models) == 24
    assert all(r.lifecycle_status == "active" for r in report_wsm.ranked_models)
    assert all(r.score_type == "heuristic_recommendation_score" for r in report_wsm.ranked_models)

    # Strictly monotonic sequential ranks
    ranks_wsm = [r.rank for r in report_wsm.ranked_models]
    assert ranks_wsm == list(range(1, 25))

    # Descending scores
    scores_wsm = [r.score for r in report_wsm.ranked_models]
    assert scores_wsm == sorted(scores_wsm, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores_wsm)

    # 2. Test TOPSIS Ranking
    report_topsis = comparison_engine.compare_prompt(
        prompt=test_prompt,
        category=ProductCategory.FOUNDATION_MODEL,
        method=RankingMethod.TOPSIS,
        preset=RankingPreset.BALANCED
    )

    assert report_topsis.ranking_method == "topsis"
    ranks_topsis = [r.rank for r in report_topsis.ranked_models]
    assert ranks_topsis == list(range(1, 25))

    # 3. Cost-optimized preset favors affordable models
    report_cost = comparison_engine.compare_prompt(
        prompt=test_prompt,
        category=ProductCategory.FOUNDATION_MODEL,
        preset=RankingPreset.COST_OPTIMIZED
    )
    top_cost_model = report_cost.ranked_models[0].model_id
    assert top_cost_model in ["gpt-6-luna", "claude-haiku-5-5", "deepseek-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash"]

    # 4. Quality-optimized preset favors frontier models
    report_quality = comparison_engine.compare_prompt(
        prompt=test_prompt,
        category=ProductCategory.FOUNDATION_MODEL,
        preset=RankingPreset.QUALITY_OPTIMIZED
    )
    top_quality_model = report_quality.ranked_models[0].model_id
    assert top_quality_model in [
        "deepseek-v4-pro", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6-astra",
        "claude-fable-5-2", "claude-opus-5-5", "claude-sonnet-5-5",
        "gemini-4-carbon", "gemini-4-argon", "grok-4.7"
    ]


# ---------------------------------------------------------------------------
# 8. Missing Price Penalty in Ranking Tests
# ---------------------------------------------------------------------------

def test_missing_price_penalty_in_ranking():
    """
    Ensures models with missing or unverified pricing receive maximum cost penalties
    and are never treated as free or lowest cost.
    """
    candidates = [
        CandidateEvaluation(
            model_id="known-expensive",
            display_name="Known Expensive",
            provider="openai",
            token_count=100,
            token_count_method="exact",
            suitability_score=0.90,
            total_cost_usd=0.05,
            input_cost_usd=0.01,
            output_cost_usd=0.04,
            context_window_tokens=128000,
            pricing_status="known"
        ),
        CandidateEvaluation(
            model_id="known-cheap",
            display_name="Known Cheap",
            provider="google",
            token_count=100,
            token_count_method="approximate",
            suitability_score=0.88,
            total_cost_usd=0.0005,
            input_cost_usd=0.0001,
            output_cost_usd=0.0004,
            context_window_tokens=128000,
            pricing_status="known"
        ),
        CandidateEvaluation(
            model_id="unpriced-model",
            display_name="Unpriced Model",
            provider="custom",
            token_count=100,
            token_count_method="approximate",
            suitability_score=0.89,
            total_cost_usd=None,
            input_cost_usd=None,
            output_cost_usd=None,
            context_window_tokens=128000,
            pricing_status="unknown"
        )
    ]

    # In WSM:
    ranked_wsm = rank_models_weighted_sum(candidates, weights={"suitability": 0.3, "cost": 0.6, "context": 0.1})
    unpriced_rank = next(r for r in ranked_wsm if r.model_id == "unpriced-model")
    cheap_rank = next(r for r in ranked_wsm if r.model_id == "known-cheap")

    # The unpriced model must NOT outrank the verified cheap model on cost
    assert cheap_rank.score > unpriced_rank.score
    assert "Pricing metadata unverified" in unpriced_rank.reasoning

    # In TOPSIS:
    ranked_topsis = rank_models_topsis(candidates, weights={"suitability": 0.3, "cost": 0.6, "context": 0.1})
    unpriced_t_rank = next(r for r in ranked_topsis if r.model_id == "unpriced-model")
    cheap_t_rank = next(r for r in ranked_topsis if r.model_id == "known-cheap")
    assert cheap_t_rank.score > unpriced_t_rank.score


# ---------------------------------------------------------------------------
# 9. Multi-Criteria Ranking: IDEs & Coding Assistants
# ---------------------------------------------------------------------------

def test_ide_assistant_ranking():
    prompt = "Modify an existing TypeScript monorepo to add an authenticated API endpoint, update tests, and explain the affected files."

    # 1. WSM Balanced Ranking
    report_wsm = comparison_engine.compare_prompt(
        prompt=prompt,
        category=ProductCategory.IDE_ASSISTANT,
        method=RankingMethod.WEIGHTED_SUM,
        preset="balanced"
    )

    assert report_wsm.category == "ide_assistant"
    assert report_wsm.ranked_products is not None
    assert len(report_wsm.ranked_products) == 4
    assert len(report_wsm.ranked_models) == 0

    ranks = [rp.rank for rp in report_wsm.ranked_products]
    assert ranks == [1, 2, 3, 4]

    product_ids = {rp.product_id for rp in report_wsm.ranked_products}
    assert product_ids == {"cursor", "windsurf", "github-copilot", "google-antigravity"}
    assert all(rp.score_type == "heuristic_recommendation_score" for rp in report_wsm.ranked_products)

    # 2. TOPSIS Agentic Power Ranking
    report_topsis = comparison_engine.compare_prompt(
        prompt=prompt,
        category=ProductCategory.IDE_ASSISTANT,
        method=RankingMethod.TOPSIS,
        preset="agentic_power"
    )
    assert report_topsis.ranking_method == "topsis"
    assert report_topsis.ranked_products is not None
    assert len(report_topsis.ranked_products) == 4
    top_agentic = report_topsis.ranked_products[0].product_id
    assert top_agentic in ["google-antigravity", "cursor", "windsurf"]


# ---------------------------------------------------------------------------
# 10. Multi-Criteria Ranking: AI App Builders
# ---------------------------------------------------------------------------

def test_app_builder_ranking():
    prompt = "Build a full-stack event registration application with authentication, PostgreSQL database, admin dashboards, and deployment."

    # 1. Full-stack preset favors Lovable / Replit
    report_fs = comparison_engine.compare_prompt(
        prompt=prompt,
        category=ProductCategory.APP_BUILDER,
        method=RankingMethod.WEIGHTED_SUM,
        preset="full_stack"
    )

    assert report_fs.category == "app_builder"
    assert report_fs.ranked_products is not None
    assert len(report_fs.ranked_products) == 4
    assert len(report_fs.ranked_models) == 0

    top_builder = report_fs.ranked_products[0].product_id
    assert top_builder in ["lovable-dev", "replit-agent"]
    assert all(rp.score_type == "heuristic_recommendation_score" for rp in report_fs.ranked_products)

    # 2. Frontend UI prompt favors v0
    ui_prompt = "Generate a responsive React landing page with Tailwind CSS, hero banner, dark mode, and pricing tables."
    report_ui = comparison_engine.compare_prompt(
        prompt=ui_prompt,
        category=ProductCategory.APP_BUILDER,
        method=RankingMethod.WEIGHTED_SUM,
        preset="frontend_ui"
    )
    assert report_ui.ranked_products[0].product_id in ["v0-dev", "lovable-dev"]


# ---------------------------------------------------------------------------
# 11. Lifecycle Filtering Enforcement (Default vs Historical Access)
# ---------------------------------------------------------------------------

def test_retired_models_excluded_from_ranking():
    # If user requests retired or deprecated models in default mode (include_deprecated=False),
    # they must be filtered out by shared eligibility policy
    report_default = comparison_engine.compare_prompt(
        prompt="Write a quicksort in C++",
        category=ProductCategory.FOUNDATION_MODEL,
        model_ids=["gpt-4-turbo", "gemini-2.5-pro", "grok-3", "gpt-6.2-sol", "gemini-1.5-pro"],
        include_deprecated=False
    )
    ranked_ids = [r.model_id for r in report_default.ranked_models]
    assert "gpt-6.2-sol" in ranked_ids
    assert "gpt-4-turbo" not in ranked_ids
    assert "gemini-2.5-pro" not in ranked_ids
    assert "grok-3" not in ranked_ids
    assert "gemini-1.5-pro" not in ranked_ids

    # If user explicitly requests historical access (include_deprecated=True),
    # historical models can be evaluated
    report_historical = comparison_engine.compare_prompt(
        prompt="Write a quicksort in C++",
        category=ProductCategory.FOUNDATION_MODEL,
        model_ids=["gpt-4-turbo", "gemini-2.5-pro", "grok-3", "gpt-6.2-sol", "gemini-1.5-pro"],
        include_deprecated=True
    )
    hist_ranked_ids = [r.model_id for r in report_historical.ranked_models]
    assert "gpt-6.2-sol" in hist_ranked_ids
    assert "gpt-4-turbo" in hist_ranked_ids
    assert "gemini-2.5-pro" in hist_ranked_ids
    assert "grok-3" in hist_ranked_ids
    assert "gemini-1.5-pro" in hist_ranked_ids


# ---------------------------------------------------------------------------
# 12. Consistency Between GET /models and POST /compare-models
# ---------------------------------------------------------------------------

def test_consistency_between_get_models_and_compare_models(client):
    # GET /models returns the active foundation models
    res_get = client.get("/models")
    assert res_get.status_code == 200
    get_models = res_get.json()
    get_ids = sorted([m["model_id"] for m in get_models])

    # POST /compare-models default pool should match exactly
    res_post = client.post("/compare-models", json={
        "prompt": "Evaluate API authentication.",
        "category": "foundation_model"
    })
    assert res_post.status_code == 200
    post_data = res_post.json()
    post_ids = sorted([m["model_id"] for m in post_data["ranked_models"]])

    assert get_ids == post_ids, f"Mismatch between GET /models ({get_ids}) and POST /compare-models ({post_ids})"


# ---------------------------------------------------------------------------
# 13. Provenance & Offline Guarantees
# ---------------------------------------------------------------------------

def test_provenance_and_offline_execution():
    test_prompt = "Analyze database query performance."
    report = comparison_engine.compare_prompt(test_prompt)

    assert "100% local execution" in report.provenance_declarations["offline_execution"]
    assert "No third-party quality benchmarks" in report.provenance_declarations["benchmarks"]
    assert "heuristic" in report.provenance_declarations["scoring_interpretation"].lower()

    for rm in report.ranked_models:
        assert rm.latency_status == "unavailable"
        assert "not fabricate" in rm.benchmark_status.lower()
        assert rm.score_type == "heuristic_recommendation_score"
        assert "heuristic" in rm.reasoning.lower()


# ---------------------------------------------------------------------------
# 14. Strict 100% Offline Network Block Verification
# ---------------------------------------------------------------------------

def test_strict_offline_zero_network_calls():
    """
    Blocks all outbound socket connections and HTTP calls.
    Verifies that model comparison, token counting, cost calculation,
    and ranking execute 100% locally with zero external network attempts.
    """
    def block_connect(*args, **kwargs):
        raise RuntimeError("CRITICAL ERROR: Outbound network call attempted during offline comparison!")

    with patch.object(socket.socket, "connect", side_effect=block_connect):
        test_prompt = "Analyze application security vulnerabilities in JWT signature validation."
        report = comparison_engine.compare_prompt(
            prompt=test_prompt,
            category=ProductCategory.FOUNDATION_MODEL,
            method=RankingMethod.WEIGHTED_SUM,
            preset=RankingPreset.BALANCED
        )
        assert len(report.ranked_models) == 24
        assert report.ranked_models[0].score > 0
        assert report.model_details["gpt-6.2-sol"].token_count > 0


# ---------------------------------------------------------------------------
# 15. FastAPI Endpoint Integration Tests
# ---------------------------------------------------------------------------

def test_fastapi_models_endpoint_categories(client):
    # 1. Default GET /models returns active foundation models
    res = client.get("/models")
    assert res.status_code == 200
    data = res.json()
    assert len(data) == 24
    assert all(m["category"] == "foundation_model" for m in data)
    assert all(m["lifecycle_status"] == "active" for m in data)
    assert all(m["last_audit_date"] == "2026-12-02" for m in data)
    assert all(m["last_verified_at"] == "2026-12-02" for m in data)

    # 2. GET /models?category=ide_assistant returns 4 IDEs
    res_ide = client.get("/models?category=ide_assistant")
    assert res_ide.status_code == 200
    data_ide = res_ide.json()
    assert len(data_ide) == 4
    assert all(m["category"] == "ide_assistant" for m in data_ide)

    # 3. GET /models?category=app_builder returns 4 App Builders
    res_b = client.get("/models?category=app_builder")
    assert res_b.status_code == 200
    data_b = res_b.json()
    assert len(data_b) == 4
    assert all(m["category"] == "app_builder" for m in data_b)

    # 4. Unknown category returns 400
    res_bad = client.get("/models?category=invalid_category")
    assert res_bad.status_code == 400


def test_fastapi_get_specific_items(client):
    # Active foundation models
    res_fm = client.get("/models/gpt-6.2-astra")
    assert res_fm.status_code == 200
    assert res_fm.json()["model_id"] == "gpt-6.2-astra"
    assert res_fm.json()["api_model_id"] == "gpt-6.2-astra"
    assert res_fm.json()["lifecycle_status"] == "active"
    assert res_fm.json()["last_audit_date"] == "2026-12-02"

    # Gemini 4 Carbon & Argon (post-intro $4/$20 standard pricing effective 2026-12-01)
    res_carb = client.get("/models/gemini-4-carbon")
    assert res_carb.status_code == 200
    assert res_carb.json()["lifecycle_status"] == "active"
    assert res_carb.json()["input_cost_per_m"] == 4.00
    assert res_carb.json()["output_cost_per_m"] == 20.00

    res_arg = client.get("/models/gemini-4-argon")
    assert res_arg.status_code == 200
    assert res_arg.json()["input_cost_per_m"] == 4.00
    assert res_arg.json()["output_cost_per_m"] == 20.00

    # Gemini 3.8 Flash
    res_gem = client.get("/models/gemini-3.8-flash")
    assert res_gem.status_code == 200
    assert res_gem.json()["lifecycle_status"] == "active"

    # Claude Fable 5.2 & Sonnet 5.5
    res_fable52 = client.get("/models/claude-fable-5-2")
    assert res_fable52.status_code == 200
    assert res_fable52.json()["input_cost_per_m"] == 8.00
    assert res_fable52.json()["output_cost_per_m"] == 40.00

    res_claude = client.get("/models/claude-sonnet-5-5")
    assert res_claude.status_code == 200
    assert res_claude.json()["lifecycle_status"] == "active"
    assert res_claude.json()["input_cost_per_m"] == 2.00
    assert res_claude.json()["output_cost_per_m"] == 10.00

    # xAI Grok 4.7 canonical and alias
    res_grok = client.get("/models/grok-4.7")
    assert res_grok.status_code == 200
    assert res_grok.json()["model_id"] == "grok-4.7"

    res_grok_alias = client.get("/models/grok-4-7")
    assert res_grok_alias.status_code == 200
    assert res_grok_alias.json()["model_id"] == "grok-4.7"

    # Preview foundation model
    res_prev = client.get("/models/gemini-3.1-pro-preview")
    assert res_prev.status_code == 200
    assert res_prev.json()["lifecycle_status"] == "preview"

    # Preview alias resolution
    res_prev_alias = client.get("/models/gemini-3.1-pro")
    assert res_prev_alias.status_code == 200
    assert res_prev_alias.json()["model_id"] == "gemini-3.1-pro-preview"

    # Retired legacy model
    res_ret = client.get("/models/gemini-1.5-pro")
    assert res_ret.status_code == 200
    assert res_ret.json()["lifecycle_status"] == "retired"

    # Retired Gemini 2.5 Pro (auto-routed effective 2026-12-01)
    res_ret_25 = client.get("/models/gemini-2.5-pro")
    assert res_ret_25.status_code == 200
    assert res_ret_25.json()["lifecycle_status"] == "retired"
    assert res_ret_25.json()["replacement_model_id"] == "gemini-3.8-flash"

    # Deprecated models
    res_dep = client.get("/models/gpt-4-turbo")
    assert res_dep.status_code == 200
    assert res_dep.json()["lifecycle_status"] == "deprecated"

    res_gpt5 = client.get("/models/gpt-5")
    assert res_gpt5.status_code == 200
    assert res_gpt5.json()["lifecycle_status"] == "deprecated"
    assert res_gpt5.json()["retirement_date"] == "2026-12-11"
    assert res_gpt5.json()["replacement_model_id"] == "gpt-6.2-sol"

    # IDE item
    res_ide = client.get("/models/cursor")
    assert res_ide.status_code == 200
    assert res_ide.json()["category"] == "ide_assistant"

    # App builder item
    res_app = client.get("/models/v0-dev")
    assert res_app.status_code == 200
    assert res_app.json()["category"] == "app_builder"

    # Nonexistent ID returns 404
    res_404 = client.get("/models/nonexistent-item-12345")
    assert res_404.status_code == 404


def test_fastapi_compare_models_endpoint_all_categories(client):
    # 1. Foundation model comparison
    payload_fm = {
        "prompt": "Review this FastAPI authentication design for security flaws and recommend fixes.",
        "category": "foundation_model",
        "method": "weighted_sum",
        "preset": "balanced"
    }
    res_fm = client.post("/compare-models", json=payload_fm)
    assert res_fm.status_code == 200
    data_fm = res_fm.json()
    assert data_fm["category"] == "foundation_model"
    assert len(data_fm["ranked_models"]) == 24
    assert data_fm["ranked_products"] is None
    assert all(r["score_type"] == "heuristic_recommendation_score" for r in data_fm["ranked_models"])
    assert "score_breakdown" in data_fm["ranked_models"][0]
    assert "token_count_method" in data_fm["ranked_models"][0]
    assert "token_count_confidence" in data_fm["ranked_models"][0]

    # 2. IDE assistant comparison
    payload_ide = {
        "prompt": "Modify an existing TypeScript monorepo to add an authenticated API endpoint, update tests, and explain the affected files.",
        "category": "ide_assistant",
        "method": "weighted_sum",
        "preset": "balanced"
    }
    res_ide = client.post("/compare-models", json=payload_ide)
    assert res_ide.status_code == 200
    data_ide = res_ide.json()
    assert data_ide["category"] == "ide_assistant"
    assert len(data_ide["ranked_models"]) == 0
    assert len(data_ide["ranked_products"]) == 4
    assert data_ide["ranked_products"][0]["rank"] == 1
    assert all(r["score_type"] == "heuristic_recommendation_score" for r in data_ide["ranked_products"])

    # 3. App Builder comparison
    payload_builder = {
        "prompt": "Build a full-stack event registration application with authentication, PostgreSQL, admin dashboards, and deployment.",
        "category": "app_builder",
        "method": "weighted_sum",
        "preset": "full_stack"
    }
    res_builder = client.post("/compare-models", json=payload_builder)
    assert res_builder.status_code == 200
    data_builder = res_builder.json()
    assert data_builder["category"] == "app_builder"
    assert len(data_builder["ranked_models"]) == 0
    assert len(data_builder["ranked_products"]) == 4
    assert data_builder["ranked_products"][0]["rank"] == 1

    # 4. Unsupported category returns 422 (Pydantic validation error)
    res_bad_cat = client.post("/compare-models", json={"prompt": "Test", "category": "invalid_cat"})
    assert res_bad_cat.status_code == 422


# ---------------------------------------------------------------------------
# 16. Catalogue Integrity, Aliases & Dec 2026 Verification Tests
# ---------------------------------------------------------------------------

def test_phase8_model_catalogue_integrity_and_aliases():
    """
    Catalogue Audit & Integrity (2026-12-02):
    1. Canonical IDs and alias resolution (grok-4-7, DeepSeek-V4-Pro-0813, gpt-6.2-astra-2026-11-17).
    2. Post-intro Gemini 4 pricing ($4.00/$20.00) and Gemini 2.5 retirement routing.
    3. Claude Fable 5.2 flagship and Fable 5.1 deprecation.
    4. DeepSeek retired models and V4 output limits.
    5. Default pool strictly 24 verified active models with zero unverified fields.
    """
    active_models = registry.list_active_models()
    active_ids = {m.model_id for m in active_models}
    assert "grok-4.7" in active_ids
    assert "grok-4.3" in active_ids
    assert "grok-4.20" in active_ids
    assert "grok-4-7" not in active_ids

    # Alias resolution across providers
    assert registry.get_foundation_model("grok-4-7").model_id == "grok-4.7"
    assert registry.get_foundation_model("grok-4-3").model_id == "grok-4.3"
    assert registry.get_foundation_model("grok-4.20-reasoning").model_id == "grok-4.20"
    assert registry.get_foundation_model("DeepSeek-V4-Pro-0813").model_id == "deepseek-v4-pro"
    assert registry.get_foundation_model("DeepSeek-V4.1-Flash-1017").model_id == "deepseek-flash"
    assert registry.get_foundation_model("gpt-6.2-astra-2026-11-17").model_id == "gpt-6.2-astra"

    # Preview canonical ID and alias resolution
    m_gemini_prev = registry.get_foundation_model("gemini-3.1-pro")
    assert m_gemini_prev is not None
    assert m_gemini_prev.model_id == "gemini-3.1-pro-preview"
    assert m_gemini_prev.lifecycle_status == LifecycleStatus.PREVIEW

    from analyzers.model_comparison.registry import PREVIEW_MODELS
    assert "gemini-3.1-pro-preview" in PREVIEW_MODELS
    assert "gemini-3.1-pro" not in PREVIEW_MODELS

    # Claude Fable 5.2 & Sonnet 5.5
    sonnet = registry.get_foundation_model("claude-sonnet-5-5")
    assert sonnet.pricing.input_cost_per_m == 2.00
    assert sonnet.pricing.output_cost_per_m == 10.00
    assert sonnet.max_output_tokens == 128_000

    fable52 = registry.get_foundation_model("claude-fable-5-2")
    assert fable52 is not None
    assert fable52.lifecycle_status == LifecycleStatus.ACTIVE
    assert fable52.pricing.input_cost_per_m == 8.00
    assert fable52.pricing.output_cost_per_m == 40.00
    assert fable52.pricing.cached_input_cost_per_m == 0.20

    fable51 = registry.get_foundation_model("claude-fable-5-1")
    assert fable51.lifecycle_status == LifecycleStatus.DEPRECATED
    assert fable51.replacement_model_id == "claude-fable-5-2"

    # DeepSeek retired models
    ds_chat = registry.get_foundation_model("deepseek-chat")
    assert ds_chat.lifecycle_status == LifecycleStatus.RETIRED
    assert ds_chat.retirement_date == "2026-07-24"
    assert ds_chat.replacement_model_id == "deepseek-flash"
    assert registry.is_model_eligible("deepseek-chat") is False

    ds_r1 = registry.get_foundation_model("deepseek-reasoner")
    assert ds_r1.lifecycle_status == LifecycleStatus.RETIRED
    assert ds_r1.retirement_date == "2026-07-24"
    assert ds_r1.replacement_model_id == "deepseek-v4-pro"
    assert registry.is_model_eligible("deepseek-reasoner") is False

    # Output token limits
    opus = registry.get_foundation_model("claude-opus-5-5")
    assert opus.max_output_tokens == 128_000
    dsv4 = registry.get_foundation_model("deepseek-v4-pro")
    assert dsv4.max_output_tokens == 384_000

    # Default recommendation pool integrity: 24 active models, 0 unverified critical fields
    default_pool = registry.list_models(include_deprecated=False, include_preview=False)
    assert len(default_pool) == 24
    for m in default_pool:
        assert m.lifecycle_status == LifecycleStatus.ACTIVE
        assert not m.unverified_fields, f"Active model {m.model_id} has unverified fields: {m.unverified_fields}"
        assert m.pricing.is_known is True
        assert m.pricing.is_stale is False
        assert m.pricing.input_cost_per_m is not None and m.pricing.input_cost_per_m > 0
        assert m.pricing.output_cost_per_m is not None and m.pricing.output_cost_per_m > 0


# ---------------------------------------------------------------------------
# 17. Empirical Tokenizer Mappings, Multilingual Inputs & Fallback Tests
# ---------------------------------------------------------------------------

def test_openai_tiktoken_mapping_and_empirical_inputs():
    """Verifies o200k_base vs cl100k_base mappings and exact agreement across diverse text types."""
    import tiktoken

    o200k_models = [
        "gpt-4.1", "gpt-4.5-preview", "o4-mini", "gpt-4o", "o1", "o3-mini", "gpt-6.2-astra", "gpt-6.2-sol"
    ]
    for mid in o200k_models:
        adapter = get_tokenizer_adapter(mid)
        assert isinstance(adapter, OpenAITokenizerAdapter)
        assert adapter.tokenizer_name == "o200k_base", f"{mid} must map to o200k_base"

    legacy_adapter = get_tokenizer_adapter("gpt-4-turbo")
    assert isinstance(legacy_adapter, OpenAITokenizerAdapter)
    assert legacy_adapter.tokenizer_name == "cl100k_base"

    samples = [
        "Explain ACID transactions in PostgreSQL in plain English.",
        "def quicksort(arr):\n    if len(arr) <= 1: return arr\n    p = arr[0]\n    return quicksort([x for x in arr[1:] if x < p]) + [p] + quicksort([x for x in arr[1:] if x >= p])",
        '{"user_id": 42, "roles": ["admin", "auditor"], "active": true}',
        "こんにちは世界 🚀🔥 Testing Unicode accents café résumé & math ∑(x²)",
    ]
    enc = tiktoken.get_encoding("o200k_base")
    adapter = get_tokenizer_adapter("gpt-4.1")
    for s in samples:
        res = adapter.count_tokens(s)
        assert res.token_count == len(enc.encode(s, disallowed_special=()))
        assert res.is_exact is True
        assert res.token_count_confidence == 1.0
        assert res.fallback_used is False


def test_tokenizer_error_fallback_and_provider_api_contract():
    """Ensures tiktoken failures trigger explicit fallback status and never claim exactness."""
    adapter = OpenAITokenizerAdapter(model_id="gpt-6.2-sol", encoding_name="nonexistent-encoding-xyz")
    res = adapter.count_tokens("Hello fallback test")
    assert res.fallback_used is True
    assert res.is_exact is False
    assert res.token_count_method == "approximate"
    assert res.token_count_confidence is None
    assert res.error_message is not None and "unavailable" in res.error_message

    with patch.object(OpenAITokenizerAdapter, "_get_encoding", side_effect=RuntimeError("mock failure")):
        broken = OpenAITokenizerAdapter(model_id="gpt-6.2-sol", encoding_name="o200k_base")
        err_res = broken.count_tokens("Trigger total encoding exception")
        assert err_res.fallback_used is True
        assert err_res.is_exact is False
        assert err_res.token_count_confidence is None
        assert "mock failure" in (err_res.error_message or "")

    # Verify CJK non-zero estimation on offline non-OpenAI adapters
    cjk_sample = "请帮我设计一个高并发分布式系统的架构方案"
    for mid in ["gemini-4-carbon", "claude-fable-5-2", "grok-4.7", "deepseek-v4-pro"]:
        r = get_tokenizer_adapter(mid).count_tokens(cjk_sample)
        assert r.token_count >= 10
        assert r.is_exact is False
        assert r.token_count_confidence is None


# ---------------------------------------------------------------------------
# 18. Cost Calculator Tiering: Cached, Long-Context, Peak/Off-Peak & Caveats
# ---------------------------------------------------------------------------

def test_cost_calculator_cached_long_context_peak_and_thinking():
    # 1. Cached input discount (GPT-6.2 Astra: $8 in / $0.40 cached / $40 out)
    astra = registry.get_foundation_model("gpt-6.2-astra")
    std = calculate_model_cost(astra, input_tokens=100_000, estimated_output_tokens=1_000, cached_input_ratio=0.0)
    cached = calculate_model_cost(astra, input_tokens=100_000, estimated_output_tokens=1_000, cached_input_ratio=0.8)
    assert cached.cached_input_tokens == 80_000
    assert cached.cached_input_cost_per_m == 0.40
    assert cached.total_estimated_cost_usd < std.total_estimated_cost_usd
    assert cached.is_estimate is True
    assert any("thinking" in lim.lower() for lim in cached.limitations)

    # 2. Long-context multiplier triggers
    haiku = registry.get_foundation_model("claude-haiku-5-5")
    haiku_long = calculate_model_cost(haiku, input_tokens=150_000, estimated_output_tokens=1_000)
    assert haiku_long.long_context_applied is True
    assert haiku_long.input_cost_per_m == 0.50
    assert haiku_long.output_cost_per_m == 2.50

    grok47 = registry.get_foundation_model("grok-4.7")
    grok_long = calculate_model_cost(grok47, input_tokens=200_000, estimated_output_tokens=1_000)
    assert grok_long.long_context_applied is True
    assert grok_long.input_cost_per_m == 4.00
    assert grok_long.output_cost_per_m == 12.00

    # 3. DeepSeek Peak vs Off-Peak rates
    dsv4 = registry.get_foundation_model("deepseek-v4-pro")
    ds_off = calculate_model_cost(dsv4, input_tokens=1_000_000, estimated_output_tokens=1_000_000, pricing_tier_mode="off_peak")
    ds_peak = calculate_model_cost(dsv4, input_tokens=1_000_000, estimated_output_tokens=1_000_000, pricing_tier_mode="peak")
    assert ds_off.active_rate_tier == "off_peak"
    assert ds_peak.active_rate_tier == "peak"
    assert ds_peak.total_estimated_cost_usd == pytest.approx(ds_off.total_estimated_cost_usd * 2.0, rel=1e-5)


# ---------------------------------------------------------------------------
# 19. Output Token Estimation & Override Provenance Tests
# ---------------------------------------------------------------------------

def test_output_token_estimation_override_and_assumptions():
    concise_feat = feature_extractor.extract_features("Give me a concise 3-word answer.")
    extensive_feat = feature_extractor.extract_features("Provide a comprehensive full code implementation step-by-step.")
    assert extensive_feat.estimated_output_tokens > concise_feat.estimated_output_tokens
    assert extensive_feat.output_token_estimation_method == "heuristic_rule_estimate"
    assert len(extensive_feat.output_token_assumptions) >= 1
    assert len(extensive_feat.output_token_limitations) >= 1

    # Compare override vs default provenance tracking
    report_auto = comparison_engine.compare_prompt(
        prompt="Summarize HTTP status codes briefly.",
        model_ids=["gpt-6.2-sol"]
    )
    report_override = comparison_engine.compare_prompt(
        prompt="Summarize HTTP status codes briefly.",
        model_ids=["gpt-6.2-sol"],
        output_tokens_override=1200
    )
    assert report_auto.model_details["gpt-6.2-sol"].output_token_source == "heuristic_rule_estimate"
    assert report_override.model_details["gpt-6.2-sol"].output_token_source == "user_override"
    assert report_override.model_details["gpt-6.2-sol"].estimated_output_tokens == 1200


# ---------------------------------------------------------------------------
# 20. Ranking Edge Cases: Zero-Cost ($0.0), Equal Values, Extreme & Unknown Costs
# ---------------------------------------------------------------------------

def test_ranking_zero_free_equal_extreme_values_and_score_breakdown():
    candidates = [
        CandidateEvaluation(
            model_id="known-free",
            display_name="Known Free Tier",
            provider="custom",
            token_count=100,
            token_count_method="exact",
            suitability_score=0.80,
            total_cost_usd=0.0,
            input_cost_usd=0.0,
            output_cost_usd=0.0,
            context_window_tokens=128_000,
            pricing_status="known",
            token_count_confidence=1.0,
        ),
        CandidateEvaluation(
            model_id="known-paid",
            display_name="Known Paid",
            provider="openai",
            token_count=100,
            token_count_method="exact",
            suitability_score=0.80,
            total_cost_usd=0.05,
            input_cost_usd=0.01,
            output_cost_usd=0.04,
            context_window_tokens=128_000,
            pricing_status="known",
            token_count_confidence=1.0,
        ),
        CandidateEvaluation(
            model_id="unknown-cost",
            display_name="Unknown Cost",
            provider="custom",
            token_count=100,
            token_count_method="approximate",
            suitability_score=0.80,
            total_cost_usd=None,
            input_cost_usd=None,
            output_cost_usd=None,
            context_window_tokens=128_000,
            pricing_status="unknown",
            token_count_confidence=None,
        ),
    ]

    wsm = rank_models_weighted_sum(candidates, weights={"suitability": 0.2, "cost": 0.7, "context": 0.1})
    topsis = rank_models_topsis(candidates, weights={"suitability": 0.2, "cost": 0.7, "context": 0.1})

    for algo_res in (wsm, topsis):
        assert all(0.0 <= r.score <= 1.0 for r in algo_res), "Scores must always stay within [0.0, 1.0]"
        free_r = next(r for r in algo_res if r.model_id == "known-free")
        paid_r = next(r for r in algo_res if r.model_id == "known-paid")
        unk_r = next(r for r in algo_res if r.model_id == "unknown-cost")
        assert free_r.score > paid_r.score > unk_r.score
        assert free_r.score_breakdown["norm_cost"] == 1.0
        assert unk_r.score_breakdown["norm_cost"] == 0.0

    # Equal-value degenerate guard
    equal_candidates = [
        CandidateEvaluation(
            model_id=f"eq-{i}",
            display_name=f"Equal {i}",
            provider="openai",
            token_count=50,
            token_count_method="exact",
            suitability_score=0.85,
            total_cost_usd=0.002,
            input_cost_usd=0.001,
            output_cost_usd=0.001,
            context_window_tokens=1_000_000,
            pricing_status="known",
            token_count_confidence=1.0,
        )
        for i in range(3)
    ]
    eq_wsm = rank_models_weighted_sum(equal_candidates, weights={"suitability": 0.5, "cost": 0.3, "context": 0.2})
    eq_top = rank_models_topsis(equal_candidates, weights={"suitability": 0.5, "cost": 0.3, "context": 0.2})
    assert all(r.score == 1.0 for r in eq_wsm)
    assert all(r.score == 0.5 for r in eq_top)
