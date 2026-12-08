"""
PromptShield AI — Multi-Criteria Model Ranking Engine (WSM & TOPSIS).
====================================================================
Ranks foundation models for a specific prompt using:
1. Weighted Sum Model (WSM)
2. TOPSIS (Technique for Order of Preference by Similarity to Ideal Solution)

Criteria:
- Suitability Score (Benefit criterion, higher is better)
- Estimated Cost (Cost criterion, lower is better)
- Context Headroom (Benefit criterion, higher is better)
- Latency (Cost criterion, ONLY included when real measurements are provided)

Mathematical guarantees:
- Handles degenerate inputs, zero-ranges, equal criteria, and single candidates.
- Validates that weights are non-negative and sum to 1.0.
- Normalizes costs logarithmically to handle multi-order-of-magnitude pricing ($0.075 to $75.00).
- Transparently distinguishes measured, predicted, calculated, and unavailable attributes.
- Final score is a relative multi-criteria recommendation score, not an accuracy probability.
"""

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Dict, List, Optional, Tuple


class RankingMethod(str, Enum):
    WEIGHTED_SUM = "weighted_sum"
    TOPSIS = "topsis"


class RankingPreset(str, Enum):
    BALANCED = "balanced"
    COST_OPTIMIZED = "cost_optimized"
    QUALITY_OPTIMIZED = "quality_optimized"
    LONG_CONTEXT = "long_context"


PRESET_WEIGHTS: Dict[RankingPreset, Dict[str, float]] = {
    RankingPreset.BALANCED: {
        "suitability": 0.45,
        "cost": 0.35,
        "context": 0.20
    },
    RankingPreset.COST_OPTIMIZED: {
        "suitability": 0.20,
        "cost": 0.70,
        "context": 0.10
    },
    RankingPreset.QUALITY_OPTIMIZED: {
        "suitability": 0.80,
        "cost": 0.05,
        "context": 0.15
    },
    RankingPreset.LONG_CONTEXT: {
        "suitability": 0.25,
        "cost": 0.25,
        "context": 0.50
    }
}


def validate_and_normalize_weights(
    weights: Optional[Dict[str, float]],
    preset: RankingPreset = RankingPreset.BALANCED
) -> Dict[str, float]:
    """
    Validates that weights are non-negative and normalizes them to sum to 1.0.
    Falls back to preset defaults if input is missing, empty, or all zeros.
    """
    default_w = PRESET_WEIGHTS.get(preset, PRESET_WEIGHTS[RankingPreset.BALANCED])
    if not weights:
        return dict(default_w)

    clean_w: Dict[str, float] = {}
    for k in ["suitability", "cost", "context"]:
        val = weights.get(k, 0.0)
        if isinstance(val, (int, float)) and not math.isnan(val) and val >= 0:
            clean_w[k] = float(val)
        else:
            clean_w[k] = 0.0

    total = sum(clean_w.values())
    if total <= 0:
        return dict(default_w)

    return {k: round(v / total, 4) for k, v in clean_w.items()}


@dataclass
class CandidateEvaluation:
    model_id: str
    display_name: str
    provider: str
    token_count: int
    token_count_method: str  # "exact", "approximate", "unsupported"
    suitability_score: float  # [0.0, 1.0]
    total_cost_usd: Optional[float]
    input_cost_usd: Optional[float]
    output_cost_usd: Optional[float]
    context_window_tokens: int
    lifecycle_status: str = "active"
    latency_ms: Optional[float] = None  # None if unavailable
    pricing_date: str = "2026-12-02"
    pricing_status: str = "known"
    estimated_output_tokens: int = 350
    input_cost_per_m: Optional[float] = None
    output_cost_per_m: Optional[float] = None
    token_count_confidence: Optional[float] = None
    token_count_disclaimer: str = ""


@dataclass
class RankedModel:
    rank: int
    model_id: str
    display_name: str
    provider: str
    score: float  # Relative recommendation score [0.0, 1.0]
    suitability_score: float
    estimated_cost_usd: Optional[float]
    token_count: int
    token_count_provenance: str
    latency_status: str  # "measured" or "unavailable"
    benchmark_status: str  # "unavailable (not fabricated)"
    reasoning: str
    lifecycle_status: str = "active"
    score_type: str = "heuristic_recommendation_score"
    score_basis: str = "heuristic_mcdm_composite"
    score_breakdown: Dict[str, float] = field(default_factory=dict)
    score_disclaimer: str = (
        "Relative multi-criteria heuristic recommendation score [0.0, 1.0]. "
        "Not a measured benchmark, answer quality, latency, or probability of success."
    )
    token_count_method: str = "exact"
    token_count_confidence: Optional[float] = None
    token_count_disclaimer: str = ""


def _generate_candidate_reasoning(
    c: CandidateEvaluation,
    norm_suit: float,
    norm_cost: float,
    norm_ctx: float,
    preset: RankingPreset
) -> str:
    """
    Generates transparent, evidence-based rationale without generic marketing claims.
    Clearly identifies scores as heuristic recommendation scores.
    """
    reasons = [
        "Heuristic recommendation score (not measured answer quality)"
    ]

    # 1. Suitability summary
    if norm_suit >= 0.85:
        reasons.append(f"High task alignment (suitability: {c.suitability_score:.2f})")
    elif norm_suit >= 0.50:
        reasons.append(f"Moderate task alignment (suitability: {c.suitability_score:.2f})")
    else:
        reasons.append(f"Limited task alignment (suitability: {c.suitability_score:.2f})")

    # 2. Cost summary
    if c.pricing_status == "unknown" or c.total_cost_usd is None:
        reasons.append("Pricing metadata unverified (cost omitted from ranking)")
    elif norm_cost >= 0.85:
        reasons.append(f"Highly economical (${c.total_cost_usd:.5f} estimated total)")
    elif norm_cost >= 0.40:
        reasons.append(f"Moderate pricing (${c.total_cost_usd:.5f} estimated total)")
    else:
        reasons.append(f"Premium tier pricing (${c.total_cost_usd:.5f} estimated total)")

    # 3. Context sufficiency
    total_tokens = c.token_count + c.estimated_output_tokens
    utilization_pct = (total_tokens / max(1, c.context_window_tokens)) * 100.0
    if c.context_window_tokens >= 1_000_000:
        reasons.append(f"Massive context capacity ({c.context_window_tokens // 1_000_000}M tokens, {utilization_pct:.3f}% utilized)")
    else:
        reasons.append(f"Context capacity sufficient ({utilization_pct:.2f}% of {c.context_window_tokens:,} tokens utilized)")

    # 4. Token provenance note
    if c.token_count_method == "exact":
        reasons.append("Exact local BPE token count (tiktoken)")
    elif c.token_count_method == "approximate":
        reasons.append("Approximate offline token estimate (unvalidated locally)")
    else:
        reasons.append("Unsupported char-ratio token fallback")

    # 5. Lifecycle warning if not active
    if c.lifecycle_status == "deprecated":
        reasons.append("Legacy/deprecated model")
    elif c.lifecycle_status == "retired":
        reasons.append("Retired model")

    return "; ".join(reasons)


def rank_models_weighted_sum(
    candidates: List[CandidateEvaluation],
    weights: Dict[str, float],
    preset: RankingPreset = RankingPreset.BALANCED
) -> List[RankedModel]:
    """
    Ranks models using Weighted Sum Model (WSM) with robust normalization.
    """
    if not candidates:
        return []

    # Single candidate degenerate case
    if len(candidates) == 1:
        c = candidates[0]
        reason = _generate_candidate_reasoning(c, 1.0, 1.0, 1.0, preset)
        return [RankedModel(
            rank=1,
            model_id=c.model_id,
            display_name=c.display_name,
            provider=c.provider,
            score=1.0,
            suitability_score=c.suitability_score,
            estimated_cost_usd=c.total_cost_usd,
            token_count=c.token_count,
            token_count_provenance=c.token_count_method,
            latency_status="measured" if c.latency_ms is not None else "unavailable",
            benchmark_status="unavailable (offline platform does not fabricate third-party benchmark scores)",
            reasoning=reason,
            lifecycle_status=c.lifecycle_status,
            score_basis="heuristic_mcdm_wsm",
            score_breakdown={
                "norm_suitability": 1.0,
                "norm_cost": 1.0 if (c.pricing_status == "known" and c.total_cost_usd is not None) else 0.0,
                "norm_context": 1.0,
            },
            token_count_method=c.token_count_method,
            token_count_confidence=getattr(c, "token_count_confidence", None),
            token_count_disclaimer=getattr(c, "token_count_disclaimer", "")
        )]

    w = validate_and_normalize_weights(weights, preset)
    w_suit = w["suitability"]
    w_cost = w["cost"]
    w_ctx = w["context"]

    # Extract criteria vectors
    suitability_vals = [c.suitability_score for c in candidates]
    min_suit, max_suit = min(suitability_vals), max(suitability_vals)

    # Context values (log scale, guard <=0)
    ctx_vals = [math.log10(max(1, c.context_window_tokens)) for c in candidates]
    min_ctx, max_ctx = min(ctx_vals), max(ctx_vals)

    # Cost values (log scale for known non-negative prices, including exact $0.0 free tiers)
    known_costs = [
        c.total_cost_usd
        for c in candidates
        if c.total_cost_usd is not None and c.total_cost_usd >= 0 and c.pricing_status == "known"
    ]
    has_unknown_cost = any(
        c.total_cost_usd is None or c.total_cost_usd < 0 or c.pricing_status == "unknown"
        for c in candidates
    )
    if known_costs:
        min_cost, max_cost = min(known_costs), max(known_costs)
        min_log_cost = math.log10(max(1e-9, min_cost))
        if has_unknown_cost:
            penalty_cost = max(100.0, max_cost * 100.0)
            max_log_cost = math.log10(penalty_cost)
        else:
            max_log_cost = math.log10(max(1e-9, max_cost))
    else:
        min_log_cost = max_log_cost = 0.0

    ranked = []
    for c in candidates:
        # Benefit criterion: Suitability (higher is better)
        if max_suit == min_suit:
            norm_suit = 1.0
        else:
            norm_suit = max(0.0, min(1.0, (c.suitability_score - min_suit) / (max_suit - min_suit)))

        # Cost criterion: Cost (lower is better -> inverted, log-scale)
        if c.total_cost_usd is None or c.total_cost_usd < 0 or c.pricing_status == "unknown":
            norm_cost = 0.0  # Unknown/invalid pricing receives zero cost benefit
        elif max_log_cost == min_log_cost:
            norm_cost = 1.0
        else:
            log_c = math.log10(max(1e-9, c.total_cost_usd))
            norm_cost = max(0.0, min(1.0, (max_log_cost - log_c) / (max_log_cost - min_log_cost)))

        # Benefit criterion: Context window (higher is better, log scale)
        log_ctx = math.log10(max(1, c.context_window_tokens))
        if max_ctx == min_ctx:
            norm_ctx = 1.0
        else:
            norm_ctx = max(0.0, min(1.0, (log_ctx - min_ctx) / (max_ctx - min_ctx)))

        # Cost-optimized preset: apply suitability floor penalty if model is unsuitable
        effective_norm_suit = norm_suit * 0.5 if (preset == RankingPreset.COST_OPTIMIZED and c.suitability_score < 0.50) else norm_suit

        composite_score = max(0.0, min(1.0, (w_suit * effective_norm_suit) + (w_cost * norm_cost) + (w_ctx * norm_ctx)))
        reason_str = _generate_candidate_reasoning(c, effective_norm_suit, norm_cost, norm_ctx, preset)

        ranked.append(RankedModel(
            rank=0,
            model_id=c.model_id,
            display_name=c.display_name,
            provider=c.provider,
            score=round(composite_score, 4),
            suitability_score=c.suitability_score,
            estimated_cost_usd=c.total_cost_usd,
            token_count=c.token_count,
            token_count_provenance=c.token_count_method,
            latency_status="measured" if c.latency_ms is not None else "unavailable",
            benchmark_status="unavailable (offline platform does not fabricate third-party benchmark scores)",
            reasoning=reason_str,
            lifecycle_status=c.lifecycle_status,
            score_basis="heuristic_mcdm_wsm",
            score_breakdown={
                "norm_suitability": round(effective_norm_suit, 4),
                "norm_cost": round(norm_cost, 4),
                "norm_context": round(norm_ctx, 4),
                "weight_suitability": w_suit,
                "weight_cost": w_cost,
                "weight_context": w_ctx,
            },
            token_count_method=c.token_count_method,
            token_count_confidence=getattr(c, "token_count_confidence", None),
            token_count_disclaimer=getattr(c, "token_count_disclaimer", "")
        ))

    # Sort descending by score; break ties with suitability then lower cost
    ranked.sort(
        key=lambda x: (
            x.score,
            x.suitability_score,
            -(x.estimated_cost_usd if x.estimated_cost_usd is not None else 999.0)
        ),
        reverse=True
    )
    for i, r in enumerate(ranked):
        r.rank = i + 1

    return ranked


def rank_models_topsis(
    candidates: List[CandidateEvaluation],
    weights: Dict[str, float],
    preset: RankingPreset = RankingPreset.BALANCED
) -> List[RankedModel]:
    """
    Ranks models using TOPSIS (Technique for Order Preference by Similarity to Ideal Solution)
    with degenerate input and zero-range guards.
    """
    if not candidates:
        return []

    # Single candidate degenerate case
    if len(candidates) == 1:
        c = candidates[0]
        reason = _generate_candidate_reasoning(c, 1.0, 1.0, 1.0, preset)
        return [RankedModel(
            rank=1,
            model_id=c.model_id,
            display_name=c.display_name,
            provider=c.provider,
            score=1.0,
            suitability_score=c.suitability_score,
            estimated_cost_usd=c.total_cost_usd,
            token_count=c.token_count,
            token_count_provenance=c.token_count_method,
            latency_status="measured" if c.latency_ms is not None else "unavailable",
            benchmark_status="unavailable (offline platform does not fabricate third-party benchmark scores)",
            reasoning=reason,
            lifecycle_status=c.lifecycle_status,
            score_basis="heuristic_mcdm_topsis",
            score_breakdown={
                "norm_suitability": 1.0,
                "norm_cost": 1.0 if (c.pricing_status == "known" and c.total_cost_usd is not None) else 0.0,
                "norm_context": 1.0,
            },
            token_count_method=c.token_count_method,
            token_count_confidence=getattr(c, "token_count_confidence", None),
            token_count_disclaimer=getattr(c, "token_count_disclaimer", "")
        )]

    w = validate_and_normalize_weights(weights, preset)
    w_suit = w["suitability"]
    w_cost = w["cost"]
    w_ctx = w["context"]

    # Suitability (Benefit)
    suit_vals = [c.suitability_score for c in candidates]

    # Context (Benefit, log scale)
    ctx_vals = [math.log10(max(1, c.context_window_tokens)) for c in candidates]

    # Cost (Cost, log scale shifted positive; known $0.00 included as lowest cost; missing/unknown penalized heavily)
    known_costs = [
        c.total_cost_usd
        for c in candidates
        if c.total_cost_usd is not None and c.total_cost_usd >= 0 and c.pricing_status == "known"
    ]
    max_known_cost = max(known_costs) if known_costs else 1.0
    penalty_cost = max(100.0, max_known_cost * 100.0)

    raw_costs = [
        math.log10(max(1e-9, c.total_cost_usd))
        if (c.total_cost_usd is not None and c.total_cost_usd >= 0 and c.pricing_status == "known")
        else math.log10(penalty_cost)
        for c in candidates
    ]
    shift = abs(min(raw_costs)) + 1.0
    cost_vals = [v + shift for v in raw_costs]

    # Vector normalization: denom = sqrt(sum(x_i^2))
    denom_suit = math.sqrt(sum(v**2 for v in suit_vals)) or 1.0
    denom_cost = math.sqrt(sum(v**2 for v in cost_vals)) or 1.0
    denom_ctx = math.sqrt(sum(v**2 for v in ctx_vals)) or 1.0

    # Weighted normalized values
    v_suit = [(v / denom_suit) * w_suit for v in suit_vals]
    v_cost = [(v / denom_cost) * w_cost for v in cost_vals]
    v_ctx = [(v / denom_ctx) * w_ctx for v in ctx_vals]

    # Ideal (A+) and Anti-Ideal (A-)
    a_plus_suit, a_minus_suit = max(v_suit), min(v_suit)
    a_plus_ctx, a_minus_ctx = max(v_ctx), min(v_ctx)
    a_plus_cost, a_minus_cost = min(v_cost), max(v_cost)

    ranked = []
    for i, c in enumerate(candidates):
        d_plus = math.sqrt(
            (v_suit[i] - a_plus_suit)**2 +
            (v_cost[i] - a_plus_cost)**2 +
            (v_ctx[i] - a_plus_ctx)**2
        )
        d_minus = math.sqrt(
            (v_suit[i] - a_minus_suit)**2 +
            (v_cost[i] - a_minus_cost)**2 +
            (v_ctx[i] - a_minus_ctx)**2
        )

        total_d = d_plus + d_minus
        closeness = 0.5 if total_d == 0 else max(0.0, min(1.0, d_minus / total_d))

        suit_range = max(suit_vals) - min(suit_vals)
        norm_s = 1.0 if suit_range == 0 else (c.suitability_score - min(suit_vals)) / suit_range
        cost_range = max(cost_vals) - min(cost_vals)
        if c.total_cost_usd is None or c.pricing_status == "unknown":
            norm_c = 0.0
        elif cost_range == 0:
            norm_c = 1.0
        else:
            norm_c = (max(cost_vals) - cost_vals[i]) / cost_range
        ctx_range = max(ctx_vals) - min(ctx_vals)
        norm_x = 1.0 if ctx_range == 0 else (ctx_vals[i] - min(ctx_vals)) / ctx_range

        reason_str = _generate_candidate_reasoning(c, norm_s, norm_c, norm_x, preset)

        ranked.append(RankedModel(
            rank=0,
            model_id=c.model_id,
            display_name=c.display_name,
            provider=c.provider,
            score=round(closeness, 4),
            suitability_score=c.suitability_score,
            estimated_cost_usd=c.total_cost_usd,
            token_count=c.token_count,
            token_count_provenance=c.token_count_method,
            latency_status="measured" if c.latency_ms is not None else "unavailable",
            benchmark_status="unavailable (offline platform does not fabricate third-party benchmark scores)",
            reasoning=reason_str,
            lifecycle_status=c.lifecycle_status,
            score_basis="heuristic_mcdm_topsis",
            score_breakdown={
                "norm_suitability": round(norm_s, 4),
                "norm_cost": round(norm_c, 4),
                "norm_context": round(norm_x, 4),
                "topsis_closeness": round(closeness, 4),
                "weight_suitability": w_suit,
                "weight_cost": w_cost,
                "weight_context": w_ctx,
            },
            token_count_method=c.token_count_method,
            token_count_confidence=getattr(c, "token_count_confidence", None),
            token_count_disclaimer=getattr(c, "token_count_disclaimer", "")
        ))

    # Sort descending by closeness score; break ties with suitability
    ranked.sort(
        key=lambda x: (
            x.score,
            x.suitability_score,
            -(x.estimated_cost_usd if x.estimated_cost_usd is not None else 999.0)
        ),
        reverse=True
    )
    for i, r in enumerate(ranked):
        r.rank = i + 1

    return ranked


def rank_models(
    candidates: List[CandidateEvaluation],
    method: RankingMethod = RankingMethod.WEIGHTED_SUM,
    preset: Optional[RankingPreset] = RankingPreset.BALANCED,
    custom_weights: Optional[Dict[str, float]] = None
) -> List[RankedModel]:
    """
    Dispatches to Weighted Sum or TOPSIS ranking engine based on configured method and weights.
    """
    active_preset = preset or RankingPreset.BALANCED
    weights = custom_weights or PRESET_WEIGHTS.get(active_preset, PRESET_WEIGHTS[RankingPreset.BALANCED])

    if method == RankingMethod.TOPSIS:
        return rank_models_topsis(candidates, weights, active_preset)
    else:
        return rank_models_weighted_sum(candidates, weights, active_preset)


# ===========================================================================
# Category B & C: Multi-Criteria Ranking for IDEs & App Builders
# ===========================================================================

@dataclass
class RankedProduct:
    rank: int
    product_id: str
    display_name: str
    vendor: str
    category: str  # "ide_assistant" or "app_builder"
    score: float  # Relative recommendation score [0.0, 1.0]
    availability: str
    pricing_summary: str
    key_strengths: List[str]
    reasoning: str
    supported_models_or_stacks: List[str]
    source_url: str
    verification_date: str
    score_type: str = "heuristic_recommendation_score"
    score_basis: str = "manual_rubric_heuristic_evaluation"
    score_breakdown: Dict[str, float] = field(default_factory=dict)
    score_disclaimer: str = (
        "Relative multi-criteria heuristic recommendation score [0.0, 1.0] from manual rubric criteria. "
        "Not a measured benchmark, productivity score, or guarantee of success."
    )


IDE_PRESET_WEIGHTS: Dict[str, Dict[str, float]] = {
    "balanced": {
        "multi_file_agent": 0.20,
        "repo_indexing": 0.15,
        "terminal_execution": 0.15,
        "model_flexibility": 0.15,
        "ecosystem_integration": 0.15,
        "privacy_controls": 0.10,
        "plan_affordability": 0.10
    },
    "agentic_power": {
        "multi_file_agent": 0.35,
        "terminal_execution": 0.25,
        "repo_indexing": 0.20,
        "model_flexibility": 0.10,
        "ecosystem_integration": 0.05,
        "privacy_controls": 0.02,
        "plan_affordability": 0.03
    },
    "ecosystem_integration": {
        "ecosystem_integration": 0.35,
        "model_flexibility": 0.25,
        "plan_affordability": 0.15,
        "repo_indexing": 0.10,
        "multi_file_agent": 0.10,
        "terminal_execution": 0.03,
        "privacy_controls": 0.02
    },
    "privacy_enterprise": {
        "privacy_controls": 0.40,
        "repo_indexing": 0.20,
        "ecosystem_integration": 0.15,
        "multi_file_agent": 0.10,
        "terminal_execution": 0.05,
        "model_flexibility": 0.05,
        "plan_affordability": 0.05
    }
}


APP_BUILDER_PRESET_WEIGHTS: Dict[str, Dict[str, float]] = {
    "balanced": {
        "full_stack_backend": 0.20,
        "frontend_ui_quality": 0.20,
        "deployment_hosting": 0.15,
        "code_export_github": 0.20,
        "autonomous_iteration": 0.15,
        "pricing_accessibility": 0.10
    },
    "full_stack": {
        "full_stack_backend": 0.40,
        "autonomous_iteration": 0.20,
        "deployment_hosting": 0.15,
        "code_export_github": 0.15,
        "frontend_ui_quality": 0.05,
        "pricing_accessibility": 0.05
    },
    "frontend_ui": {
        "frontend_ui_quality": 0.45,
        "deployment_hosting": 0.20,
        "pricing_accessibility": 0.15,
        "autonomous_iteration": 0.10,
        "code_export_github": 0.05,
        "full_stack_backend": 0.05
    },
    "code_ownership": {
        "code_export_github": 0.45,
        "full_stack_backend": 0.20,
        "autonomous_iteration": 0.15,
        "deployment_hosting": 0.10,
        "frontend_ui_quality": 0.05,
        "pricing_accessibility": 0.05
    }
}


_PRODUCT_PRESET_ALIASES: Dict[str, Dict[str, str]] = {
    "ide_assistant": {
        "balanced": "balanced",
        "agentic_power": "agentic_power",
        "ecosystem_integration": "ecosystem_integration",
        "privacy_enterprise": "privacy_enterprise",
        "privacy_focused": "privacy_enterprise",
        "cost_optimized": "balanced",
        "quality_optimized": "agentic_power",
        "long_context": "agentic_power",
    },
    "app_builder": {
        "balanced": "balanced",
        "full_stack": "full_stack",
        "frontend_ui": "frontend_ui",
        "code_ownership": "code_ownership",
        "cost_optimized": "balanced",
        "quality_optimized": "full_stack",
        "long_context": "full_stack",
    },
}


def resolve_product_preset(category: str, preset: str = "balanced") -> str:
    """Resolves category-specific or cross-category preset names without silent mismatches."""
    norm = (preset or "balanced").strip().lower()
    catalog = IDE_PRESET_WEIGHTS if category == "ide_assistant" else APP_BUILDER_PRESET_WEIGHTS
    if norm in catalog:
        return norm
    aliases = _PRODUCT_PRESET_ALIASES.get(category, {})
    if norm in aliases and aliases[norm] in catalog:
        return aliases[norm]
    supported = ", ".join(sorted(list(catalog.keys()) + list(aliases.keys())))
    raise ValueError(f"Unsupported ranking preset '{preset}' for category '{category}'. Supported: {supported}")


def validate_and_normalize_product_weights(
    weights: Optional[Dict[str, float]],
    category: str,
    preset: str = "balanced"
) -> Dict[str, float]:
    """Validates and normalizes weights for IDEs or App Builders."""
    catalog = IDE_PRESET_WEIGHTS if category == "ide_assistant" else APP_BUILDER_PRESET_WEIGHTS
    resolved_preset = resolve_product_preset(category, preset)
    default_w = catalog[resolved_preset]

    if not weights:
        return dict(default_w)

    clean_w: Dict[str, float] = {}
    for k in default_w.keys():
        val = weights.get(k, 0.0)
        if isinstance(val, (int, float)) and not math.isnan(val) and val >= 0:
            clean_w[k] = float(val)
        else:
            clean_w[k] = 0.0

    total = sum(clean_w.values())
    if total <= 0:
        return dict(default_w)

    return {k: round(v / total, 4) for k, v in clean_w.items()}


def rank_products(
    products: List[Any],
    category: str,
    method: RankingMethod = RankingMethod.WEIGHTED_SUM,
    preset: str = "balanced",
    custom_weights: Optional[Dict[str, float]] = None,
    prompt_text: str = "",
    scope_context: Optional[Any] = None,
) -> Tuple[List[RankedProduct], Dict[str, float]]:
    """
    Ranks IDE coding assistants or AI App Builders using WSM or TOPSIS.
    Prevents category leakage, integrates implementation scope signals when supplied,
    and grounds scores in documented product criteria.
    """
    if not products:
        return [], {}

    from analyzers.implementation_scope_predictor import normalize_scope_context

    effective_weights = validate_and_normalize_product_weights(custom_weights, category, preset)
    scope_info = normalize_scope_context(scope_context)

    # Dynamic relevance tuning based on prompt intent + ML implementation scope (without overriding custom weights)
    if not custom_weights and (prompt_text or scope_info.get("available")):
        low_p = (prompt_text or "").lower()
        adjusted_w = dict(effective_weights)
        scope_reqs = scope_info.get("requirements", {})
        active_reqs = scope_info.get("active_requirements", [])
        primary_scope = scope_info.get("primary_scope", "unknown")
        scope_complexity = scope_info.get("complexity", "unknown")
        design_emphasis = scope_info.get("design_emphasis", "unknown")
        task_intent = scope_info.get("task_intent", "unknown")

        if category == "ide_assistant":
            if any(k in low_p for k in ["monorepo", "repository", "across files", "affected files", "codebase"]) or (
                scope_info.get("available") and (len(active_reqs) >= 3 or primary_scope == "full_stack" or scope_complexity == "high")
            ):
                adjusted_w["repo_indexing"] = adjusted_w.get("repo_indexing", 0.15) * 1.5
                adjusted_w["multi_file_agent"] = adjusted_w.get("multi_file_agent", 0.20) * 1.4
            if any(k in low_p for k in ["test", "run", "execute", "terminal", "command", "cli", "build"]) or (
                scope_info.get("available") and (
                    scope_reqs.get("backend_required")
                    or scope_reqs.get("api_required")
                    or scope_reqs.get("database_required")
                    or task_intent in {"debug", "optimize", "modify"}
                )
            ):
                adjusted_w["terminal_execution"] = adjusted_w.get("terminal_execution", 0.15) * 1.5
            if any(k in low_p for k in ["privacy", "soc2", "enterprise", "compliance", "retention"]) or (
                scope_info.get("available") and (
                    scope_reqs.get("authentication_required")
                    or task_intent == "audit"
                    or primary_scope == "security_only"
                )
            ):
                adjusted_w["privacy_controls"] = adjusted_w.get("privacy_controls", 0.10) * 1.75
        elif category == "app_builder":
            has_backend_signals = (
                any(k in low_p for k in ["postgres", "postgresql", "database", "auth", "authentication", "backend", "crud", "api"])
                or (
                    scope_info.get("available") and (
                        scope_reqs.get("backend_required")
                        or scope_reqs.get("database_required")
                        or scope_reqs.get("authentication_required")
                        or scope_reqs.get("api_required")
                        or scope_reqs.get("external_integration_required")
                        or primary_scope in {"full_stack", "backend"}
                    )
                )
            )
            if has_backend_signals:
                adjusted_w["full_stack_backend"] = adjusted_w.get("full_stack_backend", 0.20) * 1.6
                adjusted_w["autonomous_iteration"] = adjusted_w.get("autonomous_iteration", 0.15) * 1.2
            has_frontend_signals = (
                any(k in low_p for k in ["landing", "component", "tailwind", "ui", "design", "css", "frontend", "dashboard"])
                or (
                    scope_info.get("available") and (
                        scope_reqs.get("frontend_required")
                        or primary_scope in {"frontend", "design_only"}
                        or design_emphasis == "high"
                    )
                )
            )
            if has_frontend_signals:
                adjusted_w["frontend_ui_quality"] = adjusted_w.get("frontend_ui_quality", 0.20) * (
                    1.35 if has_backend_signals else 1.5
                )
            if any(k in low_p for k in ["github", "export", "git", "repo", "sync", "pr", "pull request"]) or (
                scope_info.get("available") and task_intent in {"modify", "audit"}
            ):
                adjusted_w["code_export_github"] = adjusted_w.get("code_export_github", 0.20) * 1.5

        # Re-normalize
        tot = sum(adjusted_w.values())
        if tot > 0:
            effective_weights = {k: round(v / tot, 4) for k, v in adjusted_w.items()}

    criteria_keys = list(effective_weights.keys())
    ranked: List[RankedProduct] = []

    if method == RankingMethod.TOPSIS and len(products) > 1:
        # TOPSIS implementation for products
        # 1. Normalize decision matrix
        norm_matrix: Dict[str, Dict[str, float]] = {}
        for k in criteria_keys:
            sum_sq = sum((getattr(p, "criteria_scores", {}).get(k, 0.5) ** 2) for p in products)
            denom = math.sqrt(sum_sq) if sum_sq > 0 else 1.0
            for p in products:
                pid = getattr(p, "product_id", "")
                if pid not in norm_matrix:
                    norm_matrix[pid] = {}
                norm_matrix[pid][k] = (getattr(p, "criteria_scores", {}).get(k, 0.5) / denom) * effective_weights.get(k, 0.0)

        # 2. Positive & Negative Ideals (all criteria are benefits, higher is better)
        ideal_pos: Dict[str, float] = {}
        ideal_neg: Dict[str, float] = {}
        for k in criteria_keys:
            vals = [norm_matrix[getattr(p, "product_id", "")][k] for p in products]
            ideal_pos[k] = max(vals)
            ideal_neg[k] = min(vals)

        # 3. Closeness calculation
        for p in products:
            pid = getattr(p, "product_id", "")
            p_scores = norm_matrix[pid]
            d_pos = math.sqrt(sum((p_scores[k] - ideal_pos[k]) ** 2 for k in criteria_keys))
            d_neg = math.sqrt(sum((p_scores[k] - ideal_neg[k]) ** 2 for k in criteria_keys))
            denom = d_pos + d_neg
            closeness = (d_neg / denom) if denom > 0 else 0.50

            reason = _generate_product_reasoning(p, category, closeness, effective_weights)
            ranked.append(RankedProduct(
                rank=1,
                product_id=pid,
                display_name=getattr(p, "display_name", pid),
                vendor=getattr(p, "vendor", ""),
                category=category,
                score=round(closeness, 4),
                availability=getattr(p, "availability", "generally_available"),
                pricing_summary=getattr(p, "pricing_tier_summary", ""),
                key_strengths=getattr(p, "key_capabilities", [])[:3],
                reasoning=reason,
                supported_models_or_stacks=getattr(p, "supported_models", getattr(p, "primary_stacks", [])),
                source_url=getattr(p, "source_url", ""),
                verification_date=getattr(p, "verification_date", ""),
                score_basis=getattr(p, "score_basis", "manual_rubric_heuristic_evaluation"),
                score_breakdown=dict(getattr(p, "criteria_scores", {})),
            ))
    else:
        # Weighted Sum Model
        for p in products:
            pid = getattr(p, "product_id", "")
            c_scores = getattr(p, "criteria_scores", {})
            score = sum(c_scores.get(k, 0.5) * effective_weights.get(k, 0.0) for k in criteria_keys)
            score = max(0.0, min(1.0, score))
            reason = _generate_product_reasoning(p, category, score, effective_weights)
            ranked.append(RankedProduct(
                rank=1,
                product_id=pid,
                display_name=getattr(p, "display_name", pid),
                vendor=getattr(p, "vendor", ""),
                category=category,
                score=round(score, 4),
                availability=getattr(p, "availability", "generally_available"),
                pricing_summary=getattr(p, "pricing_tier_summary", ""),
                key_strengths=getattr(p, "key_capabilities", [])[:3],
                reasoning=reason,
                supported_models_or_stacks=getattr(p, "supported_models", getattr(p, "primary_stacks", [])),
                source_url=getattr(p, "source_url", ""),
                verification_date=getattr(p, "verification_date", ""),
                score_basis=getattr(p, "score_basis", "manual_rubric_heuristic_evaluation"),
                score_breakdown=dict(c_scores),
            ))

    # Sort descending by relative recommendation score
    ranked.sort(key=lambda x: x.score, reverse=True)
    for i, r in enumerate(ranked):
        r.rank = i + 1

    return ranked, effective_weights


def _generate_product_reasoning(
    p: Any,
    category: str,
    score: float,
    weights: Dict[str, float]
) -> str:
    """Generates transparent, evidence-based reasoning for product ranking."""
    pid = getattr(p, "product_id", "")
    dname = getattr(p, "display_name", pid)
    vendor = getattr(p, "vendor", "")
    pricing = getattr(p, "pricing_tier_summary", "")

    if category == "ide_assistant":
        if pid == "google-antigravity":
            return (
                f"{dname} by {vendor} ranks with heuristic recommendation score {score:.3f}. "
                "Delivers autonomous multi-surface agents with asynchronous task execution, "
                "verifiable artifacts and diff reviews, and terminal/browser tool integration."
            )
        elif pid == "cursor":
            return (
                f"{dname} by {vendor} ranks with heuristic recommendation score {score:.3f}. "
                "Features Composer, Cloud Agents, Bugbot reviews, local codebase indexing, "
                "and multi-provider frontier model selection (Claude Fable 5.2 / Opus 5.5, GPT-6.2 Sol). "
                f"Pricing: {pricing}."
            )
        elif pid == "windsurf":
            return (
                f"{dname} by {vendor} ranks with heuristic recommendation score {score:.3f}. "
                "Excels in continuous flow human-agent collaboration with Cascade Fast Context routing, "
                "inline multi-file edits, and autonomous terminal execution. "
                f"Pricing: {pricing}."
            )
        elif pid == "github-copilot":
            return (
                f"{dname} by {vendor} ranks with heuristic recommendation score {score:.3f}. "
                "Provides the broadest editor ecosystem integration (VS Code, JetBrains, Visual Studio, Xcode), "
                "Copilot Workspace Agent mode, automated PR reviews, and robust enterprise zero data retention. "
                f"Pricing: {pricing}."
            )
        else:
            return f"{dname} by {vendor} evaluated under documented IDE capabilities with heuristic recommendation score {score:.3f}."

    elif category == "app_builder":
        if pid == "lovable-dev":
            return (
                f"{dname} by {vendor} ranks with heuristic recommendation score {score:.3f}. "
                "Leading full-stack web MVP builder featuring native Supabase PostgreSQL database integration, "
                "built-in authentication, Row-Level Security, and two-way GitHub repository synchronization."
            )
        elif pid == "replit-agent":
            return (
                f"{dname} by {vendor} ranks with heuristic recommendation score {score:.3f}. "
                "Autonomous full-stack development platform with full Linux backend execution, "
                "multi-language runtime support (Python FastAPI, Node.js, Go), and native PostgreSQL persistence. "
                f"Pricing: {pricing}."
            )
        elif pid == "v0-dev":
            return (
                f"{dname} by {vendor} ranks with heuristic recommendation score {score:.3f}. "
                "Top-tier generative UI tool producing production-ready React, Next.js, and shadcn/ui components "
                "with 1-click Vercel deployment. Note: frontend-focused; bring-your-own-backend required. "
                f"Pricing: {pricing}."
            )
        elif pid == "bolt-new":
            return (
                f"{dname} by {vendor} ranks with heuristic recommendation score {score:.3f}. "
                "In-browser full-stack execution powered by StackBlitz WebContainers. "
                "Features interactive Plan & Build agent modes, container terminal access, and instant hosting. "
                f"Pricing: {pricing}."
            )
        else:
            return f"{dname} by {vendor} evaluated under documented app-builder capabilities with heuristic recommendation score {score:.3f}."

    return f"{dname} ranks with heuristic recommendation score {score:.3f}."
