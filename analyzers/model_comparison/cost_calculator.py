"""
PromptShield AI — Cost Calculator.
=================================
Calculates estimated input, cached-input, long-context, and output API costs using dated
official public pricing metadata.
Always marks totals with `is_estimate=True`, documents assumptions/limitations/thinking-token
caveats, and safely handles unknown pricing without fabricating zero-dollar figures.
"""

from dataclasses import dataclass, field
from typing import List, Optional
from analyzers.model_comparison.registry import ModelMetadata


@dataclass
class CostBreakdown:
    input_tokens: int
    estimated_output_tokens: int
    input_cost_usd: Optional[float]
    output_cost_usd: Optional[float]
    total_estimated_cost_usd: Optional[float]
    input_cost_per_m: Optional[float]
    output_cost_per_m: Optional[float]
    pricing_effective_date: str
    currency: str = "USD"
    pricing_status: str = "known"  # "known", "unknown"
    is_estimate: bool = True
    cached_input_tokens: int = 0
    cached_input_cost_per_m: Optional[float] = None
    cached_input_cost_usd: Optional[float] = None
    long_context_applied: bool = False
    long_context_threshold_tokens: Optional[int] = None
    active_rate_tier: str = "standard"  # "standard", "off_peak", "peak", "long_context", "unknown"
    pricing_source_url: str = ""
    thinking_tokens_note: str = ""
    assumptions: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)


def calculate_model_cost(
    model: ModelMetadata,
    input_tokens: int,
    estimated_output_tokens: int,
    cached_input_ratio: float = 0.0,
    pricing_tier_mode: str = "off_peak",
) -> CostBreakdown:
    """
    Computes estimated API cost (uncached input, cached input, and estimated output tokens)
    with explicit support for long-context threshold multipliers and DeepSeek peak/off-peak rates.
    Never treats unknown pricing as free; never presents estimates as actual API invoices.
    """
    p = model.pricing
    ratio = min(1.0, max(0.0, float(cached_input_ratio)))
    assumptions: List[str] = [
        "Calculated from raw prompt text tokens without system wrapper/tool-schema overhead.",
        "Estimated output tokens are used to project generation spend (not deterministic API usage).",
    ]
    limitations: List[str] = [
        "Estimate only — not an actual provider invoice or real-time API billing quote.",
        p.thinking_tokens_note or "Reasoning models bill internal thinking tokens at output token rates.",
    ]

    if not p.is_known or p.input_cost_per_m is None or p.output_cost_per_m is None:
        return CostBreakdown(
            input_tokens=input_tokens,
            estimated_output_tokens=estimated_output_tokens,
            input_cost_usd=None,
            output_cost_usd=None,
            total_estimated_cost_usd=None,
            input_cost_per_m=None,
            output_cost_per_m=None,
            pricing_effective_date=p.pricing_effective_date,
            currency=p.currency,
            pricing_status="unknown",
            is_estimate=True,
            active_rate_tier="unknown",
            pricing_source_url=p.source_url or model.source_url,
            thinking_tokens_note=p.thinking_tokens_note,
            assumptions=assumptions,
            limitations=limitations + ["Public token pricing unavailable or unverified for this model."],
        )

    base_in = p.input_cost_per_m
    base_out = p.output_cost_per_m
    base_cached = p.cached_input_cost_per_m
    tier_label = "standard"

    if p.peak_input_cost_per_m is not None and p.peak_output_cost_per_m is not None:
        if pricing_tier_mode == "peak":
            base_in = p.peak_input_cost_per_m
            base_out = p.peak_output_cost_per_m
            if p.peak_cached_input_cost_per_m is not None:
                base_cached = p.peak_cached_input_cost_per_m
            tier_label = "peak"
            assumptions.append("Applied provider Peak window pricing tier.")
        else:
            tier_label = "off_peak"
            assumptions.append("Applied provider Off-Peak baseline pricing tier.")
        if p.peak_hours_note:
            limitations.append(p.peak_hours_note)

    long_ctx_applied = False
    threshold = p.long_context_threshold_tokens
    if threshold is not None:
        triggered = (
            (model.provider == "xai" and input_tokens >= threshold)
            or (model.provider != "xai" and input_tokens > threshold)
        )
        if triggered:
            long_ctx_applied = True
            base_in = base_in * p.long_context_input_multiplier
            base_out = base_out * p.long_context_output_multiplier
            if base_cached is not None:
                base_cached = base_cached * p.long_context_cached_input_multiplier
            tier_label = "long_context" if tier_label == "standard" else f"{tier_label}+long_context"
            assumptions.append(
                f"Triggered long-context tier (>={threshold:,} input threshold): "
                f"input x{p.long_context_input_multiplier:.2g}, output x{p.long_context_output_multiplier:.2g}."
            )

    cached_tokens = int(round(input_tokens * ratio)) if ratio > 0 else 0
    uncached_tokens = max(0, input_tokens - cached_tokens)

    effective_cached_rate = base_cached if base_cached is not None else base_in
    if cached_tokens > 0:
        if base_cached is None:
            limitations.append("Provider cached-input discount unavailable for this model; billed at standard input rate.")
        else:
            assumptions.append(f"Applied {ratio * 100:.0f}% cached input hit ratio at ${base_cached:.4g}/1M tokens.")

    uncached_in_cost = (uncached_tokens / 1_000_000.0) * base_in
    cached_in_cost = (cached_tokens / 1_000_000.0) * effective_cached_rate
    total_in_cost = uncached_in_cost + cached_in_cost
    output_cost = (estimated_output_tokens / 1_000_000.0) * base_out
    total_cost = total_in_cost + output_cost

    if p.cache_write_5m_cost_per_m is not None:
        limitations.append(
            f"Prompt cache write surcharge (${p.cache_write_5m_cost_per_m:.3f}/1M 5m TTL) not included unless cache writes occur."
        )

    return CostBreakdown(
        input_tokens=input_tokens,
        estimated_output_tokens=estimated_output_tokens,
        input_cost_usd=round(total_in_cost, 6),
        output_cost_usd=round(output_cost, 6),
        total_estimated_cost_usd=round(total_cost, 6),
        input_cost_per_m=round(base_in, 6),
        output_cost_per_m=round(base_out, 6),
        pricing_effective_date=p.pricing_effective_date,
        currency=p.currency,
        pricing_status="known",
        is_estimate=True,
        cached_input_tokens=cached_tokens,
        cached_input_cost_per_m=round(effective_cached_rate, 6) if base_cached is not None else None,
        cached_input_cost_usd=round(cached_in_cost, 6),
        long_context_applied=long_ctx_applied,
        long_context_threshold_tokens=threshold,
        active_rate_tier=tier_label,
        pricing_source_url=p.source_url or model.source_url,
        thinking_tokens_note=p.thinking_tokens_note,
        assumptions=assumptions,
        limitations=limitations,
    )
