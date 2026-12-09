"""
PromptShield AI — Model Suitability Assessor.
============================================
Evaluates the heuristic architectural suitability of a foundation model for a specific prompt
based on extracted prompt features, predicted task category, documented model capabilities,
and a transparent manual tier assignment table (`HEURISTIC_CAPABILITY_TIERS`).

Note on provenance:
- `HEURISTIC_CAPABILITY_TIERS` represents manual rubric tiers (`score_basis='manual_heuristic_tier_assignment'`),
  NOT empirical leaderboard or API benchmark evaluations.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from analyzers.model_comparison.registry import ModelMetadata
from analyzers.model_comparison.feature_extractor import PromptFeatures
from analyzers.model_comparison.task_classifier import TaskClassificationResult
from analyzers.implementation_scope_predictor import normalize_scope_context


# Default transparent weights for suitability sub-factors
DEFAULT_SUITABILITY_WEIGHTS: Dict[str, float] = {
    "task_alignment": 0.35,
    "code_aptitude": 0.35,
    "complexity_fit": 0.20,
    "context_headroom": 0.10
}

# Explicit manual heuristic rubric tiers separated from verified model specifications.
# Format: model_id -> (code_aptitude_heuristic_score, tier_role, rationale)
HEURISTIC_CAPABILITY_TIERS: Dict[str, Tuple[float, str, str]] = {
    # Active OpenAI
    "gpt-6.2-astra": (0.99, "flagship", "Latest Nov 2026 OpenAI frontier flagship for agentic coding and complex reasoning."),
    "gpt-6.2-sol": (0.97, "flagship", "Latest Nov 2026 OpenAI workhorse model tuned for everyday coding and agents."),
    "gpt-6-astra": (0.98, "flagship", "OpenAI GPT-6 frontier snapshot for enterprise reasoning and multi-file code."),
    "gpt-6-sol": (0.96, "flagship", "Balanced GPT-6 engineering and automation tier."),
    "gpt-6-luna": (0.88, "lightweight", "Ultra-economical high-speed GPT-6 extraction and lightweight code tier."),
    "gpt-4.1": (0.94, "standard", "Non-reasoning 1M-context workhorse with predictable latency and structured instruction compliance."),
    # Active Google Gemini
    "gemini-4-carbon": (0.98, "flagship", "Google Gemini 4 flagship deep reasoning model for scientific and software engineering tasks."),
    "gemini-4-argon": (0.97, "flagship", "Google Gemini 4 efficient frontier reasoning model for software engineering."),
    "gemini-4-neon": (0.95, "flagship", "Balanced Gemini 4 enterprise tier for coding and multi-modal workflows."),
    "gemini-4-hydrogen": (0.92, "lightweight", "Fast everyday Gemini 4 tier for coding and lightweight agent flows."),
    "gemini-3.8-flash": (0.95, "flagship", "Tunable-thinking Flash model; migration target for retired gemini-2.5-pro."),
    "gemini-3.7-flash": (0.94, "flagship", "Adaptive hybrid-thinking Flash model for technical instructions."),
    "gemini-3.6-flash": (0.92, "lightweight", "Production high-throughput Flash tier."),
    "gemini-3.5-flash-lite": (0.87, "lightweight", "Ultra-low-cost Flash-Lite model; migration target for retired gemini-2.5-flash."),
    # Active Anthropic Claude
    "claude-fable-5-2": (0.99, "flagship", "Current Nov 2026 Anthropic flagship for ambitious multi-step coding and reasoning."),
    "claude-opus-5-5": (0.98, "flagship", "Anthropic high-intelligence core engineering and agentic coding model."),
    "claude-sonnet-5-5": (0.97, "flagship", "Anthropic primary developer model balancing speed and multi-file diff accuracy."),
    "claude-haiku-5-5": (0.89, "lightweight", "Low-latency Anthropic tier with economical <=100K pricing."),
    # Active xAI Grok
    "grok-4.7": (0.97, "flagship", "Current xAI flagship 500K-context model for multi-agent workflows and coding."),
    "grok-4.6": (0.95, "flagship", "High-throughput 500K-context xAI reasoning model."),
    "grok-4.3": (0.92, "standard", "Fast 1M-context xAI general & code model; target for retired grok-3."),
    "grok-4.20": (0.93, "standard", "1M-context xAI family offering selectable reasoning and non-reasoning execution."),
    # Active DeepSeek
    "deepseek-v4-pro": (0.98, "flagship", "DeepSeek open-weights MoE flagship with 1M context and 384K output limit."),
    "deepseek-flash": (0.94, "lightweight", "High-throughput DeepSeek-V4.1-Flash model at ultra-low token rates."),
    # Preview
    "gemini-3.1-pro-preview": (0.94, "flagship", "Preview Gemini 3.1 Pro frontier release."),
    # Historical / Deprecated / Retired (for explicit opt-in audits)
    "gpt-5.5": (0.96, "flagship", "Deprecated GPT-5.5 superseded by GPT-6.2 Sol."),
    "gpt-5.5-pro": (0.97, "flagship", "Deprecated high-compute GPT-5.5 Pro superseded by GPT-6.2 Astra."),
    "gpt-5": (0.94, "flagship", "Deprecated GPT-5 (Dec 11 shutdown) superseded by GPT-6.2 Sol."),
    "gpt-5-mini": (0.88, "lightweight", "Deprecated GPT-5 Mini (Dec 11 shutdown)."),
    "gemini-3.5-flash": (0.91, "lightweight", "Deprecated Gemini 3.5 Flash superseded by 3.8 Flash."),
    "gemini-2.5-pro": (0.91, "flagship", "Retired Gemini 2.5 Pro auto-routed to 3.8 Flash."),
    "gemini-2.5-flash": (0.87, "lightweight", "Retired Gemini 2.5 Flash auto-routed to 3.5 Flash-Lite."),
    "claude-fable-5-1": (0.97, "flagship", "Deprecated Claude Fable 5.1 superseded by Fable 5.2."),
    "grok-3": (0.86, "flagship", "Retired Grok 3 auto-routed to Grok 4.3."),
    "grok-3-mini": (0.84, "lightweight", "Retired Grok 3 Mini superseded by Grok 4.20."),
    "claude-3-7-sonnet": (0.95, "flagship", "Retired Claude 3.7 Sonnet."),
    "claude-3-5-sonnet": (0.94, "flagship", "Retired Claude 3.5 Sonnet."),
    "claude-3-5-haiku": (0.87, "lightweight", "Retired Claude 3.5 Haiku."),
    "claude-3-opus": (0.84, "flagship", "Retired Claude 3 Opus."),
    "o1": (0.96, "flagship", "Retired OpenAI o1."),
    "o1-mini": (0.87, "lightweight", "Retired OpenAI o1-mini."),
    "o3-mini": (0.94, "flagship", "Retired OpenAI o3-mini."),
    "gpt-4o": (0.92, "flagship", "Retired OpenAI GPT-4o."),
    "gpt-4o-mini": (0.86, "lightweight", "Retired OpenAI GPT-4o-mini."),
    "gpt-4-turbo": (0.89, "flagship", "Deprecated OpenAI GPT-4 Turbo."),
    "gpt-3.5-turbo": (0.80, "lightweight", "Retired OpenAI GPT-3.5 Turbo."),
    "gemini-1.5-pro": (0.92, "flagship", "Retired Gemini 1.5 Pro."),
    "gemini-1.5-flash": (0.85, "lightweight", "Retired Gemini 1.5 Flash."),
    "gemini-1.0-pro": (0.78, "lightweight", "Retired Gemini 1.0 Pro."),
    "gemini-2.0-flash": (0.89, "lightweight", "Retired Gemini 2.0 Flash."),
    "gemini-2.0-flash-lite": (0.85, "lightweight", "Retired Gemini 2.0 Flash-Lite."),
    "grok-2": (0.84, "flagship", "Retired Grok 2."),
    "grok-2-vision": (0.83, "flagship", "Retired Grok 2 Vision."),
    "deepseek-chat": (0.92, "flagship", "Retired DeepSeek V3 Chat."),
    "deepseek-reasoner": (0.96, "flagship", "Retired DeepSeek R1."),
}


@dataclass
class SuitabilityBreakdown:
    task_alignment_score: float
    code_aptitude_score: float
    complexity_fit_score: float
    context_headroom_score: float
    final_suitability_score: float
    applied_weights: Dict[str, float]
    score_basis: str = "manual_heuristic_tier_assignment"
    capability_rationale: str = ""


def get_suitability_breakdown(
    model: ModelMetadata,
    features: PromptFeatures,
    predicted_task: str,
    task_confidence: float,
    task_result: Optional[TaskClassificationResult] = None,
    weights: Optional[Dict[str, float]] = None,
    scope_context: Optional[Any] = None,
    input_token_count: Optional[int] = None,
) -> SuitabilityBreakdown:
    """
    Computes component sub-scores and returns a detailed SuitabilityBreakdown.
    Optionally integrates predicted implementation scope, requirements, and task intent.
    """
    capabilities = set(model.capabilities)
    w = dict(weights or DEFAULT_SUITABILITY_WEIGHTS)
    scope_info = normalize_scope_context(scope_context)
    scope_reqs = scope_info.get("requirements", {})
    active_reqs = scope_info.get("active_requirements", [])
    primary_scope = scope_info.get("primary_scope", "unknown")
    scope_complexity = scope_info.get("complexity", "unknown")
    task_intent = scope_info.get("task_intent", "unknown")

    # 1. Base Task & Sub-domain Alignment Score (0.0 to 1.0)
    is_coding_domain = (
        predicted_task == "code_generation"
        or predicted_task in {
            "frontend_ui_styling", "frontend_component_modification",
            "frontend_functionality", "backend_development", "api_development",
            "database_development", "full_stack_development"
        }
        or (task_result and any(d in {
            "code_generation", "frontend_ui_styling", "frontend_component_modification",
            "frontend_functionality", "backend_development", "api_development",
            "database_development", "full_stack_development"
        } for d in getattr(task_result, "detected_domains", [])))
        or (
            scope_info.get("available") and (
                primary_scope in {"backend", "frontend", "full_stack", "design_only"}
                or task_intent in {"create", "modify", "debug", "optimize"}
                or any(scope_reqs.get(k, False) for k in ("frontend_required", "backend_required", "database_required", "api_required"))
            )
        )
    )

    tier_entry = HEURISTIC_CAPABILITY_TIERS.get(model.model_id)
    tier_role = tier_entry[1] if tier_entry is not None else "standard"
    is_flagship = (
        tier_role == "flagship"
        or "complex_reasoning" in capabilities
        or "hybrid_reasoning" in capabilities
        or "deep_thinking" in capabilities
    )
    is_lightweight = (
        tier_role == "lightweight"
        or "fast_inference" in capabilities
        or "high_speed" in capabilities
    )

    multi_subsystem = len(active_reqs) >= 3 or primary_scope == "full_stack"
    is_high_complexity = (
        features.complexity_score >= 0.40
        or (scope_info.get("available") and (scope_complexity == "high" or multi_subsystem))
    )
    is_low_complexity = (
        (
            features.complexity_score <= 0.25
            and features.word_count <= 20
        )
        and not multi_subsystem
        and (not scope_info.get("available") or scope_complexity in {"low", "unknown"})
    )

    coding_caps = {"code_generation", "agentic_coding"}
    has_reasoning_cap = bool({"complex_reasoning", "deep_thinking", "hybrid_reasoning"} & capabilities)
    has_security_cap = "security_analysis" in capabilities
    needs_security_focus = (
        predicted_task == "security_analysis"
        or features.security_sensitivity >= 0.30
        or bool(scope_reqs.get("authentication_required"))
        or primary_scope == "security_only"
    )

    if predicted_task in capabilities or (is_coding_domain and bool(coding_caps & capabilities)):
        task_score = 0.80 + (0.08 * min(1.0, task_confidence))
    elif task_result and any(c in capabilities for c in task_result.top_categories):
        task_score = 0.74
    elif "general_instruction" in capabilities or is_coding_domain:
        task_score = 0.66
    else:
        task_score = 0.52

    if "agentic_coding" in capabilities and (multi_subsystem or is_high_complexity):
        task_score += 0.04
    elif "code_generation" in capabilities and not is_high_complexity:
        task_score += 0.03
    if has_reasoning_cap and is_high_complexity:
        task_score += 0.05
    if needs_security_focus and has_security_cap:
        task_score += 0.04
    elif needs_security_focus and not has_security_cap:
        task_score -= 0.03
    if ("fast_inference" in capabilities or "high_speed" in capabilities) and is_low_complexity:
        task_score += 0.04
    task_score = min(1.0, max(0.35, task_score))

    # 2. Engineering & Code Aptitude (driven by HEURISTIC_CAPABILITY_TIERS + verified capabilities)
    is_coding_task = (
        is_coding_domain
        or (task_result and "code_generation" in task_result.top_categories)
        or features.code_proportion > 0.25
        or features.technical_keyword_density > 0.40
    )
    if is_coding_task:
        if tier_entry is not None:
            code_score = tier_entry[0]
        elif bool({"code_generation", "agentic_coding"} & capabilities):
            code_score = 0.85
        else:
            code_score = 0.70
    else:
        code_score = 0.80

    # 3. Complexity Matching Score (combines structural heuristic with scope complexity & subsystems)
    if is_high_complexity:
        if is_flagship and has_reasoning_cap:
            complexity_fit = 0.96
        elif is_flagship:
            complexity_fit = 0.88
        elif is_lightweight:
            complexity_fit = 0.68
        else:
            complexity_fit = 0.76
    elif is_low_complexity:
        complexity_fit = 0.93 if is_lightweight else (0.89 if tier_role == "standard" else 0.85)
    else:
        complexity_fit = 0.92 if is_flagship else (0.87 if tier_role == "standard" else 0.81)

    # 4. Context Headroom Score (prefer exact/adapter token count when available)
    effective_input_tokens = float(input_token_count) if (input_token_count is not None and input_token_count >= 0) else (features.word_count * 1.35)
    total_tokens = effective_input_tokens + features.estimated_output_tokens
    utilization_ratio = total_tokens / max(1, model.context_window_tokens)
    if utilization_ratio > 0.90:
        context_score = 0.20  # Risk of context overflow
    elif utilization_ratio > 0.50:
        context_score = 0.70
    elif model.context_window_tokens >= 1_000_000 and total_tokens > 10_000:
        context_score = 0.98  # Massive context advantage for long documents
    else:
        context_score = 0.90

    # Weighted blend
    total_w = sum(w.values()) or 1.0
    w_norm = {k: v / total_w for k, v in w.items()}

    final_suitability = (
        (task_score * w_norm.get("task_alignment", 0.35)) +
        (code_score * w_norm.get("code_aptitude", 0.35)) +
        (complexity_fit * w_norm.get("complexity_fit", 0.20)) +
        (context_score * w_norm.get("context_headroom", 0.10))
    )

    final_score = round(float(min(1.0, max(0.1, final_suitability))), 3)

    rationale = tier_entry[2] if tier_entry is not None else "Fallback capability tag alignment."
    if scope_info.get("available"):
        rationale = f"{rationale} [Scope signals: {primary_scope}, complexity={scope_complexity}, intent={task_intent}]"
    return SuitabilityBreakdown(
        task_alignment_score=round(task_score, 3),
        code_aptitude_score=round(code_score, 3),
        complexity_fit_score=round(complexity_fit, 3),
        context_headroom_score=round(context_score, 3),
        final_suitability_score=final_score,
        applied_weights=w_norm,
        score_basis="manual_heuristic_tier_assignment",
        capability_rationale=rationale,
    )


def calculate_suitability(
    model: ModelMetadata,
    features: PromptFeatures,
    predicted_task: str,
    task_confidence: float,
    task_result: Optional[TaskClassificationResult] = None,
    weights: Optional[Dict[str, float]] = None,
    scope_context: Optional[Any] = None,
    input_token_count: Optional[int] = None,
) -> float:
    """
    Computes a multi-factor suitability score in [0.0, 1.0].
    Preserves exact backward compatibility with positional arguments.
    """
    breakdown = get_suitability_breakdown(
        model=model,
        features=features,
        predicted_task=predicted_task,
        task_confidence=task_confidence,
        task_result=task_result,
        weights=weights,
        scope_context=scope_context,
        input_token_count=input_token_count,
    )
    return breakdown.final_suitability_score
