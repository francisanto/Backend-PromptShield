"""
Guardvane / PromptShield AI — Unified Backend Workflow Orchestrator.
====================================================================
Single reusable orchestration layer connecting existing local analyzers, ML models,
registry comparison engine, tokenizer adapters, cost calculator, and deterministic
prompt optimizer for both FastAPI and CLI entrypoints.

All execution occurs 100% offline with zero external API transmission.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

from analyzers.complexity_predictor import (
    normalize_complexity_version,
    predict_standalone_complexity,
)
from analyzers.implementation_scope_predictor import (
    ScopePredictionResult,
    get_scope_predictor,
    normalize_scope_context,
)
from analyzers.model_comparison import (
    HEURISTIC_CAPABILITY_TIERS,
    ModelComparisonReport,
    ModelMetadata,
    ProductCategory,
    RankingMethod,
    RankingPreset,
    calculate_model_cost,
    comparison_engine,
    feature_extractor,
    get_task_classifier,
    get_tokenizer_adapter,
    registry,
    serialize_comparison_report,
    task_classifier,
)
from analyzers.model_comparison.feature_extractor import PromptFeatures
from analyzers.model_comparison.task_classifier import TaskClassificationResult
from analyzers.prompt_analyzer import (
    analyze_prompt,
    generate_recommendations,
    summarize_risk_confidence,
)
from analyzers.prompt_optimizer import OptimizationResult, prompt_optimizer
from analyzers.sensitive_data_detector import mask_sensitive_text
from analyzers.native_engine import resolve_security_backend


_PROVIDER_PRIORITY = ("openai", "anthropic", "google", "xai", "deepseek")

_SCOPE_TO_TASK_CATEGORY = {
    "frontend": "frontend_ui",
    "backend": "backend_api",
    "full_stack": "full_stack",
}


@dataclass
class WorkflowOptions:
    """Configuration options controlling the unified PromptShield / Guardvane workflow."""
    analysis_mode: str = "both"
    selected_scope_id: Optional[str] = None
    selected_scope_display: Optional[str] = None
    scope_version: Optional[str] = None
    task_version: Optional[str] = None
    prompt_security_version: Optional[str] = None
    app_security_version: Optional[str] = None
    complexity_version: Optional[str] = None
    requirement_head_versions: Optional[Dict[str, str]] = None
    user_clarification: Optional[str] = None
    ranking_method: RankingMethod = RankingMethod.WEIGHTED_SUM
    ranking_preset: Union[RankingPreset, str] = RankingPreset.BALANCED
    custom_weights: Optional[Dict[str, float]] = None
    model_ids: Optional[List[str]] = None
    ide_ids: Optional[List[str]] = None
    app_builder_ids: Optional[List[str]] = None
    expected_output_tokens: Optional[int] = None
    include_deprecated: bool = False
    include_preview: bool = False
    include_foundation_models: bool = True
    include_ide_comparison: Optional[bool] = None
    include_app_builder_comparison: Optional[bool] = None
    selected_model_id: Optional[str] = None
    task_category_override: Optional[str] = None

    def __post_init__(self) -> None:
        from analyzers.model_registry import get_default_model_configuration
        cfg = get_default_model_configuration()
        if not self.scope_version:
            self.scope_version = str(cfg.get("scope_version", "v4"))
        if self.task_version is None:
            self.task_version = str(cfg.get("task_version", "v5"))
        if not self.prompt_security_version:
            self.prompt_security_version = str(cfg.get("prompt_security_version", "v3"))
        if not self.app_security_version:
            self.app_security_version = str(cfg.get("app_security_version", "v8"))
        if not self.complexity_version:
            self.complexity_version = str(cfg.get("complexity_version", "v4"))
        if self.requirement_head_versions is None and self.scope_version == str(cfg.get("scope_version", "v4")):
            heads = cfg.get("requirement_head_versions")
            if isinstance(heads, dict) and heads:
                self.requirement_head_versions = dict(heads)


@dataclass
class WorkflowExecutionResult:
    """Typed execution container shared across CLI formatters and FastAPI /workflow."""
    prompt: str
    masked_prompt: str
    scope_version_requested: str
    orig_analysis: Dict[str, Any]
    opt_analysis: Dict[str, Any]
    task_classification: TaskClassificationResult
    prompt_features: PromptFeatures
    opt_prompt_features: PromptFeatures
    scope_prediction: ScopePredictionResult
    scope_alignment: Optional[Dict[str, Any]]
    selected_scope_id: str
    selected_scope_display: str
    recommendations: List[Dict[str, str]]
    relevance_decisions: Dict[str, Any]
    orig_model_report: Optional[ModelComparisonReport]
    opt_model_report: Optional[ModelComparisonReport]
    ide_report: Optional[ModelComparisonReport]
    app_builder_report: Optional[ModelComparisonReport]
    optimization_result: OptimizationResult
    optimization_status: str
    token_and_cost_estimates: Dict[str, Any]
    before_after_comparison: Dict[str, Any]
    selected_model_applied: Optional[str] = None
    complexity_prediction: Optional[Dict[str, Any]] = None
    opt_task_classification: Optional[TaskClassificationResult] = None
    opt_complexity_prediction: Optional[Dict[str, Any]] = None
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes the complete workflow output into a clean JSON-safe payload."""
        return {
            "status": "success",
            "prompt": self.masked_prompt,
            "masked_prompt": self.masked_prompt,
            "sensitive_data_scan": self.orig_analysis.get("sensitive_data", {}),
            "security_analysis": {
                "status": self.orig_analysis.get("status"),
                "analysis_mode": self.orig_analysis.get("analysis_mode", "both"),
                "model_availability": self.orig_analysis.get("model_availability", {}),
                "prompt_security": self.orig_analysis.get("prompt_security", {}),
                "application_risks": _enrich_app_risks_for_api(self.orig_analysis.get("application_risks", {})),
            },
            "task_classification": _serialize_task_classification(self.task_classification),
            "implementation_scope": serialize_scope_prediction(self.scope_prediction),
            "scope_alignment": self.scope_alignment,
            "complexity_and_requirements": _build_complexity_and_requirements_summary(
                self.prompt_features,
                self.scope_prediction,
                complexity_prediction=self.complexity_prediction,
            ),
            "recommendations": self.recommendations,
            "comparisons": {
                "relevance": self.relevance_decisions,
                "foundation_models": (
                    serialize_comparison_report(self.orig_model_report)
                    if self.orig_model_report is not None else None
                ),
                "ide_assistants": (
                    serialize_comparison_report(self.ide_report)
                    if self.ide_report is not None else None
                ),
                "app_builders": (
                    serialize_comparison_report(self.app_builder_report)
                    if self.app_builder_report is not None else None
                ),
                "optimized_foundation_models": (
                    serialize_comparison_report(self.opt_model_report)
                    if self.opt_model_report is not None else None
                ),
            },
            "token_and_cost_estimates": self.token_and_cost_estimates,
            "optimization": serialize_optimization_result(self.optimization_result, status=self.optimization_status),
            "post_optimization_analysis": {
                "prompt_stage": "optimized",
                "security_analysis": {
                    "status": self.opt_analysis.get("status"),
                    "prompt_security": self.opt_analysis.get("prompt_security", {}),
                    "application_risks": _enrich_app_risks_for_api(self.opt_analysis.get("application_risks", {})),
                    "sensitive_data": self.opt_analysis.get("sensitive_data", {}),
                },
                "task_classification": (
                    _serialize_task_classification(self.opt_task_classification, prompt_stage="optimized")
                    if self.opt_task_classification is not None else None
                ),
                "complexity": _build_post_opt_complexity_summary(
                    self.opt_prompt_features,
                    opt_complexity_prediction=self.opt_complexity_prediction,
                ),
                "prompt_features": serialize_prompt_features(self.opt_prompt_features),
            },
            "before_after_comparison": self.before_after_comparison,
            "warnings_or_errors": self.errors,
            "provenance": {
                "offline_execution": "100% local execution; zero prompts sent to external model or cloud APIs.",
                "prompt_security_version": (self.orig_analysis.get("prompt_security") or {}).get("model_version", "v1"),
                "app_security_version": (self.orig_analysis.get("application_risks") or {}).get("model_version", "v1"),
                "scope_predictor_version": self.scope_prediction.model_version,
                "requirement_head_sources": dict(getattr(self.scope_prediction, "requirement_head_sources", {}) or {}),
                "task_classifier_version": self.task_classification.model_version,
                "complexity_version": (
                    (self.complexity_prediction or {}).get("model_version")
                    if self.complexity_prediction else f"scope_head:{self.scope_prediction.model_version}"
                ),
                "security_backend": resolve_security_backend(),
                "selected_model_in_optimizer": self.selected_model_applied,
                "note": (
                    "Model suitability, tool scores, and token/cost figures outside OpenAI tiktoken "
                    "are heuristic estimates rather than empirical provider benchmarks."
                ),
            },
        }


def serialize_prompt_features(features: PromptFeatures) -> Dict[str, Any]:
    return {
        "char_length": features.char_length,
        "word_count": features.word_count,
        "line_count": features.line_count,
        "code_proportion": features.code_proportion,
        "has_code_block": features.has_code_block,
        "complexity_score": features.complexity_score,
        "technical_keyword_density": features.technical_keyword_density,
        "security_sensitivity": features.security_sensitivity,
        "estimated_output_tokens": features.estimated_output_tokens,
        "detected_indicators": features.detected_indicators,
        "output_token_estimation_method": getattr(features, "output_token_estimation_method", "heuristic_rule_estimate"),
    }


def _serialize_task_classification(
    task_res: TaskClassificationResult,
    prompt_stage: str = "original",
) -> Dict[str, Any]:
    return {
        "prompt_stage": prompt_stage,
        "predicted_category": task_res.predicted_category,
        "primary_domain": task_res.primary_domain,
        "confidence": task_res.confidence,
        "category_probabilities": task_res.category_probabilities,
        "domain_confidences": task_res.domain_confidences,
        "detected_domains": task_res.detected_domains,
        "is_mixed_task": task_res.is_mixed_task,
        "model_source": task_res.model_source,
        "model_version": getattr(task_res, "model_version", "v1"),
        "ml_predicted_category": getattr(task_res, "ml_predicted_category", None),
        "is_low_confidence": task_res.is_low_confidence,
        "top_categories": task_res.top_categories,
        "confidence_status": task_res.confidence_status,
    }


def serialize_scope_prediction(scope_pred: ScopePredictionResult) -> Dict[str, Any]:
    """Serializes ScopePredictionResult into clean dictionary form."""
    resolution = dict(getattr(scope_pred, "requirement_resolution", None) or {})
    resolved_flags = resolution.get("resolved_flags") or {}
    reqs = {}
    for k, r in (scope_pred.requirements or {}).items():
        eff = bool(resolved_flags.get(k, r.is_required))
        reqs[k] = {
            "name": r.name,
            "is_required": eff,
            "raw_is_required": r.is_required,
            "predicted_flag": r.predicted_flag,
            "probability": r.probability,
            "threshold": r.threshold,
            "margin": r.margin,
        }
    return {
        "status": scope_pred.status,
        "model_version": scope_pred.model_version,
        "primary_scope": scope_pred.primary_scope,
        "primary_scope_confidence": scope_pred.primary_scope_confidence,
        "primary_scope_probabilities": scope_pred.primary_scope_probabilities,
        "requirements": reqs,
        "raw_ml_requirements": {
            k: {
                "is_required": r.is_required,
                "probability": r.probability,
                "threshold": r.threshold,
            }
            for k, r in (getattr(scope_pred, "raw_ml_requirements", None) or scope_pred.requirements or {}).items()
        },
        "requirement_resolution": dict(getattr(scope_pred, "requirement_resolution", None) or {}),
        "complexity": scope_pred.complexity,
        "complexity_source": f"scope_{scope_pred.model_version}_secondary_head",
        "complexity_confidence": scope_pred.complexity_confidence,
        "complexity_probabilities": scope_pred.complexity_probabilities,
        "design_emphasis": scope_pred.design_emphasis,
        "design_emphasis_confidence": scope_pred.design_emphasis_confidence,
        "design_emphasis_probabilities": scope_pred.design_emphasis_probabilities,
        "task_intent": scope_pred.task_intent,
        "task_intent_confidence": scope_pred.task_intent_confidence,
        "task_intent_probabilities": scope_pred.task_intent_probabilities,
        "error": scope_pred.error,
        "disclaimer": scope_pred.disclaimer,
    }


def serialize_optimization_result(opt: OptimizationResult, status: str = "success") -> Dict[str, Any]:
    return {
        "status": status,
        "original_prompt_masked": mask_sensitive_text(opt.original_prompt),
        "optimized_prompt": opt.optimized_prompt,
        "task_category": opt.task_category,
        "clarifications_or_assumptions": opt.clarifications_or_assumptions,
        "applied_hardening_rules": opt.applied_hardening_rules,
        "changes_summary": opt.changes_summary,
        "is_substantially_changed": opt.is_substantially_changed,
        "detected_risks_addressed": opt.detected_risks_addressed,
        "explicitly_declared_controls": getattr(opt, "explicitly_declared_controls", []),
        "recommended_controls_added": getattr(opt, "recommended_controls_added", []),
        "optional_security_tradeoffs": getattr(opt, "optional_security_tradeoffs", []),
        "resolved_requirements_used": getattr(opt, "resolved_requirements_used", {}),
        "complexity_tier_used": getattr(opt, "complexity_tier_used", None),
        "scope_context_applied": getattr(opt, "scope_context_applied", None),
        "target_model_id": getattr(opt, "target_model_id", None),
        "target_model_applied": getattr(opt, "target_model_applied", False),
        "expansion_reason": opt.expansion_reason,
        "is_token_reduced": opt.is_token_reduced,
        "token_efficiency_statement": opt.token_efficiency_statement,
        "optimizer_disclaimer": opt.optimizer_disclaimer,
    }


def _enrich_app_risks_for_api(app_risks: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(app_risks, dict):
        return {}
    out = dict(app_risks)
    detected = out.get("detected_risks") or []
    if detected and "confidence_summaries" not in out:
        out["confidence_summaries"] = {r: summarize_risk_confidence(out, r) for r in detected}
    return out


def _build_complexity_and_requirements_summary(
    features: PromptFeatures,
    scope_pred: ScopePredictionResult,
    complexity_prediction: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    scope_info = normalize_scope_context(scope_pred)
    heuristic_tier = "high" if features.complexity_score >= 0.40 else ("low" if features.complexity_score <= 0.25 else "medium")
    comp_ver = (
        complexity_prediction.get("model_version", "scope_head")
        if complexity_prediction else "scope_head"
    )
    ml_tier = (
        complexity_prediction.get("complexity", "unavailable")
        if complexity_prediction and complexity_prediction.get("status") == "success"
        else (scope_info.get("complexity", "unknown") if scope_info.get("available") else "unavailable")
    )
    authoritative_source = (
        comp_ver
        if comp_ver != "scope_head"
        else f"scope_{getattr(scope_pred, 'model_version', 'unknown')}_secondary_head"
    )
    return {
        "prompt_stage": "original",
        "heuristic_features": serialize_prompt_features(features),
        "heuristic_complexity_tier": heuristic_tier,
        "heuristic_complexity_score": features.complexity_score,
        "active_complexity_tier": ml_tier,
        "ml_complexity_tier": ml_tier,
        "complexity_model_version": comp_ver,
        "complexity_prediction": complexity_prediction,
        "complexity_provenance": {
            "prompt_stage": "original",
            "authoritative_tier": ml_tier,
            "authoritative_source": authoritative_source,
            "ml_model_tier": ml_tier,
            "ml_model_version": comp_ver,
            "heuristic_tier": heuristic_tier,
            "heuristic_score": features.complexity_score,
            "scope_secondary_head_tier": scope_info.get("complexity", "unknown"),
            "scope_secondary_head_version": getattr(scope_pred, "model_version", "unknown"),
        },
        "primary_scope": scope_info.get("primary_scope", "unknown"),
        "task_intent": scope_info.get("task_intent", "unknown"),
        "design_emphasis": scope_info.get("design_emphasis", "unknown"),
        "required_subsystems": scope_info.get("active_requirements", []),
        "requirements_flags": scope_info.get("requirements", {}),
        "requirement_head_sources": scope_info.get("requirement_head_sources", {}),
        "note": (
            f"Complexity evaluated using '{comp_ver}' alongside PromptFeatureExtractor."
            if comp_ver != "scope_head"
            else "Default complexity uses PromptFeatureExtractor and Scope Predictor head; standalone v2/v4 selectable via complexity_version."
        ),
    }


def _build_post_opt_complexity_summary(
    opt_features: PromptFeatures,
    opt_complexity_prediction: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Summarizes post-optimization prompt complexity with explicit optimized-stage provenance."""
    opt_heur_tier = (
        "high" if opt_features.complexity_score >= 0.40
        else ("low" if opt_features.complexity_score <= 0.25 else "medium")
    )
    comp_ver = (
        opt_complexity_prediction.get("model_version", "scope_head")
        if opt_complexity_prediction else "scope_head"
    )
    ml_tier = (
        opt_complexity_prediction.get("complexity", "unavailable")
        if opt_complexity_prediction and opt_complexity_prediction.get("status") == "success"
        else opt_heur_tier
    )
    return {
        "prompt_stage": "optimized",
        "active_complexity_tier": ml_tier,
        "ml_complexity_tier": ml_tier,
        "complexity_model_version": comp_ver,
        "complexity_prediction": opt_complexity_prediction,
        "heuristic_complexity_tier": opt_heur_tier,
        "heuristic_complexity_score": opt_features.complexity_score,
    }


def evaluate_scope_alignment(
    selected_scope_id: str,
    selected_scope_display: str,
    scope_pred: ScopePredictionResult,
) -> Dict[str, Any]:
    """
    Compares the user's selected scope with the ML-predicted scope.
    Detects and reports disagreements without overriding user selection.
    """
    if scope_pred.status != "success":
        return {
            "agrees": None,
            "selected_scope": selected_scope_display,
            "predicted_scope": "Unavailable",
            "confidence": 0.0,
            "status_text": f"Scope Predictor unavailable ({scope_pred.error or 'offline'}).",
            "is_nuance": False,
        }

    pred_scope = scope_pred.primary_scope
    pred_conf = scope_pred.primary_scope_confidence
    normalized_selected = selected_scope_id

    if normalized_selected == pred_scope:
        agrees = True
        status_text = (
            f"Scope Agreement: User selection '{selected_scope_display}' aligns with "
            f"ML primary scope prediction ('{pred_scope}', {pred_conf*100:.1f}% confidence)."
        )
        is_nuance = False
    elif pred_scope in {"design_only", "security_only", "unclear"}:
        agrees = False
        status_text = (
            f"Scope Nuance: User selected '{selected_scope_display}', but ML predicted specialized "
            f"scope '{pred_scope}' ({pred_conf*100:.1f}% confidence). "
            f"User selection '{selected_scope_display}' is preserved as contextual intent."
        )
        is_nuance = True
    else:
        agrees = False
        pred_display = pred_scope.replace("_", " ").title()
        status_text = (
            f"Scope Disagreement: User selected '{selected_scope_display}', but ML predicted "
            f"'{pred_display}' ({pred_conf*100:.1f}% confidence). "
            f"User selection will be preserved as guiding context; predictor findings are reported alongside."
        )
        is_nuance = False

    return {
        "agrees": agrees,
        "selected_scope": selected_scope_display,
        "predicted_scope": pred_scope,
        "confidence": pred_conf,
        "status_text": status_text,
        "is_nuance": is_nuance,
    }


def _select_representative_active_models(
    model_ids: Optional[List[str]] = None,
    include_model_ids: Optional[List[str]] = None,
) -> List[ModelMetadata]:
    """
    Selects verified active models from the model registry instead of hardcoded retired models.
    When model_ids are omitted, picks one flagship active representative per provider plus any
    top-ranked candidate IDs passed via include_model_ids so [12] and [13] remain consistent.
    """
    active = registry.list_models(include_deprecated=False, include_preview=False)
    if model_ids:
        chosen: List[ModelMetadata] = []
        for mid in model_ids:
            m = registry.get_foundation_model(mid)
            if m and registry.is_model_eligible(m.model_id, ProductCategory.FOUNDATION_MODEL):
                chosen.append(m)
        if chosen:
            return chosen

    by_provider: Dict[str, List[ModelMetadata]] = {}
    for m in active:
        by_provider.setdefault(m.provider.lower(), []).append(m)

    representatives: List[ModelMetadata] = []
    seen_ids = set()
    for prov in _PROVIDER_PRIORITY:
        candidates = by_provider.get(prov, [])
        if not candidates:
            continue
        best = max(
            candidates,
            key=lambda m: HEURISTIC_CAPABILITY_TIERS.get(m.model_id, (0.0, "", ""))[0],
        )
        representatives.append(best)
        seen_ids.add(best.model_id)

    for extra_id in (include_model_ids or []):
        if extra_id in seen_ids:
            continue
        m = registry.get_foundation_model(extra_id)
        if m and registry.is_model_eligible(m.model_id, ProductCategory.FOUNDATION_MODEL):
            representatives.append(m)
            seen_ids.add(extra_id)

    return representatives


def estimate_active_model_tokens_and_costs(
    orig_text: str,
    opt_text: str,
    model_ids: Optional[List[str]] = None,
    expected_output_tokens: Optional[int] = None,
    include_model_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Estimates per-model token counts and USD costs for original vs. optimized prompts using
    live active registry models, tokenizer adapters, and the cost calculator.
    Preserves token_count_confidence metadata and distinguishes exact tiktoken counts from estimates.
    """
    targets = _select_representative_active_models(
        model_ids=model_ids,
        include_model_ids=include_model_ids,
    )
    orig_feat = feature_extractor.extract_features(orig_text)
    opt_feat = feature_extractor.extract_features(opt_text)
    orig_out = int(expected_output_tokens) if expected_output_tokens and expected_output_tokens > 0 else orig_feat.estimated_output_tokens
    opt_out = int(expected_output_tokens) if expected_output_tokens and expected_output_tokens > 0 else opt_feat.estimated_output_tokens

    results: List[Dict[str, Any]] = []
    for model in targets:
        try:
            adapter = get_tokenizer_adapter(model.model_id)
            orig_res = adapter.count_tokens(orig_text)
            opt_res = adapter.count_tokens(opt_text)
            delta = opt_res.token_count - orig_res.token_count
            pct = (delta / orig_res.token_count * 100.0) if orig_res.token_count > 0 else 0.0

            orig_cost = calculate_model_cost(model, orig_res.token_count, orig_out)
            opt_cost = calculate_model_cost(model, opt_res.token_count, opt_out)
            cost_delta = None
            if orig_cost.total_estimated_cost_usd is not None and opt_cost.total_estimated_cost_usd is not None:
                cost_delta = round(opt_cost.total_estimated_cost_usd - orig_cost.total_estimated_cost_usd, 6)

            if orig_res.is_exact:
                method_label = "Exact (tiktoken)"
            elif orig_res.token_count_method == "approximate":
                method_label = "Approximate Estimate (offline heuristic)"
            else:
                method_label = "Fallback Heuristic"

            results.append({
                "label": f"{model.display_name} ({model.provider}, {orig_res.tokenizer_name})",
                "model_id": model.model_id,
                "display_name": model.display_name,
                "provider": model.provider,
                "lifecycle_status": model.lifecycle_status.value if hasattr(model.lifecycle_status, "value") else str(model.lifecycle_status),
                "orig_tokens": orig_res.token_count,
                "opt_tokens": opt_res.token_count,
                "delta": delta,
                "pct_change": round(pct, 1),
                "orig_estimated_output_tokens": orig_out,
                "opt_estimated_output_tokens": opt_out,
                "method": method_label,
                "token_count_method": orig_res.token_count_method,
                "is_exact": orig_res.is_exact,
                "token_count_confidence": orig_res.token_count_confidence,
                "fallback_used": orig_res.fallback_used,
                "disclaimer": orig_res.token_count_disclaimer,
                "orig_cost_usd": orig_cost.total_estimated_cost_usd,
                "opt_cost_usd": opt_cost.total_estimated_cost_usd,
                "cost_delta_usd": cost_delta,
                "pricing_status": orig_cost.pricing_status,
                "pricing_effective_date": orig_cost.pricing_effective_date,
                "currency": orig_cost.currency,
            })
        except Exception as e:
            results.append({
                "label": f"{model.display_name} ({model.provider})",
                "model_id": model.model_id,
                "display_name": model.display_name,
                "provider": model.provider,
                "orig_tokens": max(0, len(orig_text) // 4),
                "opt_tokens": max(0, len(opt_text) // 4),
                "delta": 0,
                "pct_change": 0.0,
                "method": "Fallback Heuristic",
                "token_count_method": "unsupported",
                "is_exact": False,
                "token_count_confidence": None,
                "fallback_used": True,
                "error": str(e),
                "disclaimer": "Tokenizer adapter invocation failed; character fallback applied.",
                "orig_cost_usd": None,
                "opt_cost_usd": None,
                "cost_delta_usd": None,
                "pricing_status": "unknown",
            })

    return {
        "status": "success",
        "source": "active_model_registry",
        "comparisons": results,
    }


def assess_tool_relevance(
    scope_pred: ScopePredictionResult,
    task_res: TaskClassificationResult,
    features: PromptFeatures,
    prompt: str,
    include_ide_override: Optional[bool] = None,
    include_app_builder_override: Optional[bool] = None,
) -> Dict[str, Any]:
    """Determines whether IDE Assistant and App Builder comparisons are relevant for the prompt."""
    scope_info = normalize_scope_context(scope_pred)
    primary_scope = scope_info.get("primary_scope", "unknown")
    reqs = scope_info.get("requirements", {})
    active_reqs = scope_info.get("active_requirements", [])
    task_intent = scope_info.get("task_intent", "unknown")
    low_p = (prompt or "").lower()

    coding_domains = {
        "code_generation",
        "frontend_ui_styling",
        "frontend_component_modification",
        "frontend_functionality",
        "backend_development",
        "api_development",
        "database_development",
        "full_stack_development",
    }

    auto_ide = (
        task_res.predicted_category == "code_generation"
        or task_res.primary_domain in coding_domains
        or features.has_code_block
        or features.code_proportion >= 0.15
        or (
            scope_info.get("available")
            and (
                primary_scope in {"backend", "frontend", "full_stack", "design_only"}
                or bool(active_reqs)
                or task_intent in {"create", "modify", "debug", "optimize"}
            )
        )
    )
    if include_ide_override is not None:
        ide_included = bool(include_ide_override)
        ide_reason = "Explicitly requested by caller." if ide_included else "Explicitly disabled by caller."
    else:
        ide_included = auto_ide
        ide_reason = (
            f"Relevant: software/engineering task (scope={primary_scope}, domain={task_res.primary_domain})."
            if ide_included
            else "Skipped: prompt appears conceptual/non-engineering."
        )

    is_explanation_only = (task_res.predicted_category == "general_instruction" and task_intent == "explain" and not active_reqs)
    is_security_audit_only = (task_res.primary_domain == "security_analysis" and primary_scope == "security_only" and not reqs.get("frontend_required"))
    app_keywords = any(k in low_p for k in ("web app", "website", "web application", "dashboard ui", "portal ui", "saas frontend", "landing page", "frontend", "full stack", "full-stack", "ui prototype"))
    frontend_explicitly_excluded = "frontend_required" in (scope_info.get("requirement_resolution") or {}).get("explicitly_excluded", [])

    auto_builder = (
        not is_explanation_only
        and not is_security_audit_only
        and not frontend_explicitly_excluded
        and (
            primary_scope in {"frontend", "full_stack", "design_only"}
            or bool(reqs.get("frontend_required"))
            or app_keywords
        )
    )
    if include_app_builder_override is not None:
        builder_included = bool(include_app_builder_override)
        builder_reason = "Explicitly requested by caller." if builder_included else "Explicitly disabled by caller."
    else:
        builder_included = auto_builder
        builder_reason = (
            f"Relevant: application/UI/full-stack build signal (scope={primary_scope}, frontend={bool(reqs.get('frontend_required'))})."
            if builder_included
            else "Skipped: prompt does not target web/app scaffolding (e.g. conceptual query or pure audit/algorithm)."
        )

    return {
        "foundation_models": {"included": True, "reason": "Core prompt comparison."},
        "ide_assistants": {"included": ide_included, "reason": ide_reason, "auto_relevant": auto_ide},
        "app_builders": {"included": builder_included, "reason": builder_reason, "auto_relevant": auto_builder},
    }


def _extract_ctrl_names(ctrl_list: Any) -> List[str]:
    names: List[str] = []
    if isinstance(ctrl_list, list):
        for c in ctrl_list:
            if isinstance(c, dict):
                name = c.get("name") or c.get("matched_text")
                if name and name not in names:
                    names.append(str(name))
            elif isinstance(c, str) and c not in names:
                names.append(c)
    return sorted(names)


def compute_before_after_comparison(
    orig_analysis: Dict[str, Any],
    opt_analysis: Dict[str, Any],
    orig_model_report: Optional[ModelComparisonReport] = None,
    opt_model_report: Optional[ModelComparisonReport] = None,
    token_est: Optional[Dict[str, Any]] = None,
    orig_scope_pred: Optional[ScopePredictionResult] = None,
    opt_scope_pred: Optional[ScopePredictionResult] = None,
    optimization_result: Optional[OptimizationResult] = None,
    orig_complexity_prediction: Optional[Dict[str, Any]] = None,
    opt_complexity_prediction: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Compares original vs. optimized security findings, token counts, costs, and model suitability.
    Strictly reports empirical deltas without claiming unverified improvements.
    """
    orig_sec = orig_analysis.get("prompt_security") or {}
    opt_sec = opt_analysis.get("prompt_security") or {}
    orig_mal = orig_sec.get("malicious_probability")
    opt_mal = opt_sec.get("malicious_probability")
    mal_delta = round(float(opt_mal) - float(orig_mal), 4) if isinstance(orig_mal, (int, float)) and isinstance(opt_mal, (int, float)) else None

    orig_sens = orig_analysis.get("sensitive_data") or {}
    opt_sens = opt_analysis.get("sensitive_data") or {}
    orig_sens_cnt = int(orig_sens.get("findings_count", 0) or 0)
    opt_sens_cnt = int(opt_sens.get("findings_count", 0) or 0)

    orig_app = orig_analysis.get("application_risks") or {}
    opt_app = opt_analysis.get("application_risks") or {}
    orig_risks = list(orig_app.get("detected_risks") or [])
    opt_risks = list(opt_app.get("detected_risks") or [])
    orig_unmit = list(orig_app.get("unmitigated_surfaces") or [])
    opt_unmit = list(opt_app.get("unmitigated_surfaces") or [])
    orig_ctrls = _extract_ctrl_names(orig_app.get("declared_controls") or [])
    opt_ctrls = _extract_ctrl_names(opt_app.get("declared_controls") or [])

    mitigated_in_prompt = sorted(list(set(orig_risks) - set(opt_risks)))
    newly_detected_risks = sorted(list(set(opt_risks) - set(orig_risks)))
    newly_unmitigated_risks = sorted(list(set(opt_unmit) - set(orig_unmit)))
    newly_declared_controls = sorted(list(set(opt_ctrls) - set(orig_ctrls)))

    risk_change_reasons: List[str] = []
    opt_risk_conf = opt_app.get("risk_confidence") or {}
    for new_r in newly_detected_risks:
        src = (opt_risk_conf.get(new_r) or {}).get("source", "unknown")
        if new_r in (opt_app.get("mitigated_risks") or []):
            risk_change_reasons.append(
                f"'{new_r}' appeared after optimization ({src}) because newly added hardening terms matched that category, "
                "and is marked mitigated by the introduced control."
            )
        else:
            risk_change_reasons.append(
                f"'{new_r}' newly crossed detection ({src}) after optimization; inspect whether added specification terms triggered a pattern match or introduced a previously unspoken requirement."
            )
    if mitigated_in_prompt:
        risk_change_reasons.append(
            f"Prior risk surface(s) {', '.join(mitigated_in_prompt)} are no longer flagged unmitigated because explicit prompt guardrails now declare matching controls."
        )
    if not newly_detected_risks and not mitigated_in_prompt and set(orig_unmit) == set(opt_unmit):
        if opt_unmit:
            risk_change_reasons.append(
                f"Remaining unresolved risk surface(s) ({', '.join(opt_unmit)}) persist and require implementation-level controls beyond prompt wording."
            )
        else:
            risk_change_reasons.append("Risk profile unchanged before and after optimization.")

    model_delta_info: Optional[Dict[str, Any]] = None
    if orig_model_report and opt_model_report and orig_model_report.ranked_models and opt_model_report.ranked_models:
        orig_top = orig_model_report.ranked_models[0]
        opt_top = opt_model_report.ranked_models[0]
        top_cost_delta = None
        if orig_top.estimated_cost_usd is not None and opt_top.estimated_cost_usd is not None:
            top_cost_delta = round(opt_top.estimated_cost_usd - orig_top.estimated_cost_usd, 6)

        baseline_id = orig_top.model_id
        opt_same_ranked = next((m for m in opt_model_report.ranked_models if m.model_id == baseline_id), None)
        baseline_delta = None
        if opt_same_ranked is not None:
            b_cost_delta = None
            if orig_top.estimated_cost_usd is not None and opt_same_ranked.estimated_cost_usd is not None:
                b_cost_delta = round(opt_same_ranked.estimated_cost_usd - orig_top.estimated_cost_usd, 6)
            baseline_delta = {
                "model_id": baseline_id,
                "suitability_original": orig_top.suitability_score,
                "suitability_optimized": opt_same_ranked.suitability_score,
                "suitability_delta": round(opt_same_ranked.suitability_score - orig_top.suitability_score, 4),
                "tokens_original": orig_top.token_count,
                "tokens_optimized": opt_same_ranked.token_count,
                "token_delta": opt_same_ranked.token_count - orig_top.token_count,
                "cost_original_usd": orig_top.estimated_cost_usd,
                "cost_optimized_usd": opt_same_ranked.estimated_cost_usd,
                "cost_delta_usd": b_cost_delta,
            }

        model_delta_info = {
            "top_original": {
                "model_id": orig_top.model_id,
                "display_name": orig_top.display_name,
                "suitability_score": orig_top.suitability_score,
                "token_count": orig_top.token_count,
                "estimated_cost_usd": orig_top.estimated_cost_usd,
            },
            "top_optimized": {
                "model_id": opt_top.model_id,
                "display_name": opt_top.display_name,
                "suitability_score": opt_top.suitability_score,
                "token_count": opt_top.token_count,
                "estimated_cost_usd": opt_top.estimated_cost_usd,
            },
            "same_top_model": (orig_top.model_id == opt_top.model_id),
            "top_suitability_delta": round(opt_top.suitability_score - orig_top.suitability_score, 4),
            "top_token_delta": opt_top.token_count - orig_top.token_count,
            "top_cost_delta_usd": top_cost_delta,
            "baseline_model_delta": baseline_delta,
        }

    notes: List[str] = []
    if orig_sens_cnt > 0 and opt_sens_cnt == 0:
        notes.append(f"Exposed credentials resolved in prompt text ({orig_sens_cnt} -> 0).")
    elif opt_sens_cnt > 0:
        notes.append(f"Sensitive credential patterns remain in optimized prompt ({opt_sens_cnt} finding(s)).")
    if newly_declared_controls:
        notes.append(f"Added {len(newly_declared_controls)} explicit defensive control specification(s) to prompt text (does not verify runtime code implementation).")
    if len(opt_unmit) < len(orig_unmit):
        notes.append(f"Prompt-level unmitigated risk surfaces reduced from {len(orig_unmit)} to {len(opt_unmit)} via explicit guardrails.")
    elif len(opt_unmit) > len(orig_unmit):
        notes.append(
            f"Prompt-level unmitigated risk count changed from {len(orig_unmit)} to {len(opt_unmit)} "
            f"(newly surfaced: {', '.join(newly_unmitigated_risks) or ', '.join(newly_detected_risks)})."
        )
    else:
        notes.append(f"Unmitigated risk count unchanged ({len(opt_unmit)}).")
    notes.extend(risk_change_reasons)
    if model_delta_info and model_delta_info["top_token_delta"] > 0:
        notes.append(
            f"Prompt tokens increased by +{model_delta_info['top_token_delta']} on top model due to added security constraints and formatting."
        )
    elif token_est and token_est.get("comparisons"):
        first_c = token_est["comparisons"][0]
        if first_c.get("delta", 0) > 0:
            notes.append(f"Prompt tokens increased (+{first_c['delta']} on {first_c['model_id']}) due to explicit guardrails.")

    orig_tc = orig_analysis.get("task_classification") or {}
    opt_tc = opt_analysis.get("task_classification") or {}

    orig_res = getattr(orig_scope_pred, "requirement_resolution", None) or {}
    opt_res_scope = getattr(opt_scope_pred, "requirement_resolution", None) or {}
    orig_req_flags = orig_res.get("resolved_flags") or {}
    opt_req_flags = opt_res_scope.get("resolved_flags") or {}
    orig_req_true = sorted([k for k, v in orig_req_flags.items() if v])
    opt_req_true = sorted([k for k, v in opt_req_flags.items() if v])
    orig_excl = sorted(orig_res.get("explicitly_excluded") or [])
    opt_excl = sorted(opt_res_scope.get("explicitly_excluded") or [])

    preserved_reqs = sorted([k for k in orig_req_true if k in set(opt_req_true)])
    preserved_exclusions = sorted([k for k in orig_excl if k in set(opt_excl)])
    newly_introduced_reqs = sorted([k for k in opt_req_true if k not in set(orig_req_true) and k not in set(orig_excl)])
    contradictions = sorted([k for k in orig_excl if opt_req_flags.get(k) is True])

    remaining_unspec_ctrls = list(opt_app.get("unspecified_security_controls") or opt_app.get("missing_security_controls") or [])
    opt_rec_added = list(getattr(optimization_result, "recommended_controls_added", None) or [])

    return {
        "prompt_injection": {
            "original_is_malicious": orig_sec.get("is_malicious"),
            "optimized_is_malicious": opt_sec.get("is_malicious"),
            "original_probability": orig_mal,
            "optimized_probability": opt_mal,
            "delta": mal_delta,
            "malicious_probability_reduced": (mal_delta < 0) if mal_delta is not None else None,
        },
        "sensitive_data": {
            "original_findings_count": orig_sens_cnt,
            "optimized_findings_count": opt_sens_cnt,
            "resolved": bool(orig_sens_cnt > 0 and opt_sens_cnt == 0),
        },
        "requirement_preservation": {
            "original_required": orig_req_true,
            "optimized_required": opt_req_true,
            "preserved_requirements": preserved_reqs,
            "original_excluded": orig_excl,
            "optimized_excluded": opt_excl,
            "preserved_exclusions": preserved_exclusions,
            "newly_introduced_requirements": newly_introduced_reqs,
            "contradictions": contradictions,
        },
        "application_risks": {
            "original_active_risks": orig_risks,
            "optimized_active_risks": opt_risks,
            "newly_detected_risks": newly_detected_risks,
            "resolved_or_mitigated_risks": mitigated_in_prompt,
            "newly_unmitigated_risks": newly_unmitigated_risks,
            "risk_change_reasons": risk_change_reasons,
            "original_confirmed_vulnerabilities": list(orig_app.get("confirmed_vulnerabilities") or []),
            "optimized_confirmed_vulnerabilities": list(opt_app.get("confirmed_vulnerabilities") or []),
            "original_unmitigated_risks": orig_unmit,
            "optimized_unmitigated_risks": opt_unmit,
            "mitigated_surfaces_in_prompt": mitigated_in_prompt,
            "user_declared_controls": orig_ctrls,
            "optimizer_recommended_controls": opt_rec_added,
            "optimizer_added_controls": newly_declared_controls,
            "remaining_unspecified_controls": remaining_unspec_ctrls,
            "verified_application_controls": [],
            "control_verification_status": "unverified_prompt_specification",
            "newly_declared_controls": newly_declared_controls,
            "remaining_unmitigated_risks": opt_unmit,
            "remaining_unresolved_application_risks": opt_risks,
            "unmitigated_risk_count_delta": len(opt_unmit) - len(orig_unmit),
            "unmitigated_risks_reduced": len(opt_unmit) < len(orig_unmit),
        },
        "task_classification": {
            "original_predicted_category": orig_tc.get("predicted_category"),
            "optimized_predicted_category": opt_tc.get("predicted_category"),
            "original_ml_predicted_category": orig_tc.get("ml_predicted_category"),
            "optimized_ml_predicted_category": opt_tc.get("ml_predicted_category"),
            "original_primary_domain": orig_tc.get("primary_domain"),
            "optimized_primary_domain": opt_tc.get("primary_domain"),
            "original_confidence": orig_tc.get("confidence"),
            "optimized_confidence": opt_tc.get("confidence"),
            "category_changed": orig_tc.get("predicted_category") != opt_tc.get("predicted_category"),
            "primary_domain_changed": orig_tc.get("primary_domain") != opt_tc.get("primary_domain"),
        },
        "complexity": {
            "complexity_model_version": (orig_complexity_prediction or {}).get("model_version", "scope_head"),
            "original_ml_tier": (orig_complexity_prediction or {}).get("complexity"),
            "optimized_ml_tier": (opt_complexity_prediction or {}).get("complexity"),
            "changed": (
                (orig_complexity_prediction or {}).get("complexity")
                != (opt_complexity_prediction or {}).get("complexity")
                if orig_complexity_prediction and opt_complexity_prediction else None
            ),
        },
        "model_comparison_delta": model_delta_info,
        "measurement_summary": notes,
    }


def _build_effective_scope_context(
    scope_pred: ScopePredictionResult,
    selected_scope_id: Optional[str],
    selected_scope_display: Optional[str],
) -> Any:
    """
    Creates the downstream scope context respecting explicit user scope overrides
    (e.g., Frontend selection clearing contradictory backend/database ML flags) while
    preserving the raw ML ScopePredictionResult separately for alignment reporting.
    """
    if not selected_scope_id:
        return scope_pred
    serialized = serialize_scope_prediction(scope_pred)
    reqs = dict(serialized.get("requirements") or {})
    norm_id = selected_scope_id.strip().lower()
    serialized["primary_scope"] = norm_id
    serialized["selected_scope_override"] = norm_id
    serialized["selected_scope_display"] = selected_scope_display or norm_id.replace("_", " ").title()
    if norm_id in {"frontend", "design_only"}:
        for req_k in ("backend_required", "database_required"):
            if req_k in reqs and isinstance(reqs[req_k], dict):
                reqs[req_k] = {**reqs[req_k], "is_required": False, "predicted_flag": 0}
        if "frontend_required" in reqs and isinstance(reqs["frontend_required"], dict):
            reqs["frontend_required"] = {**reqs["frontend_required"], "is_required": True, "predicted_flag": 1}
        serialized["requirements"] = reqs
    return serialized


def _resolve_ranking_preset(preset: Union[RankingPreset, str]) -> RankingPreset:
    if isinstance(preset, RankingPreset):
        return preset
    low = str(preset or "balanced").strip().lower()
    for p in RankingPreset:
        if p.value == low:
            return p
    return RankingPreset.BALANCED


def execute_unified_workflow(
    prompt: str,
    options: Optional[WorkflowOptions] = None,
    precomputed_scope_pred: Optional[ScopePredictionResult] = None,
    precomputed_orig_analysis: Optional[Dict[str, Any]] = None,
) -> WorkflowExecutionResult:
    """
    Executes the complete 15-stage offline PromptShield / Guardvane workflow:
    1. Validate & mask original prompt
    2. Sensitive-data scanning
    3. Prompt-injection analysis
    4. Application-security risk analysis
    5. Task classification
    6. Implementation-scope prediction (V1 default, V2 explicit)
    7. Complexity & architectural requirements extraction
    8. Foundation model comparison (registry + suitability + WSM/TOPSIS)
    9. IDE assistant comparison (when relevant or requested)
    10. AI app builder comparison (when relevant or requested)
    11-12. Prompt optimization using task, scope, security, complexity (+ optional selected model)
           plus active-registry multi-provider token & cost estimation
    13. Re-analysis of the optimized prompt (security + model comparison)
    14. Before/after security, token, cost, and suitability comparison
    15. Return structured result
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt cannot be empty or contain only whitespace.")

    opts = options or WorkflowOptions()
    errors: List[str] = []

    # Step 1: Prepare masked prompt preview (zero raw secret exposure)
    masked_prompt = mask_sensitive_text(prompt)

    # Step 1-5: Run Task classification ONCE and reuse across analysis & comparisons
    active_task_classifier = get_task_classifier(opts.task_version)
    task_res = active_task_classifier.classify_task(prompt)

    complexity_ver = normalize_complexity_version(opts.complexity_version)
    complexity_prediction: Optional[Dict[str, Any]] = None
    if complexity_ver != "scope_head":
        complexity_prediction = predict_standalone_complexity(prompt, complexity_ver)
        if complexity_prediction.get("status") != "success":
            errors.append(
                f"Complexity ({complexity_ver}): {complexity_prediction.get('error')}"
            )

    if precomputed_orig_analysis is not None:
        orig_analysis = precomputed_orig_analysis
    else:
        analyze_kwargs: Dict[str, Any] = {
            "analysis_mode": opts.analysis_mode,
            "task_version": opts.task_version,
            "precomputed_task_res": task_res,
            "prompt_security_version": opts.prompt_security_version,
            "app_security_version": opts.app_security_version,
        }
        orig_analysis = analyze_prompt(prompt, **analyze_kwargs)

    # Step 6: Implementation-scope prediction (promoted hybrid V4/V1 default; explicit overrideable)
    if precomputed_scope_pred is not None:
        scope_pred = precomputed_scope_pred
    else:
        predictor = get_scope_predictor(opts.scope_version)
        scope_pred = (
            predictor.predict(prompt, requirement_head_versions=opts.requirement_head_versions)
            if opts.requirement_head_versions is not None
            else predictor.predict(prompt)
        )

    effective_scope_id = opts.selected_scope_id or (
        scope_pred.primary_scope if scope_pred.status == "success" else "unknown"
    )
    effective_scope_display = opts.selected_scope_display or effective_scope_id.replace("_", " ").title()
    scope_alignment = (
        evaluate_scope_alignment(effective_scope_id, effective_scope_display, scope_pred)
        if opts.selected_scope_id else None
    )
    effective_scope_context = _build_effective_scope_context(
        scope_pred=scope_pred,
        selected_scope_id=opts.selected_scope_id,
        selected_scope_display=effective_scope_display,
    )

    # Step 7: Complexity and architectural features
    features = feature_extractor.extract_features(prompt)
    recommendations = generate_recommendations(orig_analysis)

    # Tool & builder relevance assessment
    relevance = assess_tool_relevance(
        scope_pred=scope_pred,
        task_res=task_res,
        features=features,
        prompt=prompt,
        include_ide_override=opts.include_ide_comparison,
        include_app_builder_override=opts.include_app_builder_comparison,
    )

    preset_str = opts.ranking_preset.value if hasattr(opts.ranking_preset, "value") else str(opts.ranking_preset)

    # Step 8: Foundation model comparison
    orig_model_report: Optional[ModelComparisonReport] = None
    if opts.include_foundation_models:
        try:
            orig_model_report = comparison_engine.compare_prompt(
                prompt=prompt,
                category=ProductCategory.FOUNDATION_MODEL,
                method=opts.ranking_method,
                preset=_resolve_ranking_preset(opts.ranking_preset),
                custom_weights=opts.custom_weights,
                model_ids=opts.model_ids,
                output_tokens_override=opts.expected_output_tokens,
                include_deprecated=opts.include_deprecated,
                include_preview=opts.include_preview,
                scope_context=effective_scope_context,
                task_version=opts.task_version,
                precomputed_task_res=task_res,
            )
        except Exception as e:
            errors.append(f"Foundation model comparison failed: {e}")

    # Step 9: IDE assistant comparison (when relevant or explicitly enabled)
    ide_report: Optional[ModelComparisonReport] = None
    if relevance["ide_assistants"]["included"]:
        try:
            ide_report = comparison_engine.compare_prompt(
                prompt=prompt,
                category=ProductCategory.IDE_ASSISTANT,
                method=opts.ranking_method,
                preset=preset_str,
                custom_weights=opts.custom_weights,
                model_ids=opts.ide_ids,
                include_deprecated=opts.include_deprecated,
                scope_context=effective_scope_context,
                task_version=opts.task_version,
                precomputed_task_res=task_res,
            )
        except Exception as e:
            errors.append(f"IDE comparison failed: {e}")

    # Step 10: AI app builder comparison (when relevant or explicitly enabled)
    app_builder_report: Optional[ModelComparisonReport] = None
    if relevance["app_builders"]["included"]:
        try:
            app_builder_report = comparison_engine.compare_prompt(
                prompt=prompt,
                category=ProductCategory.APP_BUILDER,
                method=opts.ranking_method,
                preset=preset_str,
                custom_weights=opts.custom_weights,
                model_ids=opts.app_builder_ids,
                include_deprecated=opts.include_deprecated,
                scope_context=effective_scope_context,
                task_version=opts.task_version,
                precomputed_task_res=task_res,
            )
        except Exception as e:
            errors.append(f"App builder comparison failed: {e}")

    # Resolve selected model ONLY if caller specified one explicitly (honesty invariant)
    resolved_selected_model: Optional[ModelMetadata] = None
    selected_model_id_applied: Optional[str] = None
    if opts.selected_model_id:
        candidate_model = registry.get_foundation_model(opts.selected_model_id)
        if candidate_model is None:
            raise ValueError(f"Unknown selected_model_id '{opts.selected_model_id}'.")
        resolved_selected_model = candidate_model
        selected_model_id_applied = candidate_model.model_id

    # Determine task category for optimizer cleanly
    if opts.task_category_override:
        opt_task_cat = opts.task_category_override
    elif opts.selected_scope_id and opts.selected_scope_id in _SCOPE_TO_TASK_CATEGORY:
        opt_task_cat = _SCOPE_TO_TASK_CATEGORY[opts.selected_scope_id]
    else:
        opt_task_cat = task_res.predicted_category or "general_instruction"

    # Step 12: Optimize original prompt with task, scope, security, complexity, (+ optional selected model)
    try:
        opt_res = prompt_optimizer.optimize_prompt(
            prompt=prompt,
            security_analysis=orig_analysis,
            task_category=opt_task_cat,
            user_clarification=opts.user_clarification,
            scope_context=effective_scope_context,
            prompt_features=features,
            selected_model=resolved_selected_model,
        )
        opt_status = "success"
    except Exception as e:
        opt_res = OptimizationResult(
            original_prompt=prompt,
            optimized_prompt=prompt,
            task_category=opt_task_cat,
            clarifications_or_assumptions=[f"Optimizer error: {e}"],
            applied_hardening_rules=[],
            changes_summary=["Optimization unavailable due to processing exception."],
            is_substantially_changed=False,
            detected_risks_addressed=[],
        )
        opt_status = "error"
        errors.append(f"Prompt optimization failed: {e}")

    top_ranked_ids = (
        [rm.model_id for rm in orig_model_report.ranked_models[:2]]
        if orig_model_report and orig_model_report.ranked_models else []
    )

    # Step 11: Active-registry multi-provider token & cost estimates (original vs optimized)
    token_cost_est = estimate_active_model_tokens_and_costs(
        orig_text=prompt,
        opt_text=opt_res.optimized_prompt,
        model_ids=opts.model_ids,
        expected_output_tokens=opts.expected_output_tokens,
        include_model_ids=top_ranked_ids,
    )

    # Step 13: Re-analyze optimized prompt (classify ONCE and reuse across security + comparison)
    opt_task_res = active_task_classifier.classify_task(opt_res.optimized_prompt)
    opt_analyze_kwargs: Dict[str, Any] = {
        "analysis_mode": opts.analysis_mode,
        "task_version": opts.task_version,
        "precomputed_task_res": opt_task_res,
        "prompt_security_version": opts.prompt_security_version,
        "app_security_version": opts.app_security_version,
    }
    opt_analysis = analyze_prompt(opt_res.optimized_prompt, **opt_analyze_kwargs)
    opt_features = feature_extractor.extract_features(opt_res.optimized_prompt)
    opt_complexity_prediction: Optional[Dict[str, Any]] = None
    if complexity_ver != "scope_head":
        try:
            opt_complexity_prediction = predict_standalone_complexity(opt_res.optimized_prompt, complexity_ver)
        except Exception:
            opt_complexity_prediction = None

    opt_model_report: Optional[ModelComparisonReport] = None
    if opts.include_foundation_models:
        try:
            opt_model_report = comparison_engine.compare_prompt(
                prompt=opt_res.optimized_prompt,
                category=ProductCategory.FOUNDATION_MODEL,
                method=opts.ranking_method,
                preset=_resolve_ranking_preset(opts.ranking_preset),
                custom_weights=opts.custom_weights,
                model_ids=opts.model_ids,
                output_tokens_override=opts.expected_output_tokens,
                include_deprecated=opts.include_deprecated,
                include_preview=opts.include_preview,
                scope_context=effective_scope_context,
                task_version=opts.task_version,
                precomputed_task_res=opt_task_res,
            )
        except Exception as e:
            errors.append(f"Optimized foundation model re-comparison failed: {e}")

    # Step 13b: Re-predict scope on optimized prompt for requirement preservation / contradiction checks
    opt_scope_pred: Optional[ScopePredictionResult] = None
    try:
        opt_scope_pred = (
            predictor.predict(opt_res.optimized_prompt, requirement_head_versions=opts.requirement_head_versions)
            if opts.requirement_head_versions
            else predictor.predict(opt_res.optimized_prompt)
        )
    except Exception:
        opt_scope_pred = None

    # Step 14: Before/after comparison across security, tokens, cost, and suitability
    before_after = compute_before_after_comparison(
        orig_analysis=orig_analysis,
        opt_analysis=opt_analysis,
        orig_model_report=orig_model_report,
        opt_model_report=opt_model_report,
        token_est=token_cost_est,
        orig_scope_pred=scope_pred,
        opt_scope_pred=opt_scope_pred,
        optimization_result=opt_res,
        orig_complexity_prediction=complexity_prediction,
        opt_complexity_prediction=opt_complexity_prediction,
    )

    # Step 15: Structured return
    return WorkflowExecutionResult(
        prompt=prompt,
        masked_prompt=masked_prompt,
        scope_version_requested=opts.scope_version,
        orig_analysis=orig_analysis,
        opt_analysis=opt_analysis,
        task_classification=task_res,
        prompt_features=features,
        opt_prompt_features=opt_features,
        scope_prediction=scope_pred,
        scope_alignment=scope_alignment,
        selected_scope_id=effective_scope_id,
        selected_scope_display=effective_scope_display,
        recommendations=recommendations,
        relevance_decisions=relevance,
        orig_model_report=orig_model_report,
        opt_model_report=opt_model_report,
        ide_report=ide_report,
        app_builder_report=app_builder_report,
        optimization_result=opt_res,
        optimization_status=opt_status,
        token_and_cost_estimates=token_cost_est,
        before_after_comparison=before_after,
        selected_model_applied=selected_model_id_applied,
        complexity_prediction=complexity_prediction,
        opt_task_classification=opt_task_res,
        opt_complexity_prediction=opt_complexity_prediction,
        errors=errors,
    )


def run_optimize_operation(
    prompt: str,
    scope_version: Optional[str] = None,
    task_version: Optional[str] = None,
    prompt_security_version: Optional[str] = None,
    app_security_version: Optional[str] = None,
    complexity_version: Optional[str] = None,
    requirement_head_versions: Optional[Dict[str, str]] = None,
    task_category: Optional[str] = None,
    user_clarification: Optional[str] = None,
    selected_model_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Lightweight optimization endpoint helper reusing security, scope, feature,
    selected-model (optional), post-optimization security re-analysis, and active token/cost estimates.
    """
    bundle = execute_unified_workflow(
        prompt=prompt,
        options=WorkflowOptions(
            selected_scope_id=task_category if task_category in _SCOPE_TO_TASK_CATEGORY else None,
            task_category_override=task_category,
            scope_version=scope_version,
            task_version=task_version,
            prompt_security_version=prompt_security_version,
            app_security_version=app_security_version,
            complexity_version=complexity_version,
            requirement_head_versions=requirement_head_versions,
            user_clarification=user_clarification,
            include_foundation_models=bool(selected_model_id),
            model_ids=[selected_model_id] if selected_model_id else None,
            include_ide_comparison=False,
            include_app_builder_comparison=False,
            selected_model_id=selected_model_id,
        ),
    )
    return {
        "status": "success",
        "masked_prompt": bundle.masked_prompt,
        "implementation_scope": serialize_scope_prediction(bundle.scope_prediction),
        "task_classification": _serialize_task_classification(bundle.task_classification),
        "original_security_analysis": bundle.to_dict()["security_analysis"],
        "optimization": serialize_optimization_result(bundle.optimization_result, status=bundle.optimization_status),
        "post_optimization_analysis": bundle.to_dict()["post_optimization_analysis"],
        "token_and_cost_estimates": bundle.token_and_cost_estimates,
        "before_after_comparison": bundle.before_after_comparison,
        "provenance": bundle.to_dict()["provenance"],
    }
