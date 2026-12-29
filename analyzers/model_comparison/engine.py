"""
PromptShield AI — Multi-Category Comparison Engine Orchestrator.
================================================================
Coordinates local feature extraction, task classification, token counting,
cost estimation, suitability scoring, and multi-criteria ranking across:
- Category A: Foundation Models (OpenAI GPT, Google Gemini, Anthropic Claude, xAI Grok)
- Category B: IDEs & Coding Assistants (Cursor, Windsurf, GitHub Copilot, Google Antigravity)
- Category C: AI App Builders (Vercel v0, Bolt.new, Lovable, Replit)

Enforces complete offline execution without external API dependencies.
Maintains strict category separation: candidates from one category are never mixed
or ranked alongside candidates from another category.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

from analyzers.model_comparison.registry import (
    ModelMetadata,
    IDEProductMetadata,
    AppBuilderMetadata,
    ProductCategory,
    ProductAvailability,
    LifecycleStatus,
    registry
)
from analyzers.model_comparison.tokenizer_adapters import get_tokenizer_adapter
from analyzers.model_comparison.feature_extractor import PromptFeatures, feature_extractor
from analyzers.model_comparison.task_classifier import (
    TaskClassificationResult,
    get_task_classifier,
    task_classifier,
)
from analyzers.model_comparison.cost_calculator import CostBreakdown, calculate_model_cost
from analyzers.model_comparison.suitability import calculate_suitability
from analyzers.implementation_scope_predictor import normalize_scope_context
from analyzers.model_comparison.ranker import (
    CandidateEvaluation,
    RankedModel,
    RankedProduct,
    RankingMethod,
    RankingPreset,
    rank_models,
    rank_products,
    resolve_product_preset,
    validate_and_normalize_weights
)


@dataclass
class ModelComparisonDetails:
    """Detailed specifications and costing for a foundation model."""
    model_id: str
    display_name: str
    provider: str
    context_window_tokens: int
    token_count: int
    token_count_method: str  # "exact", "approximate", "unsupported"
    is_exact_token_count: bool
    estimated_output_tokens: int
    cost_breakdown: CostBreakdown
    suitability_score: float
    capabilities: List[str]
    strengths: List[str]
    provenance: Dict[str, str]
    lifecycle_status: str = "active"
    source_url: str = ""
    verification_date: str = "2026-12-02"
    last_audit_date: str = "2026-12-02"
    unverified_fields: List[str] = field(default_factory=list)
    token_count_confidence: Optional[float] = None
    token_count_disclaimer: str = ""
    token_fallback_used: bool = False
    token_error_message: Optional[str] = None
    official_api_method: str = ""
    output_token_source: str = "heuristic_rule_estimate"


@dataclass
class ProductComparisonDetails:
    """Detailed specifications and pricing for an IDE or App Builder product."""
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
    last_audit_date: str = "2026-12-02"
    unverified_fields: List[str] = field(default_factory=list)
    score_basis: str = "manual_rubric_heuristic_evaluation"


@dataclass
class ModelComparisonReport:
    """Unified report containing comparison results for the selected category."""
    prompt_text: str
    prompt_features: PromptFeatures
    task_classification: TaskClassificationResult
    ranking_method: str
    ranking_preset: str
    applied_weights: Dict[str, float]
    category: str = "foundation_model"
    ranked_models: List[RankedModel] = field(default_factory=list)
    model_details: Dict[str, ModelComparisonDetails] = field(default_factory=dict)
    ranked_products: Optional[List[RankedProduct]] = None
    product_details: Optional[Dict[str, ProductComparisonDetails]] = None
    provenance_declarations: Dict[str, str] = field(default_factory=dict)
    scope_context_applied: Optional[Dict[str, Any]] = None


def _format_task_classifier_provenance(task_res: TaskClassificationResult) -> str:
    """Format Task Classifier provenance string consistently across comparison categories."""
    ver = getattr(task_res, "model_version", "v1")
    ml_cat = getattr(task_res, "ml_predicted_category", None)
    return f"LocalTaskClassifier ({ver}, ml_predicted={ml_cat})"


class ModelComparisonEngine:
    """Orchestrates multi-category comparison, costing, and ranking."""

    def __init__(self):
        self.registry = registry
        self.feature_extractor = feature_extractor
        self.task_classifier = task_classifier

    def compare_prompt(
        self,
        prompt: str,
        category: ProductCategory = ProductCategory.FOUNDATION_MODEL,
        method: RankingMethod = RankingMethod.WEIGHTED_SUM,
        preset: Union[RankingPreset, str] = RankingPreset.BALANCED,
        custom_weights: Optional[Dict[str, float]] = None,
        model_ids: Optional[List[str]] = None,
        output_tokens_override: Optional[int] = None,
        include_deprecated: bool = False,
        include_preview: bool = False,
        scope_context: Optional[Any] = None,
        task_version: Optional[str] = None,
        precomputed_task_res: Optional[TaskClassificationResult] = None,
        request_context: Optional[Any] = None,
    ) -> ModelComparisonReport:
        """
        Runs local prompt analysis, feature extraction, and multi-criteria ranking
        for the designated category (foundation_model, ide_assistant, or app_builder).
        """
        scope_info = normalize_scope_context(scope_context)
        scope_snapshot = scope_info if scope_info.get("available") else None
        # 1. Feature Extraction (runs locally once per unique prompt via RequestContext when supplied)
        features = (
            request_context.get_or_compute_features(prompt, self.feature_extractor.extract_features)
            if request_context is not None
            else self.feature_extractor.extract_features(prompt)
        )
        if output_tokens_override is not None and output_tokens_override > 0:
            output_tokens = int(output_tokens_override)
            output_token_source = "user_override"
        else:
            output_tokens = features.estimated_output_tokens
            output_token_source = "heuristic_rule_estimate"

        # 2. Local Task Classification (runs locally for all requests)
        from analyzers.model_registry import get_default_model_version
        default_tc_ver = get_default_model_version("task_version", "v5")
        eff_tc_ver = task_version or default_tc_ver
        if precomputed_task_res is not None:
            task_res = precomputed_task_res
        elif request_context is not None:
            task_res = request_context.get_or_compute_task(
                eff_tc_ver, prompt, lambda t: get_task_classifier(task_version).classify_task(t)
            )
        else:
            clf = get_task_classifier(task_version)
            task_res = clf.classify_task(prompt)

        preset_str = preset.value if hasattr(preset, "value") else str(preset or "balanced").strip().lower()

        # ===================================================================
        # ===================================================================
        # Category A: Foundation Models
        # ===================================================================
        if category == ProductCategory.FOUNDATION_MODEL:
            # Model Selection with single consistent registry snapshot
            if model_ids:
                target_models = []
                for mid in model_ids:
                    m = self.registry.get_foundation_model(mid)
                    if m and (include_deprecated or self.registry.is_model_eligible(m.model_id, category, include_preview=include_preview)):
                        target_models.append(m)
            else:
                target_models = self.registry.list_models(
                    include_deprecated=include_deprecated,
                    include_preview=include_preview
                )

            candidates: List[CandidateEvaluation] = []
            details_map: Dict[str, ModelComparisonDetails] = {}

            ranking_preset_enum = None
            for p in RankingPreset:
                if p.value == preset_str:
                    ranking_preset_enum = p
                    break
            if ranking_preset_enum is None:
                supported = ", ".join(p.value for p in RankingPreset)
                raise ValueError(f"Unsupported ranking preset '{preset_str}' for foundation models. Supported: {supported}")

            for model in target_models:
                adapter = get_tokenizer_adapter(model.model_id)
                tok_res = (
                    request_context.get_or_compute_token_count(model.model_id, prompt, lambda a=adapter: a.count_tokens(prompt))
                    if request_context is not None
                    else adapter.count_tokens(prompt)
                )

                cost = calculate_model_cost(
                    model=model,
                    input_tokens=tok_res.token_count,
                    estimated_output_tokens=output_tokens
                )

                suitability = calculate_suitability(
                    model=model,
                    features=features,
                    predicted_task=task_res.predicted_category,
                    task_confidence=task_res.confidence,
                    task_result=task_res,
                    scope_context=scope_context,
                    input_token_count=tok_res.token_count,
                )

                candidates.append(CandidateEvaluation(
                    model_id=model.model_id,
                    display_name=model.display_name,
                    provider=model.provider,
                    token_count=tok_res.token_count,
                    token_count_method=tok_res.token_count_method,
                    suitability_score=suitability,
                    total_cost_usd=cost.total_estimated_cost_usd,
                    input_cost_usd=cost.input_cost_usd,
                    output_cost_usd=cost.output_cost_usd,
                    context_window_tokens=model.context_window_tokens,
                    lifecycle_status=model.lifecycle_status.value if hasattr(model.lifecycle_status, "value") else str(model.lifecycle_status),
                    latency_ms=None,
                    pricing_date=cost.pricing_effective_date,
                    pricing_status=cost.pricing_status,
                    estimated_output_tokens=output_tokens,
                    input_cost_per_m=model.pricing.input_cost_per_m,
                    output_cost_per_m=model.pricing.output_cost_per_m,
                    token_count_confidence=tok_res.token_count_confidence,
                    token_count_disclaimer=tok_res.token_count_disclaimer
                ))

                if tok_res.is_exact:
                    tok_prov = "exact_local_bpe"
                elif tok_res.token_count_method == "unsupported":
                    tok_prov = "unsupported_char_fallback"
                else:
                    tok_prov = "unvalidated_offline_estimate"

                if cost.pricing_status != "known":
                    out_cost_prov = "unknown_unverified"
                elif output_token_source == "user_override":
                    out_cost_prov = "calculated_from_user_output_tokens_override"
                else:
                    out_cost_prov = "estimated_from_heuristic_response_length_and_published_pricing"

                details_map[model.model_id] = ModelComparisonDetails(
                    model_id=model.model_id,
                    display_name=model.display_name,
                    provider=model.provider,
                    context_window_tokens=model.context_window_tokens,
                    token_count=tok_res.token_count,
                    token_count_method=tok_res.token_count_method,
                    is_exact_token_count=tok_res.is_exact,
                    estimated_output_tokens=output_tokens,
                    cost_breakdown=cost,
                    suitability_score=suitability,
                    capabilities=model.capabilities,
                    strengths=model.strengths,
                    provenance={
                        "token_count": tok_prov,
                        "official_tokenizer_api": tok_res.official_api_method,
                        "catalog_snapshot": "static_2026_12_02_catalog (not live-verified against remote provider APIs)",
                        "input_cost": "calculated_from_token_count_and_published_pricing" if cost.pricing_status == "known" else "unknown_unverified",
                        "output_cost": out_cost_prov,
                        "output_token_source": output_token_source,
                        "task_category": f"predicted_by_local_ml_model (confidence: {task_res.confidence})",
                        "task_classifier_version": getattr(task_res, "model_version", "v1"),
                        "suitability_score": "manual_heuristic_tier_assignment_and_structural_features",
                        "latency": "unavailable (not measured or fabricated offline)",
                        "external_benchmark_scores": "unavailable (not fabricated offline)",
                        "billing_note": tok_res.billing_disclaimer
                    },
                    lifecycle_status=model.lifecycle_status.value if hasattr(model.lifecycle_status, "value") else str(model.lifecycle_status),
                    source_url=model.source_url,
                    verification_date=model.verification_date,
                    last_audit_date=getattr(model, "last_audit_date", "2026-12-02"),
                    unverified_fields=getattr(model, "unverified_fields", []),
                    token_count_confidence=tok_res.token_count_confidence,
                    token_count_disclaimer=tok_res.token_count_disclaimer,
                    token_fallback_used=tok_res.fallback_used,
                    token_error_message=tok_res.error_message,
                    official_api_method=tok_res.official_api_method,
                    output_token_source=output_token_source,
                )

            ranked = rank_models(
                candidates=candidates,
                method=method,
                preset=ranking_preset_enum,
                custom_weights=custom_weights
            )

            effective_weights = validate_and_normalize_weights(custom_weights, ranking_preset_enum)

            return ModelComparisonReport(
                prompt_text=prompt,
                prompt_features=features,
                task_classification=task_res,
                ranking_method=method.value if hasattr(method, "value") else str(method),
                ranking_preset=preset_str,
                applied_weights=effective_weights,
                category=category.value,
                ranked_models=ranked,
                model_details=details_map,
                ranked_products=None,
                product_details=None,
                scope_context_applied=scope_snapshot,
                provenance_declarations={
                    "offline_execution": "100% local execution; zero prompts transmitted to external model APIs.",
                    "token_counting": (
                        "OpenAI token counts are exact via local tiktoken; Gemini, Claude, Grok, and DeepSeek "
                        "counts use offline approximations with token_count_confidence=None (unvalidated offline)."
                    ),
                    "pricing_data": "Static public pricing snapshot (audited 2026-12-02; USD per 1M tokens — verify current provider billing before deployment).",
                    "catalog_provenance": "Model IDs, context windows, and pricing reflect a static 2026-12-02 offline catalog snapshot rather than live provider API discovery; future releases use prefix-matched tiktoken encodings.",
                    "benchmarks": "No third-party quality benchmarks or live latencies are fabricated; measured benchmark accuracy and actual response quality are unavailable offline.",
                    "evaluation_dataset_performance": "External benchmark suites and live model answer quality are not evaluated per prompt.",
                    "estimated_model_suitability": "Computed from manual capability rubric tiers (HEURISTIC_CAPABILITY_TIERS), prompt complexity, and predicted task/scope signals.",
                    "task_classifier": _format_task_classifier_provenance(task_res),
                    "scope_signals": (
                        f"Integrated ImplementationScopePredictor ({scope_snapshot.get('model_version', 'unknown')}) signals into suitability."
                        if scope_snapshot else "Not provided; used prompt feature extraction and task classifier only."
                    ),
                    "scoring_interpretation": "Scores represent relative multi-criteria heuristic recommendation trade-offs [0.0, 1.0], not measured benchmark accuracy, evaluation dataset scores, or live response quality."
                }
            )

        # ===================================================================
        # Category B: IDEs & Coding Assistants
        # ===================================================================
        elif category == ProductCategory.IDE_ASSISTANT:
            if model_ids:
                target_ides = []
                for pid in model_ids:
                    ide = self.registry.get_ide(pid)
                    if ide and (include_deprecated or self.registry.is_model_eligible(ide.product_id, category)):
                        target_ides.append(ide)
            else:
                target_ides = self.registry.list_ides(include_discontinued=include_deprecated)

            resolved_ide_preset = resolve_product_preset("ide_assistant", preset_str)
            ranked_products_list, effective_weights = rank_products(
                products=target_ides,
                category="ide_assistant",
                method=method,
                preset=resolved_ide_preset,
                custom_weights=custom_weights,
                prompt_text=prompt,
                scope_context=scope_context,
            )

            product_details_map: Dict[str, ProductComparisonDetails] = {}
            for ide in target_ides:
                product_details_map[ide.product_id] = ProductComparisonDetails(
                    product_id=ide.product_id,
                    display_name=ide.display_name,
                    vendor=ide.vendor,
                    category="ide_assistant",
                    availability=ide.availability.value,
                    pricing_tier_summary=ide.pricing_tier_summary,
                    pricing_model=ide.pricing_model,
                    free_tier=ide.free_tier,
                    paid_tiers=ide.paid_tiers,
                    key_capabilities=ide.key_capabilities,
                    context_or_stack_details=ide.context_features,
                    privacy_or_limitations=ide.privacy_statement,
                    description=ide.description,
                    source_url=ide.source_url,
                    verification_date=ide.verification_date,
                    last_audit_date=getattr(ide, "last_audit_date", "2026-12-02"),
                    unverified_fields=getattr(ide, "unverified_fields", []),
                    score_basis=getattr(ide, "score_basis", "manual_rubric_heuristic_evaluation"),
                    provenance={
                        "category": "ide_assistant",
                        "scoring_method": f"Multi-criteria {method.value.upper()} on manual rubric scores and prompt relevance",
                        "score_basis": getattr(ide, "score_basis", "manual_rubric_heuristic_evaluation"),
                        "execution_type": "Offline capability-based ranking; no remote IDE or model calls",
                        "pricing_source": "Official vendor pricing documentation (audited 2026-12-02)",
                        "privacy_verification": ide.privacy_statement
                    }
                )

            return ModelComparisonReport(
                prompt_text=prompt,
                prompt_features=features,
                task_classification=task_res,
                ranking_method=method.value if hasattr(method, "value") else str(method),
                ranking_preset=resolved_ide_preset,
                applied_weights=effective_weights,
                category="ide_assistant",
                ranked_models=[],
                model_details={},
                ranked_products=ranked_products_list,
                product_details=product_details_map,
                scope_context_applied=scope_snapshot,
                provenance_declarations={
                    "category": "ide_assistant",
                    "offline_execution": "100% local execution; evaluates developer environments and coding assistants without API calls.",
                    "criteria_evaluated": "Multi-file agent autonomy, codebase indexing, terminal execution, model flexibility, ecosystem integration, privacy controls, and plan affordability.",
                    "product_distinction": "IDEs are evaluated as development environments, not as raw foundation models.",
                    "task_classifier": _format_task_classifier_provenance(task_res),
                    "scope_signals": (
                        f"Integrated ImplementationScopePredictor ({scope_snapshot.get('model_version', 'unknown')}) signals into criteria weights."
                        if scope_snapshot else "Not provided; used prompt keyword relevance and preset weights."
                    ),
                    "pricing_data": "Offline public plan snapshot (audited 2026-12-02); verify current vendor pricing tiers before purchase.",
                    "benchmarks": "External benchmark accuracy and live coding performance are not measured offline.",
                    "scoring_interpretation": "Relative heuristic rubric recommendation score [0.0, 1.0] reflecting suitability for requested coding tasks, not measured benchmark accuracy."
                }
            )

        # ===================================================================
        # Category C: AI App Builders
        # ===================================================================
        elif category == ProductCategory.APP_BUILDER:
            if model_ids:
                target_builders = []
                for pid in model_ids:
                    b = self.registry.get_app_builder(pid)
                    if b and (include_deprecated or self.registry.is_model_eligible(b.product_id, category)):
                        target_builders.append(b)
            else:
                target_builders = self.registry.list_app_builders(include_discontinued=include_deprecated)

            resolved_builder_preset = resolve_product_preset("app_builder", preset_str)
            ranked_products_list, effective_weights = rank_products(
                products=target_builders,
                category="app_builder",
                method=method,
                preset=resolved_builder_preset,
                custom_weights=custom_weights,
                prompt_text=prompt,
                scope_context=scope_context,
            )

            builder_details_map: Dict[str, ProductComparisonDetails] = {}
            for b in target_builders:
                builder_details_map[b.product_id] = ProductComparisonDetails(
                    product_id=b.product_id,
                    display_name=b.display_name,
                    vendor=b.vendor,
                    category="app_builder",
                    availability=b.availability.value,
                    pricing_tier_summary=b.pricing_tier_summary,
                    pricing_model=b.pricing_model,
                    free_tier=b.free_tier,
                    paid_tiers=b.paid_tiers,
                    key_capabilities=b.key_capabilities,
                    context_or_stack_details=b.primary_stacks,
                    privacy_or_limitations="; ".join(b.documented_limitations),
                    description=b.description,
                    source_url=b.source_url,
                    verification_date=b.verification_date,
                    last_audit_date=getattr(b, "last_audit_date", "2026-12-02"),
                    unverified_fields=getattr(b, "unverified_fields", []),
                    score_basis=getattr(b, "score_basis", "manual_rubric_heuristic_evaluation"),
                    provenance={
                        "category": "app_builder",
                        "scoring_method": f"Multi-criteria {method.value.upper()} on manual rubric scores and prompt requirement alignment",
                        "score_basis": getattr(b, "score_basis", "manual_rubric_heuristic_evaluation"),
                        "execution_type": "Offline platform evaluation; no remote builder or code generation calls",
                        "pricing_source": "Official vendor pricing documentation (audited 2026-12-02)",
                        "code_export_verification": b.source_code_export
                    }
                )

            return ModelComparisonReport(
                prompt_text=prompt,
                prompt_features=features,
                task_classification=task_res,
                ranking_method=method.value if hasattr(method, "value") else str(method),
                ranking_preset=resolved_builder_preset,
                applied_weights=effective_weights,
                category="app_builder",
                ranked_models=[],
                model_details={},
                ranked_products=ranked_products_list,
                product_details=builder_details_map,
                scope_context_applied=scope_snapshot,
                provenance_declarations={
                    "category": "app_builder",
                    "offline_execution": "100% local execution; evaluates full-stack and UI application builders without external generation API calls.",
                    "criteria_evaluated": "Full-stack backend/database support, frontend UI quality, deployment/hosting, GitHub exportability, autonomous debugging, and pricing accessibility.",
                    "product_distinction": "App builders are evaluated as end-to-end application scaffolding platforms, not as raw foundation models.",
                    "task_classifier": _format_task_classifier_provenance(task_res),
                    "scope_signals": (
                        f"Integrated ImplementationScopePredictor ({scope_snapshot.get('model_version', 'unknown')}) signals into criteria weights."
                        if scope_snapshot else "Not provided; used prompt keyword relevance and preset weights."
                    ),
                    "pricing_data": "Offline public plan snapshot (audited 2026-12-02); verify current vendor pricing tiers before purchase.",
                    "benchmarks": "External benchmark accuracy and live builder output quality are not measured offline.",
                    "scoring_interpretation": "Relative heuristic rubric recommendation score [0.0, 1.0] reflecting suitability for requested application architecture, not measured benchmark accuracy."
                }
            )

        else:
            raise ValueError(f"Unsupported product category '{category}'. Valid: foundation_model, ide_assistant, app_builder.")


# Singleton engine instance
comparison_engine = ModelComparisonEngine()


def serialize_comparison_report(report: ModelComparisonReport) -> Dict[str, Any]:
    """Serializes a ModelComparisonReport into a JSON-compatible dictionary."""
    model_details_dict: Dict[str, Any] = {}
    if report.model_details:
        for mid, d in report.model_details.items():
            model_details_dict[mid] = {
                "model_id": d.model_id,
                "display_name": d.display_name,
                "provider": d.provider,
                "context_window_tokens": d.context_window_tokens,
                "token_count": d.token_count,
                "token_count_method": d.token_count_method,
                "is_exact_token_count": d.is_exact_token_count,
                "estimated_output_tokens": d.estimated_output_tokens,
                "cost_breakdown": {
                    "input_tokens": d.cost_breakdown.input_tokens,
                    "estimated_output_tokens": d.cost_breakdown.estimated_output_tokens,
                    "input_cost_usd": d.cost_breakdown.input_cost_usd,
                    "output_cost_usd": d.cost_breakdown.output_cost_usd,
                    "total_estimated_cost_usd": d.cost_breakdown.total_estimated_cost_usd,
                    "input_cost_per_m": d.cost_breakdown.input_cost_per_m,
                    "output_cost_per_m": d.cost_breakdown.output_cost_per_m,
                    "pricing_effective_date": d.cost_breakdown.pricing_effective_date,
                    "currency": d.cost_breakdown.currency,
                    "pricing_status": d.cost_breakdown.pricing_status,
                    "is_estimate": getattr(d.cost_breakdown, "is_estimate", True),
                    "cached_input_tokens": getattr(d.cost_breakdown, "cached_input_tokens", 0),
                    "cached_input_cost_per_m": getattr(d.cost_breakdown, "cached_input_cost_per_m", None),
                    "cached_input_cost_usd": getattr(d.cost_breakdown, "cached_input_cost_usd", None),
                    "long_context_applied": getattr(d.cost_breakdown, "long_context_applied", False),
                    "long_context_threshold_tokens": getattr(d.cost_breakdown, "long_context_threshold_tokens", None),
                    "active_rate_tier": getattr(d.cost_breakdown, "active_rate_tier", "standard"),
                    "pricing_source_url": getattr(d.cost_breakdown, "pricing_source_url", ""),
                    "thinking_tokens_note": getattr(d.cost_breakdown, "thinking_tokens_note", ""),
                    "assumptions": getattr(d.cost_breakdown, "assumptions", []),
                    "limitations": getattr(d.cost_breakdown, "limitations", []),
                },
                "suitability_score": d.suitability_score,
                "capabilities": d.capabilities,
                "strengths": d.strengths,
                "provenance": d.provenance,
                "lifecycle_status": d.lifecycle_status,
                "source_url": d.source_url,
                "verification_date": d.verification_date,
                "last_audit_date": getattr(d, "last_audit_date", "2026-12-02"),
                "unverified_fields": getattr(d, "unverified_fields", []),
                "token_count_confidence": getattr(d, "token_count_confidence", None),
                "token_count_disclaimer": getattr(d, "token_count_disclaimer", ""),
                "token_fallback_used": getattr(d, "token_fallback_used", False),
                "token_error_message": getattr(d, "token_error_message", None),
                "official_api_method": getattr(d, "official_api_method", ""),
                "output_token_source": getattr(d, "output_token_source", "heuristic_rule_estimate"),
            }

    ranked_models_list = [
        {
            "rank": rm.rank,
            "model_id": rm.model_id,
            "display_name": rm.display_name,
            "provider": rm.provider,
            "score": rm.score,
            "suitability_score": rm.suitability_score,
            "estimated_cost_usd": rm.estimated_cost_usd,
            "token_count": rm.token_count,
            "token_count_provenance": rm.token_count_provenance,
            "latency_status": rm.latency_status,
            "benchmark_status": rm.benchmark_status,
            "reasoning": rm.reasoning,
            "lifecycle_status": rm.lifecycle_status,
            "score_type": getattr(rm, "score_type", "heuristic_recommendation_score"),
            "score_basis": getattr(rm, "score_basis", "heuristic_mcdm_composite"),
            "score_breakdown": getattr(rm, "score_breakdown", {}),
            "score_disclaimer": getattr(rm, "score_disclaimer", None),
            "token_count_method": getattr(rm, "token_count_method", "exact"),
            "token_count_confidence": getattr(rm, "token_count_confidence", None),
            "token_count_disclaimer": getattr(rm, "token_count_disclaimer", None),
        }
        for rm in (report.ranked_models or [])
    ]

    product_details_dict = None
    if report.product_details:
        product_details_dict = {
            pid: {
                "product_id": pd.product_id,
                "display_name": pd.display_name,
                "vendor": pd.vendor,
                "category": pd.category,
                "availability": pd.availability,
                "pricing_tier_summary": pd.pricing_tier_summary,
                "pricing_model": pd.pricing_model,
                "free_tier": pd.free_tier,
                "paid_tiers": pd.paid_tiers,
                "key_capabilities": pd.key_capabilities,
                "context_or_stack_details": pd.context_or_stack_details,
                "privacy_or_limitations": pd.privacy_or_limitations,
                "description": pd.description,
                "source_url": pd.source_url,
                "verification_date": pd.verification_date,
                "last_audit_date": getattr(pd, "last_audit_date", "2026-12-02"),
                "unverified_fields": getattr(pd, "unverified_fields", []),
                "score_basis": getattr(pd, "score_basis", "manual_rubric_heuristic_evaluation"),
                "provenance": pd.provenance,
            }
            for pid, pd in report.product_details.items()
        }

    ranked_products_list = None
    if report.ranked_products:
        ranked_products_list = [
            {
                "rank": rp.rank,
                "product_id": rp.product_id,
                "display_name": rp.display_name,
                "vendor": rp.vendor,
                "category": rp.category,
                "score": rp.score,
                "availability": rp.availability,
                "pricing_summary": rp.pricing_summary,
                "key_strengths": rp.key_strengths,
                "reasoning": rp.reasoning,
                "supported_models_or_stacks": rp.supported_models_or_stacks,
                "source_url": rp.source_url,
                "verification_date": rp.verification_date,
                "score_type": getattr(rp, "score_type", "heuristic_recommendation_score"),
                "score_basis": getattr(rp, "score_basis", "manual_rubric_heuristic_evaluation"),
                "score_breakdown": getattr(rp, "score_breakdown", {}),
                "score_disclaimer": getattr(rp, "score_disclaimer", None),
            }
            for rp in report.ranked_products
        ]

    return {
        "status": "success",
        "category": report.category,
        "prompt_text": report.prompt_text,
        "prompt_features": {
            "char_length": report.prompt_features.char_length,
            "word_count": report.prompt_features.word_count,
            "line_count": report.prompt_features.line_count,
            "code_proportion": report.prompt_features.code_proportion,
            "has_code_block": report.prompt_features.has_code_block,
            "complexity_score": report.prompt_features.complexity_score,
            "technical_keyword_density": report.prompt_features.technical_keyword_density,
            "security_sensitivity": report.prompt_features.security_sensitivity,
            "estimated_output_tokens": report.prompt_features.estimated_output_tokens,
            "detected_indicators": report.prompt_features.detected_indicators,
            "output_token_estimation_method": getattr(report.prompt_features, "output_token_estimation_method", "heuristic_rule_estimate"),
            "output_token_assumptions": getattr(report.prompt_features, "output_token_assumptions", []),
            "output_token_limitations": getattr(report.prompt_features, "output_token_limitations", []),
        },
        "task_classification": {
            "predicted_category": report.task_classification.predicted_category,
            "primary_domain": getattr(report.task_classification, "primary_domain", None),
            "confidence": report.task_classification.confidence,
            "category_probabilities": report.task_classification.category_probabilities,
            "model_source": report.task_classification.model_source,
            "model_version": getattr(report.task_classification, "model_version", "v1"),
            "ml_predicted_category": getattr(report.task_classification, "ml_predicted_category", None),
            "is_low_confidence": report.task_classification.is_low_confidence,
            "top_categories": report.task_classification.top_categories,
            "confidence_status": report.task_classification.confidence_status,
        },
        "ranking_method": report.ranking_method,
        "ranking_preset": report.ranking_preset,
        "applied_weights": report.applied_weights,
        "ranked_models": ranked_models_list,
        "model_details": model_details_dict,
        "ranked_products": ranked_products_list,
        "product_details": product_details_dict,
        "scope_context_applied": report.scope_context_applied,
        "provenance_declarations": report.provenance_declarations,
    }
