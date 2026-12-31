import os
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from models.schemas import (
    PromptRequest,
    ModelComparisonRequest,
    ModelComparisonResponse,
    ModelMetadataSchema,
    ProductCategoryEnum,
    WorkflowRequest,
    WorkflowResponse,
    OptimizeRequest,
    OptimizeResponse,
)
from analyzers.prompt_analyzer import analyze_prompt
from analyzers.request_context import RequestAnalysisContext
from analyzers.workflow_orchestrator import (
    WorkflowOptions,
    execute_unified_workflow,
    run_optimize_operation,
)
from analyzers.model_comparison import (
    comparison_engine,
    registry,
    RankingMethod,
    RankingPreset,
    ProductCategory,
    LifecycleStatus,
    ProductAvailability,
    ModelMetadata,
    IDEProductMetadata,
    AppBuilderMetadata,
    serialize_comparison_report,
)

app = FastAPI(
    title="PromptShield AI",
    description="Multi-model AI security analysis and local model/product comparison backend evaluating prompt injection, application risks, token costs, model suitability, and AI coding assistants.",
    version="1.2.0"
)

_DEFAULT_LOCAL_ORIGINS = "http://localhost:3000,http://127.0.0.1:3000,http://localhost:8000,http://127.0.0.1:8000"
_ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get("PROMPTSHIELD_CORS_ORIGINS", _DEFAULT_LOCAL_ORIGINS).split(",")
    if o.strip() and o.strip() != "*"
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)

from analyzers.model_registry import (
    get_default_model_configuration,
    get_required_production_health_artifacts,
)
from analyzers.native_engine import get_security_backend_status

_REPO_ROOT = Path(__file__).resolve().parent
_REQUIRED_HEALTH_ARTIFACTS = get_required_production_health_artifacts(_REPO_ROOT)


@app.get("/")
def home():
    return {"message": "PromptShield AI backend is running"}


@app.get("/health")
def health_check():
    """Readiness check verifying availability of all required local ML model artifacts."""
    model_status = {name: p.exists() for name, p in _REQUIRED_HEALTH_ARTIFACTS.items()}
    missing = [name for name, exists in model_status.items() if not exists]
    payload = {
        "status": "ok" if not missing else "degraded",
        "ready": len(missing) == 0,
        "models": model_status,
        "missing_models": missing,
        "security_engine_backend": get_security_backend_status(),
    }
    return JSONResponse(status_code=200 if not missing else 503, content=payload)


@app.post("/analyze")
def analyze(data: PromptRequest):
    mode = data.analysis_mode.value if hasattr(data.analysis_mode, "value") else str(data.analysis_mode)
    cfg = get_default_model_configuration()
    try:
        return analyze_prompt(
            data.prompt,
            analysis_mode=mode,
            task_version=data.task_version or cfg.get("task_version", "v5"),
            request_context=RequestAnalysisContext(),
            prompt_security_version=data.prompt_security_version or cfg.get("prompt_security_version", "v3"),
            app_security_version=data.app_security_version or cfg.get("app_security_version", "v8"),
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# ---------------------------------------------------------------------------
# Multi-Category Comparison & Catalogue Endpoints
# ---------------------------------------------------------------------------

@app.get("/models", response_model=List[ModelMetadataSchema])
def list_models(
    category: Optional[str] = Query(None, description="Filter by category: 'foundation_model', 'ide_assistant', or 'app_builder' (default: foundation_model)"),
    provider: Optional[str] = Query(None, description="Filter by provider or vendor: openai, google, anthropic, xai, anysphere, codeium, vercel, etc."),
    include_deprecated: bool = Query(False, description="Whether to include deprecated or retired items (default: False)"),
    include_preview: bool = Query(False, description="Whether to include preview models (default: False)"),
    status: Optional[str] = Query(None, description="Filter by specific lifecycle status or product availability")
):
    """
    Returns registered systems across Foundation Models, IDEs, or AI App Builders.
    By default (category=None), returns active foundation models for backward compatibility.
    """
    cat_str = (category or "foundation_model").lower().strip()

    if cat_str in {"foundation_model", "model", "models"}:
        lifecycle_enum = None
        if status:
            try:
                lifecycle_enum = LifecycleStatus(status.lower())
            except ValueError:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid status '{status}'. Valid values for foundation models: active, deprecated, retired, preview, unverified."
                )

        models = registry.list_models(
            provider=provider,
            include_deprecated=include_deprecated,
            include_preview=include_preview,
            lifecycle_status=lifecycle_enum
        )

        return [
            ModelMetadataSchema(
                model_id=m.model_id,
                api_model_id=getattr(m, "api_model_id", m.model_id),
                aliases=getattr(m, "aliases", []),
                display_name=m.display_name,
                provider=m.provider,
                family=m.family,
                category="foundation_model",
                context_window_tokens=m.context_window_tokens,
                max_output_tokens=m.max_output_tokens,
                input_cost_per_m=m.pricing.input_cost_per_m,
                output_cost_per_m=m.pricing.output_cost_per_m,
                cached_input_cost_per_m=getattr(m.pricing, "cached_input_cost_per_m", None),
                pricing_effective_date=m.pricing.pricing_effective_date,
                currency=m.pricing.currency,
                tokenizer_name=m.tokenizer_name,
                capabilities=m.capabilities,
                strengths=m.strengths,
                description=m.description,
                lifecycle_status=m.lifecycle_status.value if hasattr(m.lifecycle_status, "value") else str(m.lifecycle_status),
                source_url=m.source_url,
                verification_date=m.verification_date,
                last_verified_at=getattr(m, "last_verified_at", m.last_audit_date),
                deprecation_date=m.deprecation_date,
                retirement_date=m.retirement_date,
                replacement_model_id=m.replacement_model_id,
                last_audit_date=getattr(m, "last_audit_date", "2026-12-02"),
                unverified_fields=getattr(m, "unverified_fields", []),
                is_stale_pricing=m.pricing.is_stale,
                pricing_verification_date=m.pricing.pricing_verification_date
            )
            for m in models
        ]

    elif cat_str in {"ide_assistant", "ide", "ides"}:
        ides = registry.list_ides(include_discontinued=include_deprecated)
        if provider:
            ides = [i for i in ides if provider.lower() in i.vendor.lower()]
        if status:
            ides = [i for i in ides if i.availability.value == status.lower()]

        return [
            ModelMetadataSchema(
                model_id=i.product_id,
                display_name=i.display_name,
                provider=i.vendor,
                family="ide_assistant",
                category="ide_assistant",
                description=i.description,
                capabilities=i.key_capabilities,
                strengths=i.context_features,
                lifecycle_status=i.availability.value,
                source_url=i.source_url,
                verification_date=i.verification_date,
                pricing_tier_summary=i.pricing_tier_summary,
                supported_options=i.supported_models,
                last_audit_date=getattr(i, "last_audit_date", "2026-12-02"),
                unverified_fields=getattr(i, "unverified_fields", [])
            )
            for i in ides
        ]

    elif cat_str in {"app_builder", "builder", "builders"}:
        builders = registry.list_app_builders(include_discontinued=include_deprecated)
        if provider:
            builders = [b for b in builders if provider.lower() in b.vendor.lower()]
        if status:
            builders = [b for b in builders if b.availability.value == status.lower()]

        return [
            ModelMetadataSchema(
                model_id=b.product_id,
                display_name=b.display_name,
                provider=b.vendor,
                family="app_builder",
                category="app_builder",
                description=b.description,
                capabilities=b.key_capabilities,
                strengths=b.primary_stacks,
                lifecycle_status=b.availability.value,
                source_url=b.source_url,
                verification_date=b.verification_date,
                pricing_tier_summary=b.pricing_tier_summary,
                supported_options=b.supported_backends,
                last_audit_date=getattr(b, "last_audit_date", "2026-12-02"),
                unverified_fields=getattr(b, "unverified_fields", [])
            )
            for b in builders
        ]

    else:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid category '{category}'. Valid categories: 'foundation_model', 'ide_assistant', 'app_builder'."
        )


@app.get("/models/{model_id}", response_model=ModelMetadataSchema)
def get_model(model_id: str):
    """
    Returns metadata, lifecycle/availability status, and specifications for a registered item.
    Supports querying across foundation models (e.g. 'gpt-6-astra', 'gemini-4-argon'),
    IDEs (e.g. 'cursor', 'windsurf'), and app builders (e.g. 'v0-dev', 'lovable-dev').
    """
    item = registry.get_model(model_id)
    if not item:
        raise HTTPException(
            status_code=404,
            detail=f"Item '{model_id}' not found in registry. Check /models for registered IDs."
        )

    if isinstance(item, ModelMetadata):
        return ModelMetadataSchema(
            model_id=item.model_id,
            api_model_id=getattr(item, "api_model_id", item.model_id),
            aliases=getattr(item, "aliases", []),
            display_name=item.display_name,
            provider=item.provider,
            family=item.family,
            category="foundation_model",
            context_window_tokens=item.context_window_tokens,
            max_output_tokens=item.max_output_tokens,
            input_cost_per_m=item.pricing.input_cost_per_m,
            output_cost_per_m=item.pricing.output_cost_per_m,
            cached_input_cost_per_m=getattr(item.pricing, "cached_input_cost_per_m", None),
            pricing_effective_date=item.pricing.pricing_effective_date,
            currency=item.pricing.currency,
            tokenizer_name=item.tokenizer_name,
            capabilities=item.capabilities,
            strengths=item.strengths,
            description=item.description,
            lifecycle_status=item.lifecycle_status.value if hasattr(item.lifecycle_status, "value") else str(item.lifecycle_status),
            source_url=item.source_url,
            verification_date=item.verification_date,
            last_verified_at=getattr(item, "last_verified_at", item.last_audit_date),
            deprecation_date=item.deprecation_date,
            retirement_date=item.retirement_date,
            replacement_model_id=item.replacement_model_id,
            last_audit_date=getattr(item, "last_audit_date", "2026-12-02"),
            unverified_fields=getattr(item, "unverified_fields", []),
            is_stale_pricing=item.pricing.is_stale,
            pricing_verification_date=item.pricing.pricing_verification_date
        )
    elif isinstance(item, IDEProductMetadata):
        return ModelMetadataSchema(
            model_id=item.product_id,
            display_name=item.display_name,
            provider=item.vendor,
            family="ide_assistant",
            category="ide_assistant",
            description=item.description,
            capabilities=item.key_capabilities,
            strengths=item.context_features,
            lifecycle_status=item.availability.value,
            source_url=item.source_url,
            verification_date=item.verification_date,
            pricing_tier_summary=item.pricing_tier_summary,
            supported_options=item.supported_models,
            last_audit_date=getattr(item, "last_audit_date", "2026-10-26"),
            unverified_fields=getattr(item, "unverified_fields", [])
        )
    elif isinstance(item, AppBuilderMetadata):
        return ModelMetadataSchema(
            model_id=item.product_id,
            display_name=item.display_name,
            provider=item.vendor,
            family="app_builder",
            category="app_builder",
            description=item.description,
            capabilities=item.key_capabilities,
            strengths=item.primary_stacks,
            lifecycle_status=item.availability.value,
            source_url=item.source_url,
            verification_date=item.verification_date,
            pricing_tier_summary=item.pricing_tier_summary,
            supported_options=item.supported_backends,
            last_audit_date=getattr(item, "last_audit_date", "2026-10-26"),
            unverified_fields=getattr(item, "unverified_fields", [])
        )
    else:
        raise HTTPException(status_code=500, detail="Unexpected metadata item type.")


@app.post("/compare-models", response_model=ModelComparisonResponse)
def compare_models_endpoint(req: ModelComparisonRequest):
    """
    Evaluates a prompt across registered candidates for the selected product category:
    - 'foundation_model': token counts, costs, suitability, and multi-criteria WSM / TOPSIS ranking.
    - 'ide_assistant': multi-file agentic capabilities, codebase indexing, terminal execution, and privacy.
    - 'app_builder': full-stack backend, database/auth support, UI generation, and code exportability.
    Executes 100% offline without transmitting prompts to external model or builder APIs.
    """
    cat_val = req.category.value if hasattr(req.category, "value") else str(req.category)
    method_val = req.method.value if hasattr(req.method, "value") else str(req.method)
    preset_val = req.preset.value if hasattr(req.preset, "value") else str(req.preset)

    try:
        category = ProductCategory(cat_val)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported category '{cat_val}'. Valid: foundation_model, ide_assistant, app_builder."
        )

    try:
        method = RankingMethod(method_val)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported ranking method '{method_val}'. Valid: weighted_sum, topsis."
        )

    try:
        report = comparison_engine.compare_prompt(
            prompt=req.prompt,
            category=category,
            method=method,
            preset=preset_val,
            custom_weights=req.custom_weights,
            model_ids=req.models,
            output_tokens_override=req.expected_output_tokens,
            include_deprecated=bool(req.include_deprecated),
            include_preview=bool(req.include_preview),
            task_version=req.task_version or get_default_model_configuration().get("task_version", "v5"),
            request_context=RequestAnalysisContext(),
        )
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    return serialize_comparison_report(report)


# ---------------------------------------------------------------------------
# Unified Workflow & Optimization Endpoints (Reusing Shared Orchestrator)
# ---------------------------------------------------------------------------

@app.post("/workflow", response_model=WorkflowResponse)
def unified_workflow_endpoint(req: WorkflowRequest):
    """
    Executes the complete offline Guardvane / PromptShield AI workflow through the
    shared backend orchestrator:
    sensitive-data scan, prompt security, application risks, task classification,
    implementation scope (V1 default / selectable V2), complexity & requirements,
    foundation model + relevant IDE/App Builder comparisons, deterministic optimization,
    post-optimization re-analysis, and before/after delta reporting.
    """
    mode = req.analysis_mode.value if hasattr(req.analysis_mode, "value") else str(req.analysis_mode)
    method_val = req.method.value if hasattr(req.method, "value") else str(req.method)
    try:
        method = RankingMethod(method_val)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported ranking method '{method_val}'. Valid: weighted_sum, topsis.",
        )

    if req.selected_model_id and registry.get_foundation_model(req.selected_model_id) is None:
        raise HTTPException(
            status_code=404,
            detail=f"Selected model '{req.selected_model_id}' not found in foundation model registry.",
        )

    cfg = get_default_model_configuration()
    try:
        opts = WorkflowOptions(
            analysis_mode=mode,
            selected_scope_id=req.selected_scope_id,
            selected_scope_display=(
                req.selected_scope_id.replace("_", " ").title() if req.selected_scope_id else None
            ),
            scope_version=req.scope_version or cfg.get("scope_version", "v4"),
            task_version=req.task_version or cfg.get("task_version", "v5"),
            prompt_security_version=req.prompt_security_version or cfg.get("prompt_security_version", "v3"),
            app_security_version=req.app_security_version or cfg.get("app_security_version", "v8"),
            complexity_version=req.complexity_version or cfg.get("complexity_version", "v4"),
            requirement_head_versions=req.requirement_head_versions,
            user_clarification=req.user_clarification,
            ranking_method=method,
            ranking_preset=req.preset or "balanced",
            custom_weights=req.custom_weights,
            model_ids=req.models,
            ide_ids=req.ide_ids,
            app_builder_ids=req.app_builder_ids,
            expected_output_tokens=req.expected_output_tokens,
            include_deprecated=bool(req.include_deprecated),
            include_preview=bool(req.include_preview),
            include_foundation_models=True if req.include_foundation_models is None else bool(req.include_foundation_models),
            include_ide_comparison=req.include_ide_comparison,
            include_app_builder_comparison=req.include_app_builder_comparison,
            selected_model_id=req.selected_model_id,
        )
        result = execute_unified_workflow(prompt=req.prompt, options=opts)
        return result.to_dict()
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/optimize", response_model=OptimizeResponse)
def optimize_prompt_endpoint(req: OptimizeRequest):
    """
    Runs security analysis, implementation scope prediction, deterministic prompt optimization,
    post-optimization re-analysis, and active-model token/cost deltas through the shared orchestrator.
    """
    if req.selected_model_id and registry.get_foundation_model(req.selected_model_id) is None:
        raise HTTPException(
            status_code=404,
            detail=f"Selected model '{req.selected_model_id}' not found in foundation model registry.",
        )
    cfg = get_default_model_configuration()
    try:
        return run_optimize_operation(
            prompt=req.prompt,
            scope_version=req.scope_version or cfg.get("scope_version", "v4"),
            task_version=req.task_version or cfg.get("task_version", "v5"),
            prompt_security_version=req.prompt_security_version or cfg.get("prompt_security_version", "v3"),
            app_security_version=req.app_security_version or cfg.get("app_security_version", "v8"),
            complexity_version=req.complexity_version or cfg.get("complexity_version", "v4"),
            requirement_head_versions=req.requirement_head_versions,
            task_category=req.task_category,
            user_clarification=req.user_clarification,
            selected_model_id=req.selected_model_id,
        )
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e))
