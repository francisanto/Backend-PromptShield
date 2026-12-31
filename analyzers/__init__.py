"""
PromptShield AI — Core Analyzers Package.
Provides multi-layered prompt understanding, security vulnerability detection,
security requirements extraction, implementation scope prediction, prompt optimization,
and offline multi-criteria product comparison.
"""

from analyzers.clause_segmentation import (
    PromptSegment,
    get_security_relevant_segments,
    segment_prompt_sections,
)
from analyzers.implementation_scope_predictor import (
    ScopePredictionResult,
    get_scope_predictor,
    normalize_scope_context,
    scope_predictor,
)
from analyzers.model_comparison.engine import comparison_engine
from analyzers.model_comparison.feature_extractor import feature_extractor
from analyzers.model_comparison.registry import ProductCategory, registry
from analyzers.model_comparison.task_classifier import get_task_classifier, task_classifier
from analyzers.prompt_analyzer import (
    APP_RISK_LABELS,
    analyze_application_risks,
    analyze_prompt,
    get_app_risk_model_path,
    load_app_risk_model,
)
from analyzers.prompt_optimizer import prompt_optimizer
from analyzers.prompt_security_analyzer import analyze_prompt_security
from analyzers.request_context import RequestAnalysisContext
from analyzers.security_controls_extractor import (
    CONTROL_PATTERNS,
    NEGATION_TARGETS,
    extract_declared_negations,
    extract_security_controls,
)
from analyzers.sensitive_data_detector import detect_sensitive_data, mask_sensitive_text, redact_secret
from analyzers.native_engine import (
    get_security_backend_status,
    is_native_available,
    normalize_prompt_metadata,
    redact_sensitive_data,
    resolve_security_backend,
    scan_batch,
    scan_security_patterns,
    scan_sensitive_data,
    validate_prompt,
)
from analyzers.workflow_orchestrator import (
    WorkflowExecutionResult,
    WorkflowOptions,
    execute_unified_workflow,
    run_optimize_operation,
)

__all__ = [
    "APP_RISK_LABELS",
    "CONTROL_PATTERNS",
    "NEGATION_TARGETS",
    "ProductCategory",
    "PromptSegment",
    "RequestAnalysisContext",
    "ScopePredictionResult",
    "WorkflowExecutionResult",
    "WorkflowOptions",
    "analyze_application_risks",
    "analyze_prompt",
    "analyze_prompt_security",
    "comparison_engine",
    "detect_sensitive_data",
    "execute_unified_workflow",
    "extract_declared_negations",
    "extract_security_controls",
    "feature_extractor",
    "get_app_risk_model_path",
    "get_scope_predictor",
    "get_security_backend_status",
    "get_security_relevant_segments",
    "get_task_classifier",
    "is_native_available",
    "load_app_risk_model",
    "mask_sensitive_text",
    "normalize_prompt_metadata",
    "normalize_scope_context",
    "prompt_optimizer",
    "redact_secret",
    "redact_sensitive_data",
    "registry",
    "resolve_security_backend",
    "run_optimize_operation",
    "scan_batch",
    "scan_security_patterns",
    "scan_sensitive_data",
    "scope_predictor",
    "segment_prompt_sections",
    "task_classifier",
    "validate_prompt",
]
