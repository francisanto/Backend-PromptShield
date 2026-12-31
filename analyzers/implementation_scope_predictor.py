"""
Implementation Scope Predictor Module for PromptShield AI.
==========================================================
Wraps the baseline v1 ML model suite:
1. Feature Extraction: Combined Word (1, 2) and Char (3, 5) TF-IDF FeatureUnion
2. Primary Scope: Multi-class Logistic Regression (backend, frontend, full_stack, design_only, security_only, unclear)
3. Architectural Requirements: 6 Binary Logistic Regression models with calibrated decision thresholds:
   - frontend_required (threshold: 0.35)
   - backend_required (threshold: 0.55)
   - database_required (threshold: 0.40)
   - api_required (threshold: 0.30)
   - authentication_required (threshold: 0.35)
   - external_integration_required (threshold: 0.35)
4. Secondary Attributes:
   - complexity (high, medium, low)
   - design_emphasis (high, medium, low)
   - task_intent (audit, create, debug, explain, modify, optimize)

Loads model artifacts once and caches them in memory.
Handles missing artifacts, corrupt files, and inference exceptions gracefully.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import joblib
import numpy as np

from analyzers.security_controls_extractor import (
    extract_declared_negations,
    strip_negated_clauses,
)


@dataclass
class RequirementPrediction:
    """Prediction result for a single architectural requirement flag."""
    name: str
    is_required: bool
    predicted_flag: int
    probability: float
    threshold: float
    margin: float  # probability - threshold


@dataclass
class ScopePredictionResult:
    """Comprehensive prediction report from Implementation Scope Predictor."""
    status: str  # "success", "model_unavailable", or "error"
    primary_scope: str
    primary_scope_confidence: float
    primary_scope_probabilities: Dict[str, float]
    requirements: Dict[str, RequirementPrediction]
    complexity: str
    complexity_confidence: float
    complexity_probabilities: Dict[str, float]
    design_emphasis: str
    design_emphasis_confidence: float
    design_emphasis_probabilities: Dict[str, float]
    task_intent: str
    task_intent_confidence: float
    task_intent_probabilities: Dict[str, float]
    model_version: str = "v1.0-baseline"
    requirement_head_sources: Dict[str, str] = field(default_factory=dict)
    raw_ml_requirements: Dict[str, RequirementPrediction] = field(default_factory=dict)
    requirement_resolution: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    disclaimer: str = (
        "Statistical classification based on synthetic requirements training distribution (v1). "
        "Predictions indicate architectural signals and required subsystems, not hard guarantees."
    )


def _resolve_scope_requirements(
    prompt: str,
    raw_requirements: Dict[str, RequirementPrediction],
    primary_scope: str,
) -> Dict[str, Any]:
    """
    Reconciles raw ML requirement heads with explicit prompt inclusions, explicit negations,
    and internal-infrastructure semantics without mutating or erasing raw ML outputs.
    """
    negations = extract_declared_negations(prompt)
    negated_feats = {n.get("feature") for n in negations if isinstance(n, dict) and n.get("feature")}
    pos_text = re.sub(
        r"(?im)^.*?\bexcluded\s+by\s+requirement\s*:.*$",
        " ",
        strip_negated_clauses(prompt),
    ).lower()

    # Detect explicit exclusions across requirements
    explicitly_excluded_set = set()
    if "login" in negated_feats or re.search(
        r"\b(?:no|without|exclude[ds]?)\s+(?:user\s+)?(?:authentication|auth|login|accounts?)\b",
        prompt, re.IGNORECASE,
    ):
        explicitly_excluded_set.add("authentication_required")
    if "frontend" in negated_feats or "server_side_processing" not in negated_feats and re.search(
        r"\b(?:no|without)\s+(?:frontend|web\s+ui|browser\s+ui|ui)\b",
        prompt, re.IGNORECASE,
    ):
        explicitly_excluded_set.add("frontend_required")
    if "api_endpoints" in negated_feats or "server_side_processing" in negated_feats:
        explicitly_excluded_set.add("api_required")
    if "database" in negated_feats:
        explicitly_excluded_set.add("database_required")
    if "external_integrations" in negated_feats:
        explicitly_excluded_set.add("external_integration_required")
    if "server_side_processing" in negated_feats:
        explicitly_excluded_set.update({"backend_required", "api_required"})

    # Detect explicit positive requirements in positive (non-negated) text
    is_static_login_ui = bool(
        re.search(r"\b(static|mockup|wireframe|prototype)\b", pos_text)
        and not re.search(r"\b(endpoint|api|backend|server|jwt|oauth|argon2|bcrypt|hash(?:ing)?\s+password)\b", pos_text)
    )
    is_worker_service = bool(
        re.search(r"\b(celery|background\s+worker|worker\s+service|cron\s*job|scheduled\s+(?:worker|task|job)|queue\s+consumer|async\s+worker)\b", pos_text)
    )
    has_http_api_cues = bool(
        re.search(r"\b(rest\s*api|http\s+api|fastapi|express|django\s+rest|graphql|endpoints?|routes?|webhooks?|crud\s+endpoints?)\b", pos_text)
    )
    has_external_saas_cues = bool(
        re.search(r"\b(stripe|twilio|sendgrid|plaid|paypal|slack\s+api|github\s+api|aws\s+s3|s3\s+bucket|webhooks?|external\s+(?:api|apis|service|services)|third[- ]party\s+(?:api|apis|service|services|integration|integrations)|oauth\s*provider)\b", pos_text)
    )
    has_internal_infra_only = bool(
        re.search(r"\b(postgresql|postgres|mysql|sqlite|local\s+database|redis|kafka|apache\s+kafka|opentelemetry|prometheus)\b", pos_text)
    ) and not has_external_saas_cues

    explicit_positive = {
        "frontend_required": bool(
            re.search(r"\b(react|vue|next\.?js|angular|svelte|html\s+page|frontend|dashboard\s+ui|web\s+ui|components?|tailwind)\b", pos_text)
            and "frontend_required" not in explicitly_excluded_set
        ),
        "backend_required": bool(
            (
                re.search(r"\b(backend|server|api|rest\s*api|fastapi|express|django|flask|node\.?js|golang|microservices?|celery|worker|postgresql|postgres|mysql|sqlite|database)\b", pos_text)
                or is_worker_service
            )
            and "backend_required" not in explicitly_excluded_set
        ),
        "database_required": bool(
            re.search(r"\b(database|postgresql|postgres|mysql|sqlite|mongodb|dynamodb|sql\b(?!\s+injection)|tables?|orm|sqlalchemy)\b", pos_text)
            and "database_required" not in explicitly_excluded_set
        ),
        "api_required": bool(
            has_http_api_cues and "api_required" not in explicitly_excluded_set
        ),
        "authentication_required": bool(
            re.search(r"\b(login|signup|sign[- ]in|sign[- ]up|authentication|authenticate|jwt|oauth|sso|argon2|bcrypt|password\s+hashing|session\s+tokens?)\b", pos_text)
            and not is_static_login_ui
            and "authentication_required" not in explicitly_excluded_set
        ),
        "external_integration_required": bool(
            has_external_saas_cues and "external_integration_required" not in explicitly_excluded_set
        ),
    }

    explicitly_required: List[str] = []
    explicitly_excluded: List[str] = []
    inferred: List[str] = []
    unspecified: List[str] = []
    resolved_flags: Dict[str, bool] = {}

    for key in ImplementationScopePredictor.REQUIREMENT_KEYS:
        raw_req = raw_requirements.get(key)
        raw_flag = bool(raw_req.is_required) if raw_req is not None else False

        if key in explicitly_excluded_set:
            explicitly_excluded.append(key)
            resolved_flags[key] = False
        elif explicit_positive.get(key):
            explicitly_required.append(key)
            resolved_flags[key] = True
        elif key == "external_integration_required" and raw_flag and (
            has_internal_infra_only or (is_static_login_ui and not has_external_saas_cues)
        ):
            # Local DBs, internal Redis/Kafka, and static frontend mockups are not third-party integrations
            unspecified.append(key)
            resolved_flags[key] = False
        elif key == "api_required" and raw_flag and is_worker_service and not has_http_api_cues:
            # Pure Celery/scheduled workers without HTTP endpoints are non-API backend services
            unspecified.append(key)
            resolved_flags[key] = False
        elif key == "authentication_required" and raw_flag and (
            is_static_login_ui or (is_worker_service and not has_http_api_cues)
        ):
            unspecified.append(key)
            resolved_flags[key] = False
        elif raw_flag:
            inferred.append(key)
            resolved_flags[key] = True
        else:
            unspecified.append(key)
            resolved_flags[key] = False

    has_explicit_fullstack_phrase = bool(
        re.search(r"\b(full[\s-]?stack|fullstack|end-to-end web app(?:lication)?)\b", pos_text)
    )
    resolved_primary = primary_scope
    if "frontend_required" in explicitly_excluded_set and not resolved_flags.get("frontend_required") and resolved_flags.get("backend_required"):
        resolved_primary = "backend"
    elif (
        primary_scope == "full_stack"
        and not has_explicit_fullstack_phrase
        and resolved_flags.get("backend_required")
        and not resolved_flags.get("frontend_required")
    ):
        resolved_primary = "backend"
    elif (
        primary_scope == "full_stack"
        and not has_explicit_fullstack_phrase
        and resolved_flags.get("frontend_required")
        and not resolved_flags.get("backend_required")
        and not resolved_flags.get("database_required")
        and not resolved_flags.get("api_required")
    ):
        resolved_primary = "frontend"

    return {
        "raw_primary_scope": primary_scope,
        "resolved_primary_scope": resolved_primary,
        "explicitly_required": explicitly_required,
        "explicitly_excluded": explicitly_excluded,
        "inferred": inferred,
        "unspecified": unspecified,
        "resolved_flags": resolved_flags,
        "negated_features": sorted(list(negated_feats)),
    }


class ImplementationScopePredictor:
    """
    Offline inference engine for PromptShield Implementation Scope Predictor.
    Defaults to production baseline v1 while preserving explicit version selection (e.g. v2)
    with strictly isolated feature pipelines and model suites per version.
    Caches model artifacts in memory after initial load.
    """

    SUPPORTED_VERSIONS = ("v1", "v2", "v4")

    REQUIREMENT_KEYS = [
        "frontend_required",
        "backend_required",
        "database_required",
        "api_required",
        "authentication_required",
        "external_integration_required",
    ]

    SECONDARY_KEYS = [
        "complexity",
        "design_emphasis",
        "task_intent",
    ]

    _SCOPE_REGISTRY_IDS = {
        "v1": "implementation-scope-v1",
        "v2": "implementation-scope-v2",
        "v4": "implementation-scope-v4",
    }

    def __init__(self, models_dir: Optional[Path] = None, version: Optional[str] = None):
        from analyzers.model_registry import get_default_model_version, resolve_registered_artifact_path

        repo_root = Path(__file__).resolve().parent.parent
        default_scope_ver = get_default_model_version("scope_version", "v4")
        if models_dir is not None:
            self.models_dir = Path(models_dir)
            inferred = self.models_dir.name if self.models_dir.name in self.SUPPORTED_VERSIONS else (
                "v4" if self.models_dir.name == "v4_next" else (version or "custom")
            )
            self.version = inferred
        else:
            normalized = (version if version is not None and str(version).strip() else default_scope_ver).strip().lower()
            if normalized not in self.SUPPORTED_VERSIONS:
                raise ValueError(
                    f"Unsupported scope predictor version '{version}'. "
                    f"Supported versions: {', '.join(self.SUPPORTED_VERSIONS)}"
                )
            self.version = normalized
            self.models_dir = resolve_registered_artifact_path(
                self._SCOPE_REGISTRY_IDS[normalized],
                repo_root=repo_root,
                use_legacy_alias_if_missing=(normalized == "v4"),
            ).parent
        self.is_loaded = False
        self.load_error: Optional[str] = None
        self._feature_pipeline = None
        self._primary_scope_model = None
        self._requirement_models = None
        self._secondary_models = None
        self._metadata: Dict[str, Any] = {}

    def _default_model_version_label(self) -> str:
        if isinstance(self._metadata, dict) and self._metadata.get("model_version"):
            return str(self._metadata["model_version"])
        if self.version == "v4":
            return "v4.0-next-candidate"
        return "v2.0-guardvane" if self.version == "v2" else "v1.0-baseline"

    def load_models(self) -> bool:
        """
        Loads all v1 model artifacts from disk into memory.
        Returns True if successful, False otherwise.
        """
        if self.is_loaded:
            return True

        if not self.models_dir.exists():
            self.load_error = f"Models directory not found at: {self.models_dir.resolve()}"
            return False

        pipe_path = self.models_dir / "feature_pipeline.joblib"
        scope_path = self.models_dir / "primary_scope_model.joblib"
        req_path = self.models_dir / "requirement_models.joblib"
        sec_path = self.models_dir / "secondary_models.joblib"
        meta_path = self.models_dir / "model_metadata.json"

        missing = []
        for p in [pipe_path, scope_path, req_path, sec_path]:
            if not p.exists():
                missing.append(p.name)

        if missing:
            self.load_error = (
                f"Missing required model artifact(s) in {self.models_dir}: {', '.join(missing)}"
            )
            return False

        try:
            self._feature_pipeline = joblib.load(pipe_path)
            self._primary_scope_model = joblib.load(scope_path)
            self._requirement_models = joblib.load(req_path)
            self._secondary_models = joblib.load(sec_path)

            if meta_path.exists():
                with open(meta_path, "r", encoding="utf-8") as f:
                    self._metadata = json.load(f)

            self.is_loaded = True
            self.load_error = None
            return True
        except Exception as e:
            self.load_error = f"Failed to load Implementation Scope model artifacts: {str(e)}"
            self.is_loaded = False
            return False

    def predict(
        self,
        prompt: str,
        requirement_head_versions: Optional[Dict[str, str]] = None,
    ) -> ScopePredictionResult:
        """
        Runs complete Scope Predictor inference on a prompt.
        Optional `requirement_head_versions` routes individual requirement heads
        (e.g. {'authentication_required': 'v4'}) through their own version's
        isolated feature pipeline and model without cross-version dimension mixing.
        """
        disclaimer = (
            f"Statistical classification based on synthetic requirements training distribution ({self.version}). "
            "Predictions indicate architectural signals and required subsystems, not hard guarantees."
        )
        default_version_label = self._default_model_version_label()

        if requirement_head_versions is None:
            from analyzers.model_registry import get_default_model_configuration
            cfg = get_default_model_configuration()
            if self.version == str(cfg.get("scope_version", "v4")).strip().lower():
                default_heads = cfg.get("requirement_head_versions")
                if isinstance(default_heads, dict) and default_heads:
                    requirement_head_versions = dict(default_heads)

        if requirement_head_versions:
            for head_name, head_ver in requirement_head_versions.items():
                if head_name not in self.REQUIREMENT_KEYS:
                    raise ValueError(
                        f"Unknown requirement head '{head_name}'. Valid heads: {', '.join(self.REQUIREMENT_KEYS)}"
                    )
                norm_hv = (head_ver or "").strip().lower()
                if norm_hv not in self.SUPPORTED_VERSIONS:
                    raise ValueError(
                        f"Unsupported scope version '{head_ver}' for requirement head '{head_name}'. "
                        f"Supported versions: {', '.join(self.SUPPORTED_VERSIONS)}"
                    )

        if not self.is_loaded:
            success = self.load_models()
            if not success:
                return ScopePredictionResult(
                    status="model_unavailable",
                    primary_scope="unknown",
                    primary_scope_confidence=0.0,
                    primary_scope_probabilities={},
                    requirements={},
                    complexity="unknown",
                    complexity_confidence=0.0,
                    complexity_probabilities={},
                    design_emphasis="unknown",
                    design_emphasis_confidence=0.0,
                    design_emphasis_probabilities={},
                    task_intent="unknown",
                    task_intent_confidence=0.0,
                    task_intent_probabilities={},
                    model_version=default_version_label,
                    error=self.load_error,
                    disclaimer=disclaimer
                )

        default_version_label = self._default_model_version_label()
        clean_prompt = prompt.strip() if isinstance(prompt, str) else ""
        if not clean_prompt:
            return ScopePredictionResult(
                status="error",
                primary_scope="unclear",
                primary_scope_confidence=0.0,
                primary_scope_probabilities={},
                requirements={},
                complexity="low",
                complexity_confidence=0.0,
                complexity_probabilities={},
                design_emphasis="low",
                design_emphasis_confidence=0.0,
                design_emphasis_probabilities={},
                task_intent="unknown",
                task_intent_confidence=0.0,
                task_intent_probabilities={},
                model_version=default_version_label,
                error="Prompt cannot be empty or contain only whitespace.",
                disclaimer=disclaimer
            )

        try:
            # 1. Feature Extraction
            features = self._feature_pipeline.transform([clean_prompt])

            # 2. Primary Scope Prediction
            scope_classes = list(self._primary_scope_model.classes_)
            scope_probas = self._primary_scope_model.predict_proba(features)[0]
            scope_proba_map = {
                cls_name: round(float(p), 4) for cls_name, p in zip(scope_classes, scope_probas)
            }
            primary_pred = self._primary_scope_model.predict(features)[0]
            primary_conf = round(float(max(scope_probas)), 4)

            # 3. Requirement Predictions (with isolated per-head version routing & calibrated thresholds)
            requirements_map: Dict[str, RequirementPrediction] = {}
            req_head_sources: Dict[str, str] = {}
            override_features_cache: Dict[str, Any] = {self.version: features}
            override_predictors: Dict[str, "ImplementationScopePredictor"] = {self.version: self}

            for req_key in self.REQUIREMENT_KEYS:
                head_ver = (
                    (requirement_head_versions or {}).get(req_key, self.version) or self.version
                ).strip().lower()
                req_head_sources[req_key] = head_ver
                if head_ver not in override_predictors:
                    head_pred = get_scope_predictor(head_ver)
                    if not head_pred.is_loaded and not head_pred.load_models():
                        raise FileNotFoundError(
                            f"Requirement head '{req_key}' requested version '{head_ver}', "
                            f"but artifacts are unavailable: {head_pred.load_error}"
                        )
                    override_predictors[head_ver] = head_pred
                    override_features_cache[head_ver] = head_pred._feature_pipeline.transform([clean_prompt])

                target_pred = override_predictors[head_ver]
                target_feats = override_features_cache[head_ver]
                if req_key in target_pred._requirement_models:
                    model_entry = target_pred._requirement_models[req_key]
                    clf = model_entry["model"]
                    threshold = float(model_entry.get("threshold", 0.5))
                    proba = float(clf.predict_proba(target_feats)[0][1])
                    is_req = bool(proba >= threshold)
                    requirements_map[req_key] = RequirementPrediction(
                        name=req_key,
                        is_required=is_req,
                        predicted_flag=1 if is_req else 0,
                        probability=round(proba, 4),
                        threshold=round(threshold, 4),
                        margin=round(proba - threshold, 4)
                    )
                else:
                    requirements_map[req_key] = RequirementPrediction(
                        name=req_key,
                        is_required=False,
                        predicted_flag=0,
                        probability=0.0,
                        threshold=0.5,
                        margin=-0.5
                    )

            # 4. Secondary Predictions (complexity, design_emphasis, task_intent)
            secondary_results = {}
            for sec_key in self.SECONDARY_KEYS:
                if sec_key in self._secondary_models:
                    sec_entry = self._secondary_models[sec_key]
                    clf = sec_entry["model"]
                    classes = list(clf.classes_)
                    probas = clf.predict_proba(features)[0]
                    proba_map = {
                        cls_name: round(float(p), 4) for cls_name, p in zip(classes, probas)
                    }
                    pred = str(clf.predict(features)[0])
                    conf = round(float(max(probas)), 4)
                    secondary_results[sec_key] = (pred, conf, proba_map)
                else:
                    secondary_results[sec_key] = ("unknown", 0.0, {})

            comp_pred, comp_conf, comp_probas = secondary_results.get("complexity", ("unknown", 0.0, {}))
            design_pred, design_conf, design_probas = secondary_results.get("design_emphasis", ("unknown", 0.0, {}))
            intent_pred, intent_conf, intent_probas = secondary_results.get("task_intent", ("unknown", 0.0, {}))

            version = self._default_model_version_label()

            resolution = _resolve_scope_requirements(
                prompt=clean_prompt,
                raw_requirements=requirements_map,
                primary_scope=primary_pred,
            )

            return ScopePredictionResult(
                status="success",
                primary_scope=resolution["resolved_primary_scope"],
                primary_scope_confidence=primary_conf,
                primary_scope_probabilities=scope_proba_map,
                requirements=requirements_map,
                raw_ml_requirements=dict(requirements_map),
                requirement_resolution=resolution,
                complexity=comp_pred,
                complexity_confidence=comp_conf,
                complexity_probabilities=comp_probas,
                design_emphasis=design_pred,
                design_emphasis_confidence=design_conf,
                design_emphasis_probabilities=design_probas,
                task_intent=intent_pred,
                task_intent_confidence=intent_conf,
                task_intent_probabilities=intent_probas,
                model_version=version,
                requirement_head_sources=req_head_sources,
                error=None,
                disclaimer=disclaimer
            )
        except Exception as e:
            return ScopePredictionResult(
                status="error",
                primary_scope="unclear",
                primary_scope_confidence=0.0,
                primary_scope_probabilities={},
                requirements={},
                complexity="unknown",
                complexity_confidence=0.0,
                complexity_probabilities={},
                design_emphasis="unknown",
                design_emphasis_confidence=0.0,
                design_emphasis_probabilities={},
                task_intent="unknown",
                task_intent_confidence=0.0,
                task_intent_probabilities={},
                model_version=default_version_label,
                error=f"Implementation Scope inference error: {str(e)}",
                disclaimer=disclaimer
            )


# Global singleton instance for promoted production offline inference (models/registry.json)
from analyzers.model_registry import get_default_model_version as _get_default_scope_ver
_DEFAULT_SCOPE_VERSION = _get_default_scope_ver("scope_version", "v4")
scope_predictor = ImplementationScopePredictor(version=_DEFAULT_SCOPE_VERSION)
_SCOPE_PREDICTOR_CACHE: Dict[str, ImplementationScopePredictor] = {_DEFAULT_SCOPE_VERSION: scope_predictor}


def get_scope_predictor(version: Optional[str] = None) -> ImplementationScopePredictor:
    """
    Returns an isolated ImplementationScopePredictor instance for the requested version.
    Defaults to promoted configuration in models/registry.json ('v4').
    """
    normalized = (version if version is not None and str(version).strip() else _DEFAULT_SCOPE_VERSION).strip().lower()
    if normalized not in ImplementationScopePredictor.SUPPORTED_VERSIONS:
        raise ValueError(
            f"Unsupported scope predictor version '{version}'. "
            f"Supported versions: {', '.join(ImplementationScopePredictor.SUPPORTED_VERSIONS)}"
        )
    if normalized == _DEFAULT_SCOPE_VERSION:
        return scope_predictor
    if normalized not in _SCOPE_PREDICTOR_CACHE:
        _SCOPE_PREDICTOR_CACHE[normalized] = ImplementationScopePredictor(version=normalized)
    return _SCOPE_PREDICTOR_CACHE[normalized]


def normalize_scope_context(scope_context: Any) -> Dict[str, Any]:
    """
    Normalizes either a ScopePredictionResult dataclass or plain scope dictionary into
    a consistent structure for downstream comparison and prompt optimization stages.
    """
    if scope_context is None:
        return {"available": False, "requirements": {}, "active_requirements": []}

    if isinstance(scope_context, dict):
        status = scope_context.get("status", "success")
        if status not in ("success", None):
            return {"available": False, "status": status, "requirements": {}, "active_requirements": []}
        primary_scope = str(scope_context.get("primary_scope", "unknown"))
        complexity = str(scope_context.get("complexity", "unknown"))
        design_emphasis = str(scope_context.get("design_emphasis", "unknown"))
        task_intent = str(scope_context.get("task_intent", "unknown"))
        raw_reqs = scope_context.get("requirements") or {}
        reqs: Dict[str, bool] = {}
        for key in ImplementationScopePredictor.REQUIREMENT_KEYS:
            val = raw_reqs.get(key)
            if isinstance(val, RequirementPrediction):
                reqs[key] = bool(val.is_required)
            elif isinstance(val, dict):
                reqs[key] = bool(val.get("is_required", val.get("predicted_flag", False)))
            elif isinstance(val, (bool, int)):
                reqs[key] = bool(val)
        return {
            "available": primary_scope != "unknown" or bool(reqs),
            "status": status,
            "model_version": scope_context.get("model_version", "unknown"),
            "primary_scope": primary_scope,
            "requirements": reqs,
            "active_requirements": [k for k, v in reqs.items() if v],
            "complexity": complexity,
            "design_emphasis": design_emphasis,
            "task_intent": task_intent,
        }

    status = getattr(scope_context, "status", None)
    if status != "success":
        return {"available": False, "status": status or "unavailable", "requirements": {}, "active_requirements": []}

    raw_reqs = getattr(scope_context, "requirements", {}) or {}
    resolution = getattr(scope_context, "requirement_resolution", None) or {}
    resolved_flags = resolution.get("resolved_flags") or {}
    raw_flags: Dict[str, bool] = {}
    reqs: Dict[str, bool] = {}
    for key in ImplementationScopePredictor.REQUIREMENT_KEYS:
        val = raw_reqs.get(key)
        raw_b = bool(
            getattr(val, "is_required", val.get("is_required", False) if isinstance(val, dict) else val)
        ) if val is not None else False
        raw_flags[key] = raw_b
        reqs[key] = bool(resolved_flags.get(key, raw_b))

    return {
        "available": True,
        "status": "success",
        "model_version": getattr(scope_context, "model_version", "unknown"),
        "requirement_head_sources": dict(getattr(scope_context, "requirement_head_sources", {}) or {}),
        "primary_scope": str(resolution.get("resolved_primary_scope") or getattr(scope_context, "primary_scope", "unknown")),
        "requirements": reqs,
        "raw_ml_requirements": raw_flags,
        "requirement_resolution": resolution,
        "active_requirements": [k for k, v in reqs.items() if v],
        "complexity": str(getattr(scope_context, "complexity", "unknown")),
        "design_emphasis": str(getattr(scope_context, "design_emphasis", "unknown")),
        "task_intent": str(getattr(scope_context, "task_intent", "unknown")),
    }

