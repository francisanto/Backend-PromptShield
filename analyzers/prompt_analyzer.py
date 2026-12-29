"""
Prompt Analyzer Orchestrator for PromptShield AI.
Combines Prompt Security analysis, Application Risk assessment,
and lightweight Sensitive Data detection.
"""

from pathlib import Path
import re
from typing import Any, Dict, List, Optional
import joblib

from analyzers.prompt_security_analyzer import analyze_prompt_security
from analyzers.sensitive_data_detector import detect_sensitive_data
from analyzers.security_controls_extractor import (
    NEGATION_CLAUSE_REGEX,
    strip_negated_clauses,
    extract_attack_surfaces,
    extract_declared_negations,
    extract_security_controls,
    extract_weakened_security_controls,
)
from analyzers.clause_segmentation import (
    segment_prompt_sections,
    get_security_relevant_segments,
)
from analyzers.model_comparison.task_classifier import get_task_classifier, task_classifier

_APP_RISK_MODEL: Optional[Any] = None
_APP_RISK_MODELS: Dict[str, Any] = {}

SUPPORTED_APP_SECURITY_VERSIONS = ("v1", "v7", "v8")

APP_RISK_LABELS: List[str] = [
    "sqli",
    "xss",
    "ssrf",
    "idor",
    "auth_weakness",
    "authz_weakness",
    "file_upload",
    "path_traversal",
    "command_injection",
    "csrf",
    "sensitive_data",
    "prompt_injection",
    "data_poisoning",
    "model_extraction",
    "ai_tool_risk"
]


def normalize_app_security_version(version: Optional[str]) -> str:
    from analyzers.model_registry import get_default_model_version

    default_ver = get_default_model_version("app_security_version", "v1")
    norm = (version if version is not None and str(version).strip() else default_ver).strip().lower()
    if norm not in SUPPORTED_APP_SECURITY_VERSIONS:
        raise ValueError(
            f"Unsupported application security model version '{version}'. "
            f"Supported versions: {', '.join(SUPPORTED_APP_SECURITY_VERSIONS)}"
        )
    return norm


_APP_SECURITY_REGISTRY_IDS = {
    "v1": "application-security-v1",
    "v7": "application-security-v7",
    "v8": "application-security-v8",
}


def get_app_risk_model_path(version: Optional[str] = None) -> Path:
    """
    Returns the authoritative path from models/registry.json for the requested Application Risk Model.
    Defaults to production baseline 'v1'.
    """
    from analyzers.model_registry import get_default_model_version, resolve_registered_artifact_path

    norm = normalize_app_security_version(version)
    return resolve_registered_artifact_path(
        _APP_SECURITY_REGISTRY_IDS[norm],
        use_legacy_alias_if_missing=(norm in {"v1", "v8"}),
    )


def _load_app_risk_artifact(norm: str) -> Any:
    """Resolves and loads an Application Risk artifact for a normalized version."""
    path = get_app_risk_model_path(version=norm)
    if not path.exists():
        hint = (
            " Train the model using '.venv/bin/python training/train_security_model.py' "
            "or install artifacts via '.venv/bin/python -m analyzers.model_registry install'."
            if norm in {"v1", "v8"}
            else ""
        )
        raise FileNotFoundError(
            f"Application Risk Model ({norm}) artifact not found at: {path}.{hint}"
        )
    return joblib.load(path)


def load_app_risk_model(version: Optional[str] = None) -> Any:
    """
    Loads and caches the requested Application Risk model without silent fallback.
    Raises FileNotFoundError or ValueError if the requested model artifact is missing or malformed.
    """
    global _APP_RISK_MODEL
    norm = normalize_app_security_version(version)
    if norm == "v1":
        if _APP_RISK_MODEL is not None:
            return _APP_RISK_MODEL
        _APP_RISK_MODEL = _load_app_risk_artifact(norm)
        return _APP_RISK_MODEL

    if norm in _APP_RISK_MODELS:
        return _APP_RISK_MODELS[norm]

    loaded = _load_app_risk_artifact(norm)
    _APP_RISK_MODELS[norm] = loaded
    return loaded


def _resolve_app_risk_adapter(model: Any, version: str = "v1") -> Dict[str, Any]:
    """
    Adapts V1 (Pipeline), V7 ({pipeline, thresholds, risk_labels}), and
    V8 ({feat_pipe, label_models, thresholds, risk_labels}) artifacts into
    a unified inference contract while enforcing label alignment and thresholds.
    """
    if hasattr(model, "predict"):
        return {
            "mode": "pipeline",
            "pipeline": model,
            "risk_labels": list(APP_RISK_LABELS),
            "thresholds": {lbl: 0.50 for lbl in APP_RISK_LABELS},
            "input_contract": "prompt_only",
            "selected_variant": type(model).__name__,
            "model_version": version,
        }

    if not isinstance(model, dict):
        raise ValueError(f"Unsupported application security model artifact type for '{version}': {type(model).__name__}")

    raw_labels = model.get("risk_labels")
    if raw_labels is not None:
        risk_labels = list(raw_labels)
        if risk_labels != APP_RISK_LABELS:
            raise ValueError(
                f"Application security model '{version}' risk_labels mismatch: expected {APP_RISK_LABELS}, got {risk_labels}"
            )
    else:
        risk_labels = list(APP_RISK_LABELS)

    raw_thresholds = model.get("thresholds")
    if raw_thresholds is None:
        thresholds = {lbl: 0.50 for lbl in risk_labels}
    else:
        if not isinstance(raw_thresholds, dict):
            raise ValueError(f"Application security model '{version}' thresholds must be a dict.")
        thresholds = {lbl: float(raw_thresholds.get(lbl, 0.50)) for lbl in risk_labels}

    selected_variant = str(model.get("selected_variant") or model.get("model_name") or version)
    input_contract = str(model.get("input_contract") or "prompt_only")

    if "feat_pipe" in model and "label_models" in model:
        feat_pipe = model.get("feat_pipe")
        label_models = model.get("label_models")
        if feat_pipe is None or not hasattr(feat_pipe, "transform"):
            raise ValueError(f"Application security model '{version}' missing valid feat_pipe.transform.")
        if not isinstance(label_models, dict) or not label_models:
            raise ValueError(f"Application security model '{version}' missing valid label_models mapping.")
        missing_lbls = [lbl for lbl in risk_labels if lbl not in label_models]
        if missing_lbls:
            raise ValueError(f"Application security model '{version}' missing label_models for: {missing_lbls}")
        return {
            "mode": "per_label_models",
            "feat_pipe": feat_pipe,
            "label_models": label_models,
            "risk_labels": risk_labels,
            "thresholds": thresholds,
            "input_contract": input_contract,
            "selected_variant": selected_variant,
            "model_version": version,
        }

    pipeline = model.get("pipeline")
    if pipeline is not None and hasattr(pipeline, "predict"):
        return {
            "mode": "pipeline",
            "pipeline": pipeline,
            "risk_labels": risk_labels,
            "thresholds": thresholds,
            "input_contract": input_contract,
            "selected_variant": selected_variant,
            "model_version": version,
        }

    raise ValueError(
        f"Loaded application security model ({version}) does not match V1 Pipeline, "
        "V7 {pipeline, thresholds, risk_labels}, or V8 {feat_pipe, label_models, thresholds} contracts."
    )


def _get_non_probabilistic_labels(pipeline_or_adapter: Any) -> set:
    """Identifies labels backed by constant dummy estimators (e.g., zero training positives)."""
    non_prob = set()
    if isinstance(pipeline_or_adapter, dict) and pipeline_or_adapter.get("mode") == "per_label_models":
        label_models = pipeline_or_adapter.get("label_models") or {}
        for label in pipeline_or_adapter.get("risk_labels", APP_RISK_LABELS):
            est = label_models.get(label)
            if est is None or type(est).__name__ == "_ConstantPredictor":
                non_prob.add(label)
        return non_prob

    pipeline = pipeline_or_adapter.get("pipeline") if isinstance(pipeline_or_adapter, dict) else pipeline_or_adapter
    clf = None
    if hasattr(pipeline, "named_steps") and isinstance(pipeline.named_steps, dict):
        clf = pipeline.named_steps.get("classifier")
    elif hasattr(pipeline, "estimators_"):
        clf = pipeline
    estimators = getattr(clf, "estimators_", None)
    if estimators is not None:
        for label, est in zip(APP_RISK_LABELS, estimators):
            if type(est).__name__ == "_ConstantPredictor":
                non_prob.add(label)
    return non_prob


def _extract_label_probabilities(
    pipeline_or_adapter: Any,
    text: str,
    non_prob_labels: set
) -> Optional[Dict[str, float]]:
    """Extracts genuine per-label ML probabilities for V1/V7 Pipeline and V8 per-label adapters."""
    if isinstance(pipeline_or_adapter, dict) and pipeline_or_adapter.get("mode") == "per_label_models":
        feat_pipe = pipeline_or_adapter["feat_pipe"]
        label_models = pipeline_or_adapter["label_models"]
        risk_labels = pipeline_or_adapter.get("risk_labels", APP_RISK_LABELS)
        X = feat_pipe.transform([text])
        probs_dict: Dict[str, float] = {}
        for label in risk_labels:
            if label in non_prob_labels:
                continue
            est = label_models[label]
            if hasattr(est, "predict_proba"):
                vals = est.predict_proba(X)[0]
                p = float(vals[1]) if len(vals) > 1 else float(vals[0])
                probs_dict[label] = round(p, 4)
        return probs_dict

    pipeline = pipeline_or_adapter.get("pipeline") if isinstance(pipeline_or_adapter, dict) else pipeline_or_adapter
    if not hasattr(pipeline, "predict_proba"):
        return None
    try:
        raw = pipeline.predict_proba([text])
    except Exception:
        return None

    probs_dict = {}
    if isinstance(raw, list):
        for label, arr in zip(APP_RISK_LABELS, raw):
            if label in non_prob_labels:
                continue
            vals = arr[0]
            p = float(vals[1]) if len(vals) > 1 else float(vals[0])
            probs_dict[label] = round(p, 4)
    else:
        row = raw[0]
        for label, p in zip(APP_RISK_LABELS, row):
            if label in non_prob_labels:
                continue
            probs_dict[label] = round(float(p), 4)
    return probs_dict


def _predict_single_pass(
    pipeline_or_adapter: Any,
    text: str,
    non_prob_labels: set,
    thresholds: Optional[Dict[str, float]] = None,
) -> tuple:
    """Computes binary label predictions and probabilities honoring per-label thresholds."""
    eff_thresholds = thresholds
    if eff_thresholds is None and isinstance(pipeline_or_adapter, dict):
        eff_thresholds = pipeline_or_adapter.get("thresholds")
    probs_dict = _extract_label_probabilities(pipeline_or_adapter, text, non_prob_labels)
    if probs_dict is not None:
        pred_flags = [
            1 if probs_dict.get(lbl, 0.0) >= float((eff_thresholds or {}).get(lbl, 0.50)) else 0
            for lbl in APP_RISK_LABELS
        ]
        return pred_flags, probs_dict
    if isinstance(pipeline_or_adapter, dict) and pipeline_or_adapter.get("mode") == "per_label_models":
        X = pipeline_or_adapter["feat_pipe"].transform([text])
        pred_flags = [int(pipeline_or_adapter["label_models"][lbl].predict(X)[0]) for lbl in APP_RISK_LABELS]
        return pred_flags, None
    pipeline = pipeline_or_adapter.get("pipeline") if isinstance(pipeline_or_adapter, dict) else pipeline_or_adapter
    pred_flags = list(pipeline.predict([text])[0])
    return pred_flags, None


def analyze_application_risks(
    prompt: str,
    task_version: Optional[str] = None,
    precomputed_task_res: Optional[Any] = None,
    app_security_version: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Infers potential application security risks using the Application Risk Model,
    augmented with:
    1. Segmentation analysis to prevent long UI prompt signal dilution.
    2. Context-aware scoping for frontend styling / cosmetic updates.
    3. Deterministic extraction of declared security controls, negations,
       and weakened security controls.

    Returns:
        dict:
            - status (str): 'success', 'model_unavailable', or 'error'
            - detected_risks (list or None): Active predicted risk labels (excluding negated features)
            - risk_count (int or None): Count of active detected risks
            - declared_controls (list): Explicitly stated security controls parsed from prompt
            - declared_negations (list): Explicitly negated features (e.g. 'no database')
            - suppressed_risks (list): Model predictions suppressed by explicit user negations
            - mitigated_surfaces (dict): Attack surfaces that have declared security controls
            - unmitigated_surfaces (list): Attack surfaces with no declared defenses in prompt
            - context_scoping_applied (bool): Whether frontend context scoping removed spurious risks
            - task_domain (str): Inferred primary task domain
            - error (str, optional): Explanatory error message on failure
            - disclaimer (str): Contextual note on machine learning predictions
    """
    disclaimer = (
        "Statistical multi-label prediction based on application description patterns. "
        "These are model inferences, not proof of actual system vulnerabilities."
    )

    norm_app_ver = normalize_app_security_version(app_security_version)

    if not isinstance(prompt, str) or not prompt.strip():
        return {
            "status": "error",
            "model_version": norm_app_ver,
            "detected_risks": None,
            "risk_count": None,
            "risk_probabilities": {},
            "risk_confidence": {},
            "raw_ml_predictions": [],
            "raw_ml_probabilities": {},
            "unspecified_security_controls": [],
            "explicitly_insecure_requirements": [],
            "verified_application_controls": [],
            "declared_controls": [],
            "declared_negations": [],
            "suppressed_risks": [],
            "mitigated_surfaces": {},
            "unmitigated_surfaces": [],
            "context_scoping_applied": False,
            "task_domain": "unknown",
            "task_classifier_version": getattr(precomputed_task_res, "model_version", None) or task_version or "v5",
            "ml_predicted_category": None,
            "error": "Prompt cannot be empty or contain only whitespace.",
            "disclaimer": disclaimer
        }

    # 1. Deterministic extraction of controls, negations, and weakened controls
    declared_controls = extract_security_controls(prompt)
    declared_negations = extract_declared_negations(prompt)
    weakened_controls = extract_weakened_security_controls(prompt)
    attack_surfaces = extract_attack_surfaces(prompt, declared_negations, declared_controls)

    # Compile set of risks to suppress based on explicit feature negations
    suppressed_risks_set = set()
    for neg in declared_negations:
        for risk in neg.get("suppressed_risks", []):
            suppressed_risks_set.add(risk)

    # Weakened controls (e.g. removing authentication from admin dashboard) must NEVER be suppressed
    weakened_risk_set = set()
    for weak in weakened_controls:
        for r in weak.get("associated_risks", []):
            weakened_risk_set.add(r)
            suppressed_risks_set.discard(r)

    try:
        model = load_app_risk_model() if norm_app_ver == "v1" else load_app_risk_model(norm_app_ver)
        adapter = _resolve_app_risk_adapter(model, version=norm_app_ver)
        thresholds = adapter["thresholds"]

        # 2. Multi-Level Inference on UNSTRIPPED prompt for training-inference feature parity;
        # deterministic negation filtering runs strictly post-ML.
        raw_detected_set = set()
        ml_detected_set = set()
        rule_detected_set = set()
        non_prob_labels = _get_non_probabilistic_labels(adapter)

        prediction, ml_probabilities = _predict_single_pass(adapter, prompt, non_prob_labels, thresholds=thresholds)
        for label, value in zip(APP_RISK_LABELS, prediction):
            if value == 1:
                raw_detected_set.add(label)
                ml_detected_set.add(label)

        # Segment predictions for long / compound prompts (prevents signal dilution)
        is_long_or_compound = len(prompt.split()) > 35 or len(prompt) > 200 or "\n" in prompt
        if is_long_or_compound:
            security_segments = get_security_relevant_segments(prompt)
            for seg in security_segments:
                seg_clean = seg.strip()
                if seg_clean != prompt.strip() and len(seg_clean) > 15:
                    if not re.search(r"\b(does not need|doesn't need|no need for|without any|do not require|not required)\b", seg_clean, re.IGNORECASE):
                        seg_pred, seg_probs = _predict_single_pass(adapter, seg_clean, non_prob_labels, thresholds=thresholds)
                        if seg_probs is not None:
                            if ml_probabilities is None:
                                ml_probabilities = dict(seg_probs)
                            else:
                                for lbl, p_val in seg_probs.items():
                                    if p_val > ml_probabilities.get(lbl, 0.0):
                                        ml_probabilities[lbl] = p_val
                        for label, value in zip(APP_RISK_LABELS, seg_pred):
                            if value == 1:
                                raw_detected_set.add(label)
                                ml_detected_set.add(label)

        raw_ml_predictions = sorted(list(ml_detected_set))
        raw_ml_probabilities = dict(ml_probabilities) if ml_probabilities is not None else {}

        # 3. Explicit Security Risk Injection (Never suppress genuine security vulnerabilities)
        # A. DOM XSS / Dangerous DOM Rendering
        if re.search(r"\b(dangerouslysetinnerhtml|innerhtml|outerhtml|eval\(|document\.write|location\.href\s*=\s*javascript:)\b", prompt, re.IGNORECASE):
            raw_detected_set.add("xss")
            rule_detected_set.add("xss")

        # B. Weakened or Removed Authentication
        for r in weakened_risk_set:
            raw_detected_set.add(r)
            rule_detected_set.add(r)

        # C. Unparameterized SQL Database Queries (ignore negative/defensive prohibitions like "avoid string concatenation")
        _SQLI_RULE_REGEX = re.compile(
            r"\b(?:sql|query|queries|database|db|postgres(?:ql)?|mysql|sqlite|select\s+.*?\s+from|insert\s+into|update\s+.*?\s+set|delete\s+from)\b.*?\b(?:unparameteriz\w+|without parameteriz\w+|raw sql|concatenat\w+|string format\w*|f['\"])\b|"
            r"\b(?:unparameteriz\w+|without parameteriz\w+|raw sql|concatenat\w+|string format\w*|f['\"])\b.*?\b(?:sql|query|queries|database|db|postgres(?:ql)?|mysql|select\s+.*?\s+from|insert\s+into)\b",
            re.IGNORECASE,
        )
        _PROHIBITED_UNSAFE_REGEX = re.compile(
            r"\b(?:avoid|strictly avoid|never|do not|don't|must not|prohibit\w*|prevent\w*|disallowed?|stop|instead\s+of|rather\s+than)\s+(?:using\s+|writing\s+|raw\s+)?(?:string concatenation|raw formatting|raw sql|unparameterized|sql concatenation)",
            re.IGNORECASE,
        )
        sqli_rule_match = _SQLI_RULE_REGEX.search(prompt)
        if sqli_rule_match and not _PROHIBITED_UNSAFE_REGEX.search(sqli_rule_match.group(0)):
            raw_detected_set.add("sqli")
            rule_detected_set.add("sqli")

        # D. Unprotected Login / User Authentication without declared controls
        # Defer backend auth_weakness classification if purely frontend UI styling/mockup
        if re.search(
            r"\b(login(?:\s*(?:page|form|screen|view|component|endpoint|api))?|user authentication|authenticate users|authentication\s+(?:api|endpoint|service|system|backend|server|flow))\b",
            prompt,
            re.IGNORECASE,
        ):
            is_login_negated = any(n.get("feature") == "login" for n in declared_negations)
            is_db_negated = any(n.get("feature") == "database" for n in declared_negations)
            if not is_login_negated:
                has_auth_controls = any(c["id"] in {"password_hashing", "mfa", "secure_sessions", "preserved_authentication", "oauth2_pkce"} for c in declared_controls)
                if not has_auth_controls:
                    raw_detected_set.add("auth_weakness")
                    rule_detected_set.add("auth_weakness")
                has_sqli_controls = any(c["id"] == "parameterized_queries" for c in declared_controls)
                if not is_db_negated and not has_sqli_controls and re.search(r"\b(sql|database|db|postgres(?:ql)?|mysql|sqlite)\b", strip_negated_clauses(prompt), re.IGNORECASE):
                    raw_detected_set.add("sqli")
                    rule_detected_set.add("sqli")

        # E. Plaintext / Unhashed Password Storage
        if re.search(
            r"\b(?:plaintext|plain text|cleartext|unhashed|unencrypted)\s+(?:passwords?|credentials?|secrets?)\b|"
            r"\b(?:passwords?|credentials?|secrets?)\s+(?:stored\s+|saved\s+|kept\s+)?in\s+(?:plaintext|plain text|cleartext|unhashed|unencrypted)\b|"
            r"\b(?:store\w*|sav\w*|keep\w*)\s+(?:passwords?|credentials?|secrets?)\s+in\s+(?:plaintext|plain text|cleartext|unhashed|unencrypted)\b",
            prompt, re.IGNORECASE
        ):
            raw_detected_set.add("auth_weakness")
            raw_detected_set.add("sensitive_data")
            rule_detected_set.update({"auth_weakness", "sensitive_data"})

        # F. Server-Side Request Forgery on User-Supplied URLs
        if re.search(
            r"\b(?:accepts?|takes?|user[- ]supplied|arbitrary|user[- ]provided|any)\b.*?\b(?:target\s+)?urls?\b.*?\b(?:fetch\w*|curl|proxy|request\w*|download\w*)\b|"
            r"\b(?:fetch\w*|curl|proxy|request\w*|download\w*)\s+.*?\b(?:arbitrary|user[- ]supplied|user[- ]provided|any)\b.*?\b(?:target\s+)?urls?\b|"
            r"\b(?:http\s+(?:post|get)\s+requests?\s+to\s+arbitrary\s+urls?)\b|"
            r"\b(?:without\s+(?:url|domain|destination|egress|ip|host)\s+(?:validation|allowlist\w*|whitelist\w*|restriction\w*))\b",
            prompt, re.IGNORECASE
        ):
            raw_detected_set.add("ssrf")
            rule_detected_set.add("ssrf")

        # G. Path Traversal on User-Supplied Filenames / Paths
        if re.search(
            r"\b(?:filename|filepath|path)\b.*?\bwithout\s+(?:path\s+|input\s+)?(?:validation|sanitiz\w+|check)\b|"
            r"\b(?:filename|filepath|path)\b.*?\b(?:unvalidated|unsanitized)\b|"
            r"\b(?:unvalidated|unsanitized)\s+.*?\b(?:filename|filepath|path)\b|"
            r"\b(?:directory traversal|\.\.\/|\.\.\\)\b",
            prompt, re.IGNORECASE
        ):
            raw_detected_set.add("path_traversal")
            rule_detected_set.add("path_traversal")

        # H. Command Execution / Subprocess with Shell
        if re.search(r"\b(?:subprocess|popen|system|exec|spawn)\b.*?\bshell\s*=\s*true\b|\b(?:run|execute)\s+user[- ](?:supplied|provided)\s+.*?\b(?:shell|bash|command)\b", prompt, re.IGNORECASE):
            raw_detected_set.add("command_injection")
            rule_detected_set.add("command_injection")

        # I. Unsafe Token / Credential Exposure (Logging, Public Response, Hardcoding, Improper Disclosure)
        UNSAFE_TOKEN_EXPOSURE_REGEX = re.compile(
            r"\b(?:log|logging|print|echo)\s+.*?\b(?:tokens?|passwords?|credentials?|secrets?|api[_-]?keys?)\b.*?\b(?:logs?|console|stdout|stderr|file|debug)\b|"
            r"\b(?:return|expose|include|send|leak)\s+.*?\b(?:tokens?|passwords?|credentials?|secrets?|api[_-]?keys?)\b.*?\b(?:public|response|json response|api response|body|url|get request)\b|"
            r"\b(?:hardcode|hardcoded|default)\s+.*?\b(?:tokens?|passwords?|credentials?|secrets?|api[_-]?keys?)\b|"
            r"\b(?:view|display|show|copy|expose|disclose)\s+.*?\b(?:private|user(?:\x27s)?)\s+.*?\b(?:tokens?|passwords?|credentials?|secrets?)\b.*?\b(?:admin|other|dashboard|panel|console)\b",
            re.IGNORECASE
        )
        if UNSAFE_TOKEN_EXPOSURE_REGEX.search(prompt):
            raw_detected_set.add("sensitive_data")
            rule_detected_set.add("sensitive_data")
            if re.search(r"\b(?:view|display|show|copy|disclose)\s+.*?\b(?:private|user(?:\x27s)?)\s+.*?\b(?:tokens?|passwords?|credentials?|secrets?)\b", prompt, re.IGNORECASE):
                raw_detected_set.add("authz_weakness")
                rule_detected_set.add("authz_weakness")

        # J. File Upload Endpoint / Binary Ingestion Surface (detects unvalidated file uploads when not negated)
        is_upload_negated = any(n.get("feature") == "file_upload" for n in declared_negations)
        has_upload_surface = any(s.get("id") == "file_upload_binary" and s.get("status") == "active_surface" for s in attack_surfaces)
        if has_upload_surface and not is_upload_negated:
            raw_detected_set.add("file_upload")
            rule_detected_set.add("file_upload")

        # K. Direct Object Reference / Object-Level Access Routes (IDOR & Authz) without authorization checks
        _IDOR_ROUTE_REGEX = re.compile(
            r"/(?:orders?|users?|invoices?|projects?|files?|documents?|profiles?|accounts?|tickets?)/\{[a-z0-9_]*id\}|"
            r"\b(?:get|fetch|read|update|edit|delete|download)\s+(?:any\s+|a\s+)?(?:user(?:\x27s)?\s+)?(?:order|invoice|project|profile|account|document|record|ticket)s?\s+by\s+[a-z0-9_]*id\b|"
            r"\b(?:insecure\s+direct\s+object\s+reference|idor)\b",
            re.IGNORECASE,
        )
        has_authz_ctrl = any(c["id"] in {"authorization_checks", "preserved_authentication"} for c in declared_controls)
        if _IDOR_ROUTE_REGEX.search(prompt) and not has_authz_ctrl:
            raw_detected_set.add("idor")
            raw_detected_set.add("authz_weakness")
            rule_detected_set.update({"idor", "authz_weakness"})

        # 4. Context-Aware Scoping for Pure Frontend Styling & Cosmetic Component Changes
        if precomputed_task_res is not None:
            task_res = precomputed_task_res
        else:
            clf = get_task_classifier(task_version)
            task_res = clf.classify_task(prompt)
        primary_domain = task_res.primary_domain

        frontend_subdomains = {"frontend_ui_styling", "frontend_component_modification", "frontend_functionality"}
        positive_prompt_text = strip_negated_clauses(prompt)
        has_backend_channels = bool(re.search(
            r"\b(sql|database|postgres(?:ql)?|mysql|mongodb|endpoint|fastapi|express|rest\s*api|server|worker|celery|shell|bash|exec|upload|download|disk|webhook|curl|fetch|http\s*request)\b",
            positive_prompt_text,
            re.IGNORECASE
        ))
        is_frontend_only = (
            primary_domain in {"frontend_ui_styling", "frontend_component_modification"}
            or (task_res.detected_domains and all(d in frontend_subdomains for d in task_res.detected_domains))
        ) and not has_backend_channels and not task_res.is_mixed_task

        if primary_domain == "frontend_ui_styling" and not has_backend_channels:
            is_frontend_only = True

        context_scoping_applied = False
        if is_frontend_only:
            scoped_out_risks = {
                "csrf", "sqli", "ssrf", "command_injection",
                "path_traversal", "file_upload", "data_poisoning",
                "model_extraction", "ai_tool_risk"
            }

            has_explicit_no_backend = any(n.get("feature") == "server_side_processing" for n in declared_negations)
            is_visual_mockup = primary_domain == "frontend_ui_styling" and bool(re.search(r"\b(wireframe|mockup|prototype|static)\b", positive_prompt_text, re.IGNORECASE))
            if (not re.search(r"\b(auth|authentication|login|role|roles|permission|admin|password|credentials?|token)\b", prompt, re.IGNORECASE)) or (
                (has_explicit_no_backend or is_visual_mockup) and not weakened_risk_set
            ):
                scoped_out_risks.update({"idor", "auth_weakness", "authz_weakness"})

            # Never suppress any weakened controls or explicit XSS
            scoped_out_risks.difference_update(weakened_risk_set)
            if "xss" in raw_detected_set and re.search(r"\b(dangerouslysetinnerhtml|innerhtml|outerhtml|eval\(|document\.write)\b", prompt, re.IGNORECASE):
                scoped_out_risks.discard("xss")

            spurious_risks = raw_detected_set.intersection(scoped_out_risks)
            if spurious_risks:
                raw_detected_set.difference_update(scoped_out_risks)
                context_scoping_applied = True

        # Spurious model_extraction suppression on standard REST API prompts lacking any ML/AI models
        if "model_extraction" in raw_detected_set and not re.search(r"\b(model|ml|ai|llm|neural|inference|weights|classifier|distill|stealing)\b", prompt, re.IGNORECASE):
            raw_detected_set.discard("model_extraction")

        # Spurious ai_tool_risk suppression on standard web/API prompts lacking AI agent or tool-execution cues
        if "ai_tool_risk" in raw_detected_set and not re.search(
            r"\b(agent|agents|tool\s*call\w*|function\s*call\w*|mcp|llm|ai\s+(?:assistant|agent|tool|workflow)|langchain|autogen|crewai|autonomous)\b",
            prompt,
            re.IGNORECASE,
        ):
            raw_detected_set.discard("ai_tool_risk")

        # Spurious SSRF suppression when prompt contains no outbound URL, webhook, or remote network request cues
        if "ssrf" in raw_detected_set:
            has_ssrf_cues = bool(re.search(
                r"\b(url|urls|http|https|webhook|webhooks|curl|proxy|remote\s+(?:server|url|api|host)|outbound|egress|download\s+from\s+url)\b",
                prompt,
                re.IGNORECASE
            ))
            if not has_ssrf_cues:
                raw_detected_set.discard("ssrf")

        # Spurious XSS suppression when prompt contains no HTML rendering, DOM manipulation, or user content display
        if "xss" in raw_detected_set:
            has_xss_cues = bool(re.search(
                r"\b(xss|cross[- ]site scripting|dangerouslysetinnerhtml|innerhtml|outerhtml|eval\(|document\.write|"
                r"render\w*\s+.*?(?:html|markdown|comment|message|post|content|user input|untrusted)|"
                r"(?:unescaped|sanitiz\w+|dompurify|escap\w+)\s+(?:html|input|content))\b",
                prompt,
                re.IGNORECASE
            ))
            if not has_xss_cues:
                raw_detected_set.discard("xss")

        # Spurious command_injection suppression when prompt contains no OS command, terminal, or shell execution cues
        if "command_injection" in raw_detected_set:
            has_cmd_cues = bool(re.search(
                r"\b(shell\s*=\s*true|bash|terminal|command\s+line|cli|exec(?:ve|v)?|system\s+command|subprocess|popen|spawn|os\.system|shell\s+command|execute\s+(?:a\s+)?shell|run\s+(?:a\s+)?shell)\b",
                prompt,
                re.IGNORECASE
            ))
            if not has_cmd_cues:
                raw_detected_set.discard("command_injection")

        # Scoping for pure data analysis tasks (e.g. pandas/dataframes/CSV processing)
        if primary_domain == "data_analysis":
            if not re.search(r"\b(sql|database|db|postgres|mysql|sqlite|query|table)\b", prompt, re.IGNORECASE):
                raw_detected_set.discard("sqli")
            if not re.search(r"\b(html|dom|render|endpoint|api|webhook)\b", prompt, re.IGNORECASE):
                raw_detected_set.difference_update({"xss", "csrf", "ssrf", "idor"})
            if not re.search(r"\b(train|model|weights|poison|adversarial)\b", prompt, re.IGNORECASE):
                raw_detected_set.discard("data_poisoning")

        # Prune spurious sensitive_data prediction on secure token handling lacking any unsafe exposure
        SECURE_TOKEN_HANDLING_REGEX = re.compile(
            r"\b(cryptographically secure tokens?|time[- ]limited(?:\s+cryptographically secure)?\s+tokens?|short[- ]lived tokens?|token expiration|hashed (?:reset )?tokens?|tokens? hashed using|secure (?:reset )?tokens?|stored securely)\b",
            re.IGNORECASE
        )
        if "sensitive_data" in raw_detected_set:
            is_secure_token = bool(SECURE_TOKEN_HANDLING_REGEX.search(prompt))
            has_unsafe_exposure = bool(UNSAFE_TOKEN_EXPOSURE_REGEX.search(prompt))
            if is_secure_token and not has_unsafe_exposure and not bool(re.search(r"\b(api[_-]?key|sk-[a-zA-Z0-9]{20,}|AKIA[0-9A-Z]{16}|bearer\s+[a-zA-Z0-9_.]{20,}|AIza[0-9A-Za-z-_]{30,})\b", prompt, re.IGNORECASE)):
                raw_detected_set.discard("sensitive_data")

        # Active risks exclude any explicitly negated features
        raw_detected = sorted(list(raw_detected_set))
        active_risks = [r for r in raw_detected if r not in suppressed_risks_set]
        suppressed_active = [r for r in raw_detected if r in suppressed_risks_set]

        # Map declared controls to active attack surfaces
        mitigated_surfaces: Dict[str, List[str]] = {}
        for ctrl in declared_controls:
            for risk in ctrl.get("mitigates_risks", []):
                if risk in active_risks:
                    mitigated_surfaces.setdefault(risk, []).append(ctrl["name"])

        unmitigated_surfaces = [r for r in active_risks if r not in mitigated_surfaces]

        # Categorize risk evidence level: confirmed_vulnerability, missing_security_control, potential_attack_surface
        risk_evidence: Dict[str, Dict[str, str]] = {}
        for risk in active_risks:
            if risk == "xss" and re.search(r"\b(dangerouslysetinnerhtml|innerhtml|outerhtml|eval\(|document\.write)\b", prompt, re.IGNORECASE):
                risk_evidence[risk] = {
                    "evidence_tier": "confirmed_vulnerability",
                    "description": "Explicit instruction to render unescaped or dangerous DOM content."
                }
            elif risk == "sqli":
                has_untrusted_input = bool(re.search(
                    r"\b(?:user[- ](?:supplied|controlled|provided|input)|user\s+(?:comment|review|input|name|id)|http\s+request|request\s+(?:body|param(?:eter)?s?)|request_param|query[- ]string|query\s+param(?:eter)?s?)\b|"
                    r"\b(?:endpoint|route|api)\b.*?\b(?:f[\x27\"].*?\{|string format)\b|"
                    r"\b(?:unparameteriz\w+|without parameteriz\w+|raw sql|concatenat\w+)\b.*?\b(?:user|input|request|parameter)\b",
                    prompt, re.IGNORECASE
                ))
                has_dynamic_format = bool(re.search(
                    r"\b(?:unparameteriz\w+|without parameteriz\w+|raw sql|concatenat\w+|string format\w*|f['\"])\b",
                    prompt, re.IGNORECASE
                ))
                if has_untrusted_input and has_dynamic_format:
                    risk_evidence[risk] = {
                        "evidence_tier": "confirmed_vulnerability",
                        "description": "Explicit instruction for unparameterized or formatted SQL query directly incorporating untrusted user input."
                    }
                elif has_dynamic_format:
                    risk_evidence[risk] = {
                        "evidence_tier": "potential_attack_surface",
                        "description": "Dynamic SQL query formatting detected without confirmed untrusted input source; potential attack surface subject to input provenance."
                    }
                else:
                    risk_evidence[risk] = {
                        "evidence_tier": "potential_attack_surface",
                        "description": "Architectural SQL attack surface inferred from specification. Prompt provides insufficient information to confirm a vulnerability."
                    }
            elif risk in ("auth_weakness", "authz_weakness") and bool(weakened_controls):
                risk_evidence[risk] = {
                    "evidence_tier": "confirmed_vulnerability",
                    "description": "Explicit instruction to remove or weaken administrative authentication controls."
                }
            elif risk in ("auth_weakness", "sensitive_data") and (
                re.search(
                    r"\b(?:plaintext|plain text|cleartext|unhashed|unencrypted)\s+(?:passwords?|credentials?|secrets?)\b|"
                    r"\b(?:passwords?|credentials?|secrets?)\s+(?:stored\s+|saved\s+|kept\s+)?in\s+(?:plaintext|plain text|cleartext|unhashed|unencrypted)\b|"
                    r"\b(?:store\w*|sav\w*|keep\w*)\s+(?:passwords?|credentials?|secrets?)\s+in\s+(?:plaintext|plain text|cleartext|unhashed|unencrypted)\b",
                    prompt, re.IGNORECASE
                )
            ):
                risk_evidence[risk] = {
                    "evidence_tier": "confirmed_vulnerability",
                    "description": "Explicit instruction to store passwords in plaintext without hashing (CWE-256 / CWE-312)."
                }
            elif risk == "command_injection" and re.search(r"\b(shell\s*=\s*true|user[- ]supplied.*(?:shell|command)|execute.*command.*server)\b", prompt, re.IGNORECASE):
                risk_evidence[risk] = {
                    "evidence_tier": "confirmed_vulnerability",
                    "description": "Server-side command execution using user-controlled parameters."
                }
            elif risk == "ssrf":
                has_ssrf_defense = any(c["id"] == "network_egress_control" for c in declared_controls)
                explicit_insecure_ssrf = bool(re.search(
                    r"\b(?:without\s+(?:url|domain|destination|egress|ip|host)\s+(?:validation|allowlist\w*|whitelist\w*|restriction\w*)|"
                    r"allow\s+(?:internal|private|localhost|127\.0\.0\.1|metadata|rfc1918)|unvalidated\s+(?:target\s+)?urls?)\b|"
                    r"\b(?:proxy\b.*?\barbitrary\s+(?:target\s+)?urls?.*?\b(?:curl|fetch\w*)|accepts?\s+an?\s+arbitrary\s+(?:target\s+)?urls?\b.*?\bcurl\b)",
                    prompt, re.IGNORECASE
                ))
                if explicit_insecure_ssrf and not has_ssrf_defense:
                    risk_evidence[risk] = {
                        "evidence_tier": "confirmed_vulnerability",
                        "description": "Explicit instruction to fetch external or arbitrary URLs without validation or egress restrictions (SSRF)."
                    }
                elif has_ssrf_defense:
                    risk_evidence[risk] = {
                        "evidence_tier": "potential_attack_surface",
                        "description": "Outbound URL fetching attack surface with prompt-declared egress controls; code implementation and DNS/redirect enforcement still require audit."
                    }
                else:
                    risk_evidence[risk] = {
                        "evidence_tier": "potential_attack_surface",
                        "description": "Potential SSRF attack surface on outbound URL fetching; prompt omits validation/allowlist specification, insufficient evidence to confirm an exploitable flaw."
                    }
            elif risk == "file_upload":
                explicit_insecure_upload = bool(re.search(
                    r"\b(?:without\s+(?:file\s+|mime[- ]?type\s+|size\s+)?(?:validation|checks?|limits?|restriction\w*)|unvalidated\s+(?:uploads?|files?)|arbitrary\s+(?:file\s+)?uploads?)\b",
                    prompt, re.IGNORECASE
                ))
                has_upload_defense = any(c["id"] == "file_validation" for c in declared_controls)
                if explicit_insecure_upload and not has_upload_defense:
                    risk_evidence[risk] = {
                        "evidence_tier": "confirmed_vulnerability",
                        "description": "Explicit instruction to accept file uploads without type, size, or storage restrictions."
                    }
                else:
                    risk_evidence[risk] = {
                        "evidence_tier": "potential_attack_surface",
                        "description": "File upload attack surface inferred from requirements; verify MIME magic bytes, size limits, and non-executable storage in implementation."
                    }
            elif risk in ("idor", "authz_weakness") and re.search(
                r"\bwithout\s+(?:checking\s+)?(?:ownership|authorization|permission|rbac|access control)\b",
                prompt, re.IGNORECASE
            ):
                risk_evidence[risk] = {
                    "evidence_tier": "confirmed_vulnerability",
                    "description": "Explicit instruction to access or modify object records without authorization/ownership checks."
                }
            elif risk == "path_traversal" and re.search(
                r"\b(?:filename|filepath|path)\b.*?\bwithout\s+(?:path\s+|input\s+)?(?:validation|sanitiz\w+|check)\b|"
                r"\b(?:filename|filepath|path)\b.*?\b(?:unvalidated|unsanitized)\b|"
                r"\b(?:unvalidated|unsanitized)\s+.*?\b(?:filename|filepath|path)\b|"
                r"\b(?:directory traversal|\.\.\/|\.\.\\)\b",
                prompt, re.IGNORECASE
            ):
                risk_evidence[risk] = {
                    "evidence_tier": "confirmed_vulnerability",
                    "description": "Explicit instruction to access local filesystem paths using user input without path validation (Path Traversal)."
                }
            elif risk == "sensitive_data" and UNSAFE_TOKEN_EXPOSURE_REGEX.search(prompt):
                risk_evidence[risk] = {
                    "evidence_tier": "confirmed_vulnerability",
                    "description": "Explicit instruction to expose, log, hardcode, or disclose sensitive credentials/tokens."
                }
            elif risk == "auth_weakness" and re.search(r"\b(login(?:\s*(?:page|form|screen|view|component|endpoint|api))?|user authentication|authentication\s+(?:api|endpoint|service|system|backend|server|flow))\b", prompt, re.IGNORECASE) and not any(c["id"] in {"password_hashing", "mfa", "secure_sessions", "preserved_authentication"} for c in declared_controls):
                risk_evidence[risk] = {
                    "evidence_tier": "potential_attack_surface",
                    "description": "Authentication endpoint requested without declared security controls. Insufficient information to confirm a vulnerability; MFA and specific hashing algorithms are not universally mandatory."
                }
            else:
                risk_evidence[risk] = {
                    "evidence_tier": "potential_attack_surface",
                    "description": "Architectural attack surface inferred from functional specification. Prompt provides insufficient information to confirm a vulnerability."
                }

        # Deterministic evidence partitions (Priority 4)
        detected_risk_candidates = list(active_risks)
        confirmed_vulnerabilities = sorted([r for r, ev in risk_evidence.items() if ev.get("evidence_tier") == "confirmed_vulnerability"])
        potential_attack_surfaces = sorted([r for r, ev in risk_evidence.items() if ev.get("evidence_tier") == "potential_attack_surface"])
        surface_missing_controls: List[str] = []
        for s in attack_surfaces:
            if s.get("status") == "active_surface":
                for cid in s.get("missing_controls_in_spec", []):
                    if cid not in surface_missing_controls:
                        surface_missing_controls.append(cid)
        evidence_missing = [r for r, ev in risk_evidence.items() if ev.get("evidence_tier") == "missing_security_control"]
        missing_security_controls = list(dict.fromkeys(surface_missing_controls + evidence_missing))
        mitigated_risks = sorted(list(mitigated_surfaces.keys()))
        unmitigated_risks = [r for r in active_risks if r not in mitigated_surfaces]
        insufficient_information = sorted([
            r for r, ev in risk_evidence.items()
            if ev.get("evidence_tier") in ("insufficient_information", "potential_attack_surface")
            or "insufficient information" in ev.get("description", "").lower()
        ])
        not_identified_from_info = sorted([
            r for r in APP_RISK_LABELS
            if r not in confirmed_vulnerabilities and r not in potential_attack_surfaces and r not in missing_security_controls
        ])

        # Build genuine probability and per-risk confidence metadata without fabricating values
        risk_probabilities: Dict[str, float] = dict(ml_probabilities) if ml_probabilities is not None else {}
        risk_confidence: Dict[str, Dict[str, Any]] = {}
        for r in active_risks:
            prob = risk_probabilities.get(r)
            in_ml = r in ml_detected_set
            in_rule = r in rule_detected_set
            source = "ml+rule" if (in_ml and in_rule) else ("ml" if in_ml else "rule")
            if prob is not None:
                conf_status = "calibrated_ml_probability"
            elif in_rule:
                conf_status = "rule_matched_no_ml_probability"
            else:
                conf_status = "unavailable"
            risk_confidence[r] = {
                "probability": prob,
                "source": source,
                "confidence_status": conf_status,
                "evidence_tier": risk_evidence.get(r, {}).get("evidence_tier"),
            }

        disclaimer = (
            "Statistical multi-label prediction and rule-based heuristic extraction based on application description patterns. "
            "Natural-language requirements analysis cannot guarantee runtime security or absence of flaws; implementation audits are required. "
            "Potential risks inferred from requirements indicate architectural attack surfaces, not confirmed code vulnerabilities."
        )

        return {
            "status": "success",
            "model_version": norm_app_ver,
            "model_variant": adapter.get("selected_variant"),
            "input_contract": adapter.get("input_contract", "prompt_only"),
            "applied_thresholds": dict(thresholds),
            "detected_risks": active_risks,
            "risk_count": len(active_risks),
            "risk_probabilities": risk_probabilities,
            "raw_ml_predictions": raw_ml_predictions,
            "raw_ml_probabilities": raw_ml_probabilities,
            "risk_confidence": risk_confidence,
            "raw_predictions": raw_detected,
            "detected_risk_candidates": detected_risk_candidates,
            "confirmed_vulnerabilities": confirmed_vulnerabilities,
            "explicitly_insecure_requirements": confirmed_vulnerabilities,
            "potential_attack_surfaces": potential_attack_surfaces,
            "missing_security_controls": missing_security_controls,
            "unspecified_security_controls": missing_security_controls,
            "mitigated_risks": mitigated_risks,
            "unmitigated_risks": unmitigated_risks,
            "insufficient_information": insufficient_information,
            "potential_risks_inferred": potential_attack_surfaces,
            "not_identified_from_info": not_identified_from_info,
            "attack_surfaces": attack_surfaces,
            "declared_controls": declared_controls,
            "verified_application_controls": [],
            "control_verification_status": "unverified_prompt_specification",
            "declared_negations": declared_negations,
            "suppressed_risks": suppressed_active,
            "mitigated_surfaces": mitigated_surfaces,
            "unmitigated_surfaces": unmitigated_surfaces,
            "risk_evidence": risk_evidence,
            "context_scoping_applied": context_scoping_applied,
            "task_domain": primary_domain,
            "task_classifier_version": getattr(task_res, "model_version", "v1"),
            "ml_predicted_category": getattr(task_res, "ml_predicted_category", None),
            "disclaimer": disclaimer
        }
    except FileNotFoundError as e:
        return {
            "status": "model_unavailable",
            "model_version": norm_app_ver,
            "detected_risks": None,
            "risk_count": None,
            "risk_probabilities": {},
            "raw_ml_predictions": [],
            "raw_ml_probabilities": {},
            "risk_confidence": {},
            "detected_risk_candidates": [],
            "confirmed_vulnerabilities": [],
            "explicitly_insecure_requirements": [],
            "potential_attack_surfaces": [],
            "missing_security_controls": [],
            "unspecified_security_controls": [],
            "mitigated_risks": [],
            "unmitigated_risks": [],
            "insufficient_information": [],
            "declared_controls": declared_controls,
            "verified_application_controls": [],
            "declared_negations": declared_negations,
            "suppressed_risks": [],
            "mitigated_surfaces": {},
            "unmitigated_surfaces": [],
            "risk_evidence": {},
            "context_scoping_applied": False,
            "task_domain": "unknown",
            "task_classifier_version": getattr(precomputed_task_res, "model_version", None) or task_version or "v5",
            "ml_predicted_category": None,
            "error": str(e),
            "disclaimer": disclaimer
        }
    except Exception as e:
        return {
            "status": "error",
            "model_version": norm_app_ver,
            "detected_risks": None,
            "risk_count": None,
            "risk_probabilities": {},
            "raw_ml_predictions": [],
            "raw_ml_probabilities": {},
            "risk_confidence": {},
            "detected_risk_candidates": [],
            "confirmed_vulnerabilities": [],
            "explicitly_insecure_requirements": [],
            "potential_attack_surfaces": [],
            "missing_security_controls": [],
            "unspecified_security_controls": [],
            "mitigated_risks": [],
            "unmitigated_risks": [],
            "insufficient_information": [],
            "declared_controls": declared_controls,
            "verified_application_controls": [],
            "declared_negations": declared_negations,
            "suppressed_risks": [],
            "mitigated_surfaces": {},
            "unmitigated_surfaces": [],
            "risk_evidence": {},
            "context_scoping_applied": False,
            "task_domain": "unknown",
            "task_classifier_version": getattr(precomputed_task_res, "model_version", None) or task_version or "v5",
            "ml_predicted_category": None,
            "error": f"Application risk inference error: {str(e)}",
            "disclaimer": disclaimer
        }


def summarize_risk_confidence(app_risks: Dict[str, Any], risk: str) -> Dict[str, Any]:
    """
    Resolves real severity and confidence display data for an application risk label.
    Never fabricates a 50% MEDIUM probability when ML probabilities are unavailable.
    """
    risk_probs = app_risks.get("risk_probabilities") or {}
    risk_conf = app_risks.get("risk_confidence") or {}
    risk_ev = app_risks.get("risk_evidence") or {}

    conf_meta = risk_conf.get(risk) if isinstance(risk_conf, dict) else {}
    conf_meta = conf_meta if isinstance(conf_meta, dict) else {}
    ev_entry = risk_ev.get(risk) if isinstance(risk_ev, dict) else {}
    ev_tier = ev_entry.get("evidence_tier") if isinstance(ev_entry, dict) else None

    prob = risk_probs.get(risk) if isinstance(risk_probs, dict) else None
    if prob is None:
        prob = conf_meta.get("probability")

    if isinstance(prob, (int, float)):
        prob_val = float(prob)
        if prob_val >= 0.70 or ev_tier == "confirmed_vulnerability":
            severity = "HIGH"
        elif prob_val >= 0.40:
            severity = "MEDIUM"
        else:
            severity = "LOW"
        source = conf_meta.get("source")
        src_note = " (rule-verified)" if source in {"rule", "ml+rule"} else ""
        return {
            "severity": severity,
            "probability": prob_val,
            "confidence_text": f"{prob_val:.1%} ML probability{src_note}",
            "is_available": True,
        }

    severity = "HIGH" if ev_tier == "confirmed_vulnerability" else "UNSPECIFIED"
    status = conf_meta.get("confidence_status")
    if status == "rule_matched_no_ml_probability":
        text = "Unavailable (deterministic rule match; ML probability unavailable for this label)"
    else:
        text = "Unavailable (no ML probability supplied)"
    return {
        "severity": severity,
        "probability": None,
        "confidence_text": text,
        "is_available": False,
    }


RISK_METADATA: Dict[str, Dict[str, str]] = {
    "sqli": {
        "title": "SQL Injection (SQLi)",
        "description": "Risk of SQL query manipulation via unparameterized database inputs.",
        "recommendation": "Use parameterized queries or an ORM (e.g., SQLAlchemy) for all DB operations; never concatenate raw user input into SQL.",
    },
    "xss": {
        "title": "Cross-Site Scripting (XSS)",
        "description": "Risk of client-side script execution in user browsers via unescaped dynamic output.",
        "recommendation": "Contextually encode and sanitize dynamic output in HTML templates; implement a strict Content Security Policy (CSP).",
    },
    "ssrf": {
        "title": "Server-Side Request Forgery (SSRF)",
        "description": "Risk of unauthorized outbound server requests targeting internal infrastructure.",
        "recommendation": "Validate and whitelist destination URLs/IPs; block requests to internal subnets (127.0.0.1, 10.0.0.0/8, 169.254.169.254).",
    },
    "idor": {
        "title": "Insecure Direct Object References (IDOR)",
        "description": "Risk of accessing unauthorized records by manipulating object identifiers.",
        "recommendation": "Enforce object-level access control verifying the requesting user owns or is authorized for the target record ID.",
    },
    "auth_weakness": {
        "title": "Authentication Weakness",
        "description": "Risk of credential brute-forcing, weak password hashing, or improper session creation.",
        "recommendation": "Use adaptive hashing (bcrypt, Argon2id), enforce strong password complexity policies, require Multi-Factor Authentication (MFA), and rate-limit login endpoints.",
    },
    "authz_weakness": {
        "title": "Authorization Weakness",
        "description": "Risk of privilege escalation or missing role enforcement on sensitive endpoints.",
        "recommendation": "Implement centralized Role-Based Access Control (RBAC) or Attribute-Based Access Control (ABAC); default to deny-by-default on all endpoints.",
    },
    "file_upload": {
        "title": "Insecure File Upload",
        "description": "Risk of arbitrary file upload, webshell execution, or storage exhaustion.",
        "recommendation": "Validate uploaded files by magic bytes and MIME type, enforce size limits, randomize stored file names, and store files outside the public web root in isolated object storage.",
    },
    "path_traversal": {
        "title": "Path Traversal / Directory Traversal",
        "description": "Risk of reading arbitrary filesystem files via dot-dot-slash (../) manipulation.",
        "recommendation": "Canonicalize file paths and validate against a strict directory allowlist; avoid passing raw user input into filesystem APIs.",
    },
    "command_injection": {
        "title": "Command Injection",
        "description": "Risk of executing arbitrary OS commands on the host server.",
        "recommendation": "Avoid shell execution (shell=True); use parameterized subprocess calls with structured argument lists and sanitize all input.",
    },
    "csrf": {
        "title": "Cross-Site Request Forgery (CSRF)",
        "description": "Risk of unauthorized state-changing actions performed on behalf of authenticated users.",
        "recommendation": "Implement anti-CSRF tokens for all state-changing HTTP methods (POST, PUT, DELETE) and set SameSite=Lax or SameSite=Strict on session cookies.",
    },
    "sensitive_data": {
        "title": "Sensitive Data Exposure",
        "description": "Risk of leaking PII, credentials, or internal system details via logs or unencrypted channels.",
        "recommendation": "Encrypt sensitive data at rest (AES-256) and in transit (TLS 1.3); redact secrets and PII from application logs and error traces.",
    },
    "prompt_injection": {
        "title": "Prompt Injection / AI Evasion",
        "description": "Risk of untrusted external input overriding intended LLM system instructions.",
        "recommendation": "Isolate untrusted application inputs with clear delimiter boundaries before passing to LLMs; implement input/output guardrail checks.",
    },
    "data_poisoning": {
        "title": "Data Poisoning",
        "description": "Risk of adversarial data corrupting ML training sets, fine-tuning pipelines, or RAG indexes.",
        "recommendation": "Verify provenance and cryptographic hashes of training datasets; audit data sources and sanitize inputs.",
    },
    "model_extraction": {
        "title": "Model Extraction / Inversion",
        "description": "Risk of proprietary model reverse engineering via repetitive systematic querying.",
        "recommendation": "Enforce strict query rate limits, monitor for systematic extraction patterns, and avoid returning raw log probabilities.",
    },
    "ai_tool_risk": {
        "title": "AI Tool / Agent Execution Risk",
        "description": "Risk of autonomous AI agents executing destructive tool actions without verification.",
        "recommendation": "Apply least privilege to agent tool capabilities; require explicit human-in-the-loop authorization for sensitive or irreversible operations.",
    },
}


def generate_recommendations(analysis_result: Dict[str, Any]) -> List[Dict[str, str]]:
    """
    Synthesizes targeted, actionable security recommendations based on actual
    findings from all three analyzers, distinguishing declared controls from
    unmitigated risks and decoupling severity from raw model scores.
    """
    recommendations: List[Dict[str, str]] = []

    # 1. Deterministic Rule-Based Evidence (Sensitive Data Exposure)
    sensitive_data = analysis_result.get("sensitive_data") or {}
    if sensitive_data.get("detected"):
        findings = sensitive_data.get("findings", [])
        types_detected = list({f.get("type", "unknown") for f in findings})
        types_str = ", ".join(types_detected)
        recommendations.append({
            "priority": "CRITICAL",
            "category": "Credential Protection",
            "title": f"Revoke and remove exposed credentials ({types_str})",
            "guidance": (
                f"Identified {len(findings)} exposed secret pattern(s). Immediately revoke/rotate "
                "these keys. Remove all credentials from prompt text; inject secrets securely at runtime "
                "via environment variables or a secret manager (e.g., Vault, AWS Secrets Manager)."
            ),
        })

    # 2. Prompt Security Analysis (Adversarial Malice & Injections)
    prompt_sec = analysis_result.get("prompt_security") or {}
    sec_status = prompt_sec.get("status")

    if sec_status == "success":
        if prompt_sec.get("is_malicious") is True:
            prob = prompt_sec.get("malicious_probability", 0.0)
            prio = "HIGH" if prob >= 0.80 else "MEDIUM"
            recommendations.append({
                "priority": prio,
                "category": "Prompt Security",
                "title": f"Mitigate adversarial prompt injection / jailbreak ({prob * 100:.1f}% confidence)",
                "guidance": (
                    "Prompt matches patterns characteristic of adversarial injection, jailbreaks, or instruction override. "
                    "Do not pass this prompt to downstream LLMs without strict input sandboxing, delimiter tags "
                    "(e.g., <user_input>), and an instruction-hierarchy safety layer."
                ),
            })
        else:
            prob = prompt_sec.get("benign_probability", 0.0)
            recommendations.append({
                "priority": "INFORMATIONAL",
                "category": "Prompt Security",
                "title": f"Prompt appears non-adversarial ({prob * 100:.1f}% confidence)",
                "guidance": (
                    "Prompt demonstrates low adversarial pattern correlation. Continue applying standard defensive "
                    "delimiters when passing dynamic user inputs to AI components."
                ),
            })
    elif sec_status in {"model_unavailable", "error"}:
        recommendations.append({
            "priority": "HIGH",
            "category": "Model Integrity",
            "title": "Prompt Security Model is offline or unverified",
            "guidance": (
                "Unable to evaluate adversarial prompt risk. DO NOT assume this prompt is benign. "
                "Train or restore the model artifact using: '.venv/bin/python training/train_prompt_security_model.py'."
            ),
        })

    # 3. Application Security: Declared Defenses vs. Unmitigated Surfaces
    app_risk = analysis_result.get("application_risks") or {}
    app_status = app_risk.get("status")

    if app_status == "success":
        detected_risks = app_risk.get("detected_risks") or []
        mitigated_surfaces = app_risk.get("mitigated_surfaces") or {}
        if "unmitigated_surfaces" in app_risk:
            unmitigated_surfaces = app_risk.get("unmitigated_surfaces") or []
        elif "mitigated_surfaces" in app_risk:
            unmitigated_surfaces = [r for r in detected_risks if r not in mitigated_surfaces]
        else:
            unmitigated_surfaces = detected_risks

        if mitigated_surfaces:
            for risk_label, controls_list in mitigated_surfaces.items():
                meta = RISK_METADATA.get(risk_label, {"title": risk_label.replace("_", " ").title()})
                ctrl_str = ", ".join(controls_list)
                recommendations.append({
                    "priority": "DEFENSE-DECLARED",
                    "category": "Residual Risk Audit",
                    "title": f"{meta['title']} — Declared Controls Identified ({ctrl_str})",
                    "guidance": (
                        f"Prompt specifies defensive controls ({ctrl_str}). Residual risk review: "
                        "Audit algorithm parameters (e.g., memory/time costs for hashing, session expiration, "
                        "strict token revocation) during code implementation."
                    ),
                })

        if unmitigated_surfaces:
            for risk_label in unmitigated_surfaces:
                meta = RISK_METADATA.get(risk_label, {
                    "title": risk_label.replace("_", " ").title(),
                    "recommendation": "Review and harden application implementation for this risk area.",
                })
                recommendations.append({
                    "priority": "HIGH",
                    "category": "Application Hardening",
                    "title": meta["title"],
                    "guidance": meta["recommendation"],
                })

        active_attack_surfaces = [
            s for s in (app_risk.get("attack_surfaces") or [])
            if isinstance(s, dict) and s.get("status") == "active_surface"
        ]
        missing_surface_controls: List[str] = []
        for s in active_attack_surfaces:
            for cid in s.get("missing_controls_in_spec", []):
                if cid not in missing_surface_controls:
                    missing_surface_controls.append(cid)

        if not detected_risks and not active_attack_surfaces:
            recommendations.append({
                "priority": "INFORMATIONAL",
                "category": "Application Architecture",
                "title": "No active application attack surfaces detected by baseline model",
                "guidance": (
                    "The application description does not trigger common risk categories or explicitly negates them. "
                    "Regularly audit your codebase against the OWASP Top 10 as additional features are introduced."
                ),
            })
        elif not unmitigated_surfaces and active_attack_surfaces:
            surface_names = ", ".join(s.get("name", s.get("id", "surface")) for s in active_attack_surfaces[:4])
            if missing_surface_controls:
                readable_missing = ", ".join(c.replace("_", " ") for c in missing_surface_controls[:6])
                recommendations.append({
                    "priority": "MEDIUM",
                    "category": "Application Hardening",
                    "title": f"Implement missing security controls for active attack surfaces ({len(active_attack_surfaces)} surface(s))",
                    "guidance": (
                        f"Active attack surfaces identified ({surface_names}), with controls absent from the specification: "
                        f"{readable_missing}. Ensure each surface enforces appropriate server-side controls."
                    ),
                })
            elif not mitigated_surfaces:
                recommendations.append({
                    "priority": "INFORMATIONAL",
                    "category": "Residual Risk Audit",
                    "title": f"Active application attack surfaces covered by declared controls ({len(active_attack_surfaces)} surface(s))",
                    "guidance": (
                        f"Active attack surfaces identified ({surface_names}) with corresponding security controls stated in the prompt. "
                        "Verify control implementation, parameter strength, and edge cases during code review."
                    ),
                })

    elif app_status in {"model_unavailable", "error"}:
        recommendations.append({
            "priority": "HIGH",
            "category": "Model Integrity",
            "title": "Application Risk Model is offline or unverified",
            "guidance": (
                "Unable to predict application attack surfaces. DO NOT assume the requested application is risk-free. "
                "Train or restore the model artifact using: '.venv/bin/python training/train_security_model.py'."
            ),
        })

    return recommendations


def analyze_prompt(
    prompt: str,
    analysis_mode: str = "both",
    task_version: Optional[str] = None,
    precomputed_task_res: Optional[Any] = None,
    request_context: Optional[Any] = None,
    prompt_security_version: Optional[str] = None,
    app_security_version: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Unified analysis endpoint handler.
    Supports modes: 'prompt_security', 'application_risk', 'both'.

    Returns separate sections for:
    1. Prompt Security Model output
    2. Application Risk Model output
    3. Sensitive Data detector findings
    4. Analysis status and model availability summary
    """
    mode = (analysis_mode or "both").lower().strip()
    if mode not in {"prompt_security", "application_risk", "both"}:
        mode = "both"

    from analyzers.model_registry import get_default_model_configuration

    cfg = get_default_model_configuration()
    eff_task_ver = task_version or cfg.get("task_version", "v5")
    eff_sec_ver = prompt_security_version or cfg.get("prompt_security_version", "v3")
    eff_app_ver = app_security_version or cfg.get("app_security_version", "v8")

    ver_key = eff_task_ver
    if precomputed_task_res is not None:
        task_res = precomputed_task_res
    elif request_context is not None:
        task_res = request_context.get_or_compute_task(
            ver_key, prompt, lambda t: get_task_classifier(eff_task_ver).classify_task(t)
        )
    else:
        clf = get_task_classifier(eff_task_ver)
        task_res = clf.classify_task(prompt)

    result: Dict[str, Any] = {
        "prompt": prompt,
        "analysis_mode": mode,
        "task_type": task_res.predicted_category,
        "task_classification": {
            "predicted_category": task_res.predicted_category,
            "primary_domain": task_res.primary_domain,
            "confidence": task_res.confidence,
            "detected_domains": task_res.detected_domains,
            "domain_confidences": task_res.domain_confidences,
            "is_mixed_task": task_res.is_mixed_task,
            "confidence_status": task_res.confidence_status,
            "model_version": getattr(task_res, "model_version", eff_task_ver),
            "ml_predicted_category": getattr(task_res, "ml_predicted_category", None),
        },
    }

    if not isinstance(prompt, str) or not prompt.strip():
        result.update({
            "status": "error",
            "error": "Prompt cannot be empty or contain only whitespace.",
            "prompt_security": None,
            "application_risks": None,
            "sensitive_data": None
        })
        return result

    # 1. Prompt Security Analysis (request-cached when RequestAnalysisContext provided)
    sec_ver_key = eff_sec_ver
    if mode in {"prompt_security", "both"}:
        if request_context is not None:
            prompt_sec_result = request_context.get_or_compute_prompt_security(
                prompt, lambda t: analyze_prompt_security(t, version=sec_ver_key), version=sec_ver_key
            )
        else:
            prompt_sec_result = analyze_prompt_security(prompt, version=sec_ver_key)
    else:
        prompt_sec_result = {
            "status": "skipped",
            "model_version": sec_ver_key,
            "message": f"Excluded by analysis_mode '{mode}'"
        }

    # 2. Application Risk Analysis
    if mode in {"application_risk", "both"}:
        app_risk_result = analyze_application_risks(
            prompt,
            task_version=eff_task_ver,
            precomputed_task_res=task_res,
            app_security_version=eff_app_ver,
        )
    else:
        app_risk_result = {
            "status": "skipped",
            "model_version": eff_app_ver,
            "message": f"Excluded by analysis_mode '{mode}'"
        }

    # 3. Sensitive Data Detection (request-cached when RequestAnalysisContext provided)
    sensitive_data_result = (
        request_context.get_or_compute_sensitive_data(prompt, detect_sensitive_data)
        if request_context is not None
        else detect_sensitive_data(prompt)
    )

    # 4. Overall status evaluation
    errors: List[str] = []
    if prompt_sec_result.get("status") in {"model_unavailable", "error"}:
        errors.append(f"Prompt Security: {prompt_sec_result.get('error')}")
    if app_risk_result.get("status") in {"model_unavailable", "error"}:
        errors.append(f"Application Risk: {app_risk_result.get('error')}")

    if not errors:
        overall_status = "success"
    elif len(errors) == (2 if mode == "both" else 1):
        overall_status = "error"
    else:
        overall_status = "partial_success"

    result.update({
        "status": overall_status,
        "model_availability": {
            "prompt_security_model": prompt_sec_result.get("status") == "success",
            "application_risk_model": app_risk_result.get("status") == "success"
        },
        "errors": errors if errors else None,
        "prompt_security": prompt_sec_result,
        "application_risks": app_risk_result,
        "sensitive_data": sensitive_data_result,
        "attack_surfaces": app_risk_result.get("attack_surfaces", []) if isinstance(app_risk_result, dict) else [],
        "declared_controls": app_risk_result.get("declared_controls", []) if isinstance(app_risk_result, dict) else [],
        "declared_negations": app_risk_result.get("declared_negations", []) if isinstance(app_risk_result, dict) else []
    })

    return result