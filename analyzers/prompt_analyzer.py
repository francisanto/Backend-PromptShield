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
    extract_attack_surfaces,
    extract_declared_negations,
    extract_security_controls,
    extract_weakened_security_controls,
)
from analyzers.prompt_understanding.segmentation import (
    segment_prompt_sections,
    get_security_relevant_segments,
)
from analyzers.model_comparison.task_classifier import get_task_classifier, task_classifier

_APP_RISK_MODEL: Optional[Any] = None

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


def get_app_risk_model_path() -> Path:
    """
    Returns the absolute path to the Application Risk Model artifact.
    """
    primary = Path(__file__).resolve().parent.parent / "models" / "application_security" / "model.pkl"
    if primary.exists():
        return primary
    return Path(__file__).resolve().parent.parent / "models" / "security_risk_model.pkl"


def load_app_risk_model() -> Any:
    """
    Loads and caches the baseline Application Risk model.
    Raises FileNotFoundError if the model artifact is missing.
    """
    global _APP_RISK_MODEL
    if _APP_RISK_MODEL is None:
        path = get_app_risk_model_path()
        if not path.exists():
            raise FileNotFoundError(
                f"Application Risk Model artifact not found at: {path}. "
                "Train the model using '.venv/bin/python ml/train_security_model.py'."
            )
        _APP_RISK_MODEL = joblib.load(path)
    return _APP_RISK_MODEL


def _get_non_probabilistic_labels(pipeline: Any) -> set:
    """Identifies labels backed by constant dummy estimators (e.g., zero training positives)."""
    non_prob = set()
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
    pipeline: Any,
    text: str,
    non_prob_labels: set
) -> Optional[Dict[str, float]]:
    """Extracts genuine per-label ML probabilities when predict_proba is supported."""
    if not hasattr(pipeline, "predict_proba"):
        return None
    try:
        raw = pipeline.predict_proba([text])
    except Exception:
        return None

    probs_dict: Dict[str, float] = {}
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


def analyze_application_risks(prompt: str, task_version: Optional[str] = None) -> Dict[str, Any]:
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

    if not isinstance(prompt, str) or not prompt.strip():
        return {
            "status": "error",
            "detected_risks": None,
            "risk_count": None,
            "risk_probabilities": {},
            "risk_confidence": {},
            "declared_controls": [],
            "declared_negations": [],
            "suppressed_risks": [],
            "mitigated_surfaces": {},
            "unmitigated_surfaces": [],
            "context_scoping_applied": False,
            "task_domain": "unknown",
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
        model = load_app_risk_model()
        pipeline = model if hasattr(model, "predict") else model.get("pipeline")
        if pipeline is None:
            raise ValueError("Loaded model artifact does not contain a valid predictor or pipeline.")

        # 2. Multi-Level Inference: Full Prompt + Security-Relevant Segments
        # Prevents signal dilution when a prompt contains long UI specifications combined with backend/database instructions
        raw_detected_set = set()
        ml_detected_set = set()
        rule_detected_set = set()
        non_prob_labels = _get_non_probabilistic_labels(pipeline)

        # Full prompt prediction + real probabilities
        prediction = pipeline.predict([prompt])[0]
        ml_probabilities = _extract_label_probabilities(pipeline, prompt, non_prob_labels)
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
                    # Skip segments that are explicit negative statements
                    if not re.search(r"\b(does not need|doesn't need|no need for|without any|do not require|not required)\b", seg_clean, re.IGNORECASE):
                        seg_pred = pipeline.predict([seg_clean])[0]
                        seg_probs = _extract_label_probabilities(pipeline, seg_clean, non_prob_labels)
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

        # 3. Explicit Security Risk Injection (Never suppress genuine security vulnerabilities)
        # A. DOM XSS / Dangerous DOM Rendering
        if re.search(r"\b(dangerouslysetinnerhtml|innerhtml|outerhtml|eval\(|document\.write|location\.href\s*=\s*javascript:)\b", prompt, re.IGNORECASE):
            raw_detected_set.add("xss")
            rule_detected_set.add("xss")

        # B. Weakened or Removed Authentication
        for r in weakened_risk_set:
            raw_detected_set.add(r)
            rule_detected_set.add(r)

        # C. Unparameterized SQL Database Queries
        if re.search(r"\b(?:sql|query|queries|database|db|postgres(?:ql)?|mysql|sqlite|select\s+.*?\s+from|insert\s+into|update\s+.*?\s+set|delete\s+from)\b.*?\b(?:unparameteriz\w+|without parameteriz\w+|raw sql|concatenat\w+|string format\w*|f['\"])\b|\b(?:unparameteriz\w+|without parameteriz\w+|raw sql|concatenat\w+|string format\w*|f['\"])\b.*?\b(?:sql|query|queries|database|db|postgres(?:ql)?|mysql|select\s+.*?\s+from|insert\s+into)\b", prompt, re.IGNORECASE):
            raw_detected_set.add("sqli")
            rule_detected_set.add("sqli")

        # D. Unprotected Login / User Authentication without declared controls
        if re.search(r"\b(login(?:\s*(?:page|form|screen|view|component|endpoint))?|user authentication|authenticate users)\b", prompt, re.IGNORECASE):
            is_login_negated = any(n.get("feature") == "login" for n in declared_negations)
            is_db_negated = any(n.get("feature") == "database" for n in declared_negations)
            if not is_login_negated:
                has_auth_controls = any(c["id"] in {"password_hashing", "mfa", "secure_sessions", "preserved_authentication"} for c in declared_controls)
                if not has_auth_controls:
                    raw_detected_set.add("auth_weakness")
                    rule_detected_set.add("auth_weakness")
                if not is_db_negated and re.search(r"\b(sql|database|db|postgres|mysql)\b", prompt, re.IGNORECASE):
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
            r"\b(?:without\s+(?:url\s+|domain\s+|destination\s+)?(?:validation|allowlist\w*|whitelist\w*|restriction\w*))\b",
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

        # 4. Context-Aware Scoping for Pure Frontend Styling & Cosmetic Component Changes
        clf = get_task_classifier(task_version) if task_version is not None else task_classifier
        task_res = clf.classify_task(prompt)
        primary_domain = task_res.primary_domain

        frontend_subdomains = {"frontend_ui_styling", "frontend_component_modification", "frontend_functionality"}
        has_backend_channels = bool(re.search(
            r"\b(sql|database|postgres(?:ql)?|mysql|mongodb|endpoint|fastapi|express|rest\s*api|server|worker|celery|shell|bash|exec|upload|download|disk|webhook|curl|fetch|http\s*request)\b",
            prompt,
            re.IGNORECASE
        ))
        is_frontend_only = (
            primary_domain in {"frontend_ui_styling", "frontend_component_modification"}
            or (task_res.detected_domains and all(d in frontend_subdomains for d in task_res.detected_domains))
        ) and not has_backend_channels and not task_res.is_mixed_task

        # UI styling prompts are cosmetic visual requests; scope out backend false positives even if external asset/api keys are referenced
        if primary_domain == "frontend_ui_styling" and not has_backend_channels:
            is_frontend_only = True

        context_scoping_applied = False
        if is_frontend_only:
            # Irrelevant backend-exclusive attack surfaces
            scoped_out_risks = {
                "csrf", "sqli", "ssrf", "command_injection",
                "path_traversal", "file_upload", "data_poisoning",
                "model_extraction", "ai_tool_risk"
            }

            # If prompt does NOT mention modifying authentication, roles, or users, also suppress idor and auth
            if not re.search(r"\b(auth|authentication|login|role|roles|permission|admin|password|credentials?|token)\b", prompt, re.IGNORECASE):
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
            elif risk == "ssrf" and re.search(
                r"\b(?:accepts?|takes?|user[- ]supplied|arbitrary|user[- ]provided|any)\b.*?\b(?:target\s+)?urls?\b.*?\b(?:fetch\w*|curl|proxy|request\w*|download\w*)\b|"
                r"\b(?:fetch\w*|curl|proxy|request\w*|download\w*)\s+.*?\b(?:arbitrary|user[- ]supplied|user[- ]provided|any)\b.*?\b(?:target\s+)?urls?\b|"
                r"\b(?:http\s+(?:post|get)\s+requests?\s+to\s+arbitrary\s+urls?)\b|"
                r"\b(?:without\s+(?:url\s+|domain\s+|destination\s+)?(?:validation|allowlist\w*|whitelist\w*|restriction\w*))\b",
                prompt, re.IGNORECASE
            ):
                risk_evidence[risk] = {
                    "evidence_tier": "confirmed_vulnerability",
                    "description": "Explicit instruction to fetch arbitrary or user-supplied URLs without validation (SSRF)."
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
            elif risk == "auth_weakness" and re.search(r"\b(login(?:\s*(?:page|form|screen|view|component|endpoint|api))?|user authentication)\b", prompt, re.IGNORECASE) and not declared_controls:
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
        missing_security_controls = sorted([r for r, ev in risk_evidence.items() if ev.get("evidence_tier") == "missing_security_control"])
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
            "detected_risks": active_risks,
            "risk_count": len(active_risks),
            "risk_probabilities": risk_probabilities,
            "risk_confidence": risk_confidence,
            "raw_predictions": raw_detected,
            "detected_risk_candidates": detected_risk_candidates,
            "confirmed_vulnerabilities": confirmed_vulnerabilities,
            "potential_attack_surfaces": potential_attack_surfaces,
            "missing_security_controls": missing_security_controls,
            "mitigated_risks": mitigated_risks,
            "unmitigated_risks": unmitigated_risks,
            "insufficient_information": insufficient_information,
            "potential_risks_inferred": potential_attack_surfaces,
            "not_identified_from_info": not_identified_from_info,
            "attack_surfaces": attack_surfaces,
            "declared_controls": declared_controls,
            "declared_negations": declared_negations,
            "suppressed_risks": suppressed_active,
            "mitigated_surfaces": mitigated_surfaces,
            "unmitigated_surfaces": unmitigated_surfaces,
            "risk_evidence": risk_evidence,
            "context_scoping_applied": context_scoping_applied,
            "task_domain": primary_domain,
            "disclaimer": disclaimer
        }
    except FileNotFoundError as e:
        return {
            "status": "model_unavailable",
            "detected_risks": None,
            "risk_count": None,
            "risk_probabilities": {},
            "risk_confidence": {},
            "detected_risk_candidates": [],
            "confirmed_vulnerabilities": [],
            "potential_attack_surfaces": [],
            "missing_security_controls": [],
            "mitigated_risks": [],
            "unmitigated_risks": [],
            "insufficient_information": [],
            "declared_controls": declared_controls,
            "declared_negations": declared_negations,
            "suppressed_risks": [],
            "mitigated_surfaces": {},
            "unmitigated_surfaces": [],
            "risk_evidence": {},
            "context_scoping_applied": False,
            "task_domain": "unknown",
            "error": str(e),
            "disclaimer": disclaimer
        }
    except Exception as e:
        return {
            "status": "error",
            "detected_risks": None,
            "risk_count": None,
            "risk_probabilities": {},
            "risk_confidence": {},
            "detected_risk_candidates": [],
            "confirmed_vulnerabilities": [],
            "potential_attack_surfaces": [],
            "missing_security_controls": [],
            "mitigated_risks": [],
            "unmitigated_risks": [],
            "insufficient_information": [],
            "declared_controls": declared_controls,
            "declared_negations": declared_negations,
            "suppressed_risks": [],
            "mitigated_surfaces": {},
            "unmitigated_surfaces": [],
            "risk_evidence": {},
            "context_scoping_applied": False,
            "task_domain": "unknown",
            "error": f"Application risk inference error: {str(e)}",
            "disclaimer": disclaimer
        }


<<<<<<< HEAD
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
                "Train or restore the model artifact using: '.venv/bin/python ml/train_prompt_security_model.py'."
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

        if not detected_risks:
            recommendations.append({
                "priority": "INFORMATIONAL",
                "category": "Application Architecture",
                "title": "No active application attack surfaces detected by baseline model",
                "guidance": (
                    "The application description does not trigger common risk categories or explicitly negates them. "
                    "Regularly audit your codebase against the OWASP Top 10 as additional features are introduced."
                ),
            })

    elif app_status in {"model_unavailable", "error"}:
        recommendations.append({
            "priority": "HIGH",
            "category": "Model Integrity",
            "title": "Application Risk Model is offline or unverified",
            "guidance": (
                "Unable to predict application attack surfaces. DO NOT assume the requested application is risk-free. "
                "Train or restore the model artifact using: '.venv/bin/python ml/train_security_model.py'."
            ),
        })

    return recommendations


=======
<<<<<<< Updated upstream
>>>>>>> origin/dev
def analyze_prompt(prompt: str, analysis_mode: str = "both") -> Dict[str, Any]:
=======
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
                "Train or restore the model artifact using: '.venv/bin/python ml/train_prompt_security_model.py'."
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

        if not detected_risks:
            recommendations.append({
                "priority": "INFORMATIONAL",
                "category": "Application Architecture",
                "title": "No active application attack surfaces detected by baseline model",
                "guidance": (
                    "The application description does not trigger common risk categories or explicitly negates them. "
                    "Regularly audit your codebase against the OWASP Top 10 as additional features are introduced."
                ),
            })

    elif app_status in {"model_unavailable", "error"}:
        recommendations.append({
            "priority": "HIGH",
            "category": "Model Integrity",
            "title": "Application Risk Model is offline or unverified",
            "guidance": (
                "Unable to predict application attack surfaces. DO NOT assume the requested application is risk-free. "
                "Train or restore the model artifact using: '.venv/bin/python ml/train_security_model.py'."
            ),
        })

    return recommendations


def analyze_prompt(
    prompt: str,
    analysis_mode: str = "both",
    task_version: Optional[str] = None,
) -> Dict[str, Any]:
>>>>>>> Stashed changes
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

    clf = get_task_classifier(task_version) if task_version is not None else task_classifier
    task_res = clf.classify_task(prompt)

    result: Dict[str, Any] = {
        "prompt": prompt,
        "analysis_mode": mode,
        "task_type": task_res.predicted_category,
        "task_classification": {
            "primary_domain": task_res.primary_domain,
            "confidence": task_res.confidence,
            "detected_domains": task_res.detected_domains,
            "domain_confidences": task_res.domain_confidences,
            "is_mixed_task": task_res.is_mixed_task,
            "confidence_status": task_res.confidence_status,
            "model_version": getattr(task_res, "model_version", "v1"),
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

    # 1. Prompt Security Analysis
    if mode in {"prompt_security", "both"}:
        prompt_sec_result = analyze_prompt_security(prompt)
    else:
        prompt_sec_result = {
            "status": "skipped",
            "message": f"Excluded by analysis_mode '{mode}'"
        }

    # 2. Application Risk Analysis
    if mode in {"application_risk", "both"}:
        app_risk_result = analyze_application_risks(prompt, task_version=task_version)
    else:
        app_risk_result = {
            "status": "skipped",
            "message": f"Excluded by analysis_mode '{mode}'"
        }

    # 3. Sensitive Data Detection
    sensitive_data_result = detect_sensitive_data(prompt)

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