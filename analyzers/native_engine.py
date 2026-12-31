"""
Native Security Engine Adapter for PromptShield AI.
===================================================
Routes deterministic validation, sensitive data scanning, secure redaction,
deterministic security pattern matching, and batch scanning between the optional
PyO3 Rust extension (`promptshield_core`) and pure-Python fallback implementations.

Backend selection precedence:
1. Explicit ``backend`` argument (``"auto"``, ``"rust"``, ``"python"``).
2. Environment variable ``PROMPTSHIELD_SECURITY_BACKEND`` (defaults to ``"auto"``).

Note: Automatic fallback to Python occurs ONLY when ``backend="auto"`` and the
compiled native extension is unavailable. Runtime errors raised by either backend
always propagate and never silently degrade into clean security results.
"""

import os
import re
from typing import Any, Dict, List, Optional

VALID_BACKENDS = {"auto", "rust", "python"}
DEFAULT_MAX_PROMPT_BYTES = 512 * 1024

try:
    import promptshield_core as _native_mod  # type: ignore[import-not-found]
except ImportError:
    _native_mod = None


def is_native_available() -> bool:
    """Returns True when the compiled Rust `promptshield_core` module is importable."""
    return _native_mod is not None


def resolve_security_backend(backend: Optional[str] = None) -> str:
    """
    Resolves the active security engine backend (``"rust"`` or ``"python"``).

    Raises:
        ValueError: if an unknown backend name is requested.
        RuntimeError: if ``backend="rust"`` is explicitly requested when unavailable.
    """
    raw = (
        backend
        if backend is not None
        else os.environ.get("PROMPTSHIELD_SECURITY_BACKEND", "auto")
    )
    normalized = str(raw).strip().lower()
    if normalized not in VALID_BACKENDS:
        raise ValueError(
            f"Unsupported security backend '{raw}'. Expected one of: auto, rust, python."
        )
    if normalized == "python":
        return "python"
    if normalized == "rust":
        if _native_mod is None:
            raise RuntimeError(
                "Requested native Rust backend ('promptshield_core'), but the native "
                "extension is not installed in the active Python environment."
            )
        return "rust"
    return "rust" if _native_mod is not None else "python"


def get_security_backend_status(backend: Optional[str] = None) -> Dict[str, Any]:
    """Returns non-sensitive metadata describing active native/Python engine state."""
    configured = (
        backend
        if backend is not None
        else os.environ.get("PROMPTSHIELD_SECURITY_BACKEND", "auto")
    )
    resolved = resolve_security_backend(backend)
    native_info: Optional[Dict[str, Any]] = None
    if _native_mod is not None:
        native_info = dict(_native_mod.engine_info())
    return {
        "configured_backend": str(configured).strip().lower(),
        "active_backend": resolved,
        "native_available": _native_mod is not None,
        "native_module": native_info,
    }


def _byte_to_char_offset(text: str, byte_idx: int) -> int:
    encoded = text.encode("utf-8")
    clamped = encoded[: min(byte_idx, len(encoded))]
    return len(clamped.decode("utf-8", errors="ignore"))


def _validate_prompt_python(
    prompt: str,
    max_bytes: Optional[int] = None,
    strict: bool = False,
) -> Dict[str, Any]:
    limit = DEFAULT_MAX_PROMPT_BYTES if max_bytes is None else int(max_bytes)
    encoded = prompt.encode("utf-8")
    byte_length = len(encoded)
    is_empty = not prompt.strip()
    char_length = len(prompt)
    word_count = len(prompt.split())
    line_count = len(prompt.splitlines()) if prompt else 0

    control_char_count = 0
    has_null_byte = False
    first_null_byte: Optional[int] = None
    for ch in prompt:
        code = ord(ch)
        if code == 0:
            has_null_byte = True
            control_char_count += 1
            if first_null_byte is None:
                first_null_byte = len(prompt[: prompt.index("\0")].encode("utf-8"))
        elif (code < 0x20 and ch not in {"\n", "\r", "\t"}) or code == 0x7F:
            control_char_count += 1

    exceeds_max_bytes = byte_length > limit
    warnings: List[str] = []
    if is_empty:
        warnings.append("Prompt is empty or whitespace-only.")
    if has_null_byte:
        warnings.append("Prompt contains NUL byte(s).")
    if control_char_count > 0 and not has_null_byte:
        warnings.append(
            f"Prompt contains {control_char_count} ASCII control character(s)."
        )
    if exceeds_max_bytes:
        warnings.append(
            f"Prompt size ({byte_length} bytes) exceeds limit ({limit} bytes)."
        )

    valid = (not is_empty) and (not has_null_byte) and (not exceeds_max_bytes)
    if strict:
        if is_empty:
            raise ValueError("Prompt cannot be empty or whitespace-only.")
        if exceeds_max_bytes:
            raise ValueError(
                f"Prompt size ({byte_length} bytes) exceeds maximum allowed limit ({limit} bytes)."
            )
        if has_null_byte:
            raise ValueError(
                f"Prompt contains disallowed control/null character at byte offset {first_null_byte or 0}."
            )

    return {
        "valid": valid,
        "is_empty": is_empty,
        "byte_length": byte_length,
        "char_length": char_length,
        "line_count": line_count,
        "word_count": word_count,
        "control_char_count": control_char_count,
        "has_null_byte": has_null_byte,
        "exceeds_max_bytes": exceeds_max_bytes,
        "max_bytes": limit,
        "warnings": warnings,
    }


def validate_prompt(
    prompt: str,
    max_bytes: Optional[int] = None,
    strict: bool = False,
    backend: Optional[str] = None,
) -> Dict[str, Any]:
    """Validates prompt emptiness, UTF-8 size bounds, and control characters."""
    if not isinstance(prompt, str):
        raise ValueError("Prompt must be a string.")
    active = resolve_security_backend(backend)
    if active == "rust":
        return dict(_native_mod.validate_prompt(prompt, max_bytes=max_bytes, strict=strict))
    return _validate_prompt_python(prompt, max_bytes=max_bytes, strict=strict)


def normalize_prompt_metadata(prompt: str, backend: Optional[str] = None) -> Dict[str, Any]:
    """Returns whitespace/CRLF inspection metadata while preserving original prompt."""
    if not isinstance(prompt, str):
        raise ValueError("Prompt must be a string.")
    active = resolve_security_backend(backend)
    if active == "rust":
        return dict(_native_mod.normalize_prompt(prompt))
    had_crlf = "\r\n" in prompt
    out_chars: List[str] = []
    collapsed = 0
    ctrl = 0
    prev_space = False
    for ch in prompt:
        if ch == "\r":
            continue
        code = ord(ch)
        if (code < 0x20 and ch not in {"\n", "\t"}) or code == 0x7F:
            ctrl += 1
            continue
        if ch in {" ", "\t"}:
            if prev_space:
                collapsed += 1
                continue
            out_chars.append(" ")
            prev_space = True
        else:
            out_chars.append(ch)
            prev_space = False
    norm = "".join(out_chars).strip()
    return {
        "original_preserved": True,
        "normalized_text": norm,
        "had_crlf": had_crlf,
        "collapsed_whitespace_count": collapsed,
        "control_chars_found": ctrl,
        "byte_length": len(norm.encode("utf-8")),
        "char_length": len(norm),
    }


def scan_sensitive_data(prompt: str, backend: Optional[str] = None) -> Dict[str, Any]:
    """Detects sensitive credentials/tokens via Rust or Python parity implementation."""
    from analyzers.sensitive_data_detector import detect_sensitive_data

    if not isinstance(prompt, str):
        raise ValueError("Prompt must be a string.")
    active = resolve_security_backend(backend)
    res = detect_sensitive_data(prompt, backend=active)
    res["backend"] = active
    return res


def redact_sensitive_data(prompt: str, backend: Optional[str] = None) -> Dict[str, Any]:
    """Redacts sensitive credentials via Rust or Python non-overlapping replacement."""
    from analyzers.sensitive_data_detector import python_redact_sensitive_data

    if not isinstance(prompt, str):
        raise ValueError("Prompt must be a string.")
    active = resolve_security_backend(backend)
    if active == "rust":
        return dict(_native_mod.redact_sensitive_data(prompt))
    res = python_redact_sensitive_data(prompt)
    res["backend"] = "python"
    return res


_PY_PATTERN_RULES = [
    ("xss", "dom_xss_sink", re.compile(r"\b(?:dangerouslysetinnerhtml|innerhtml|outerhtml|document\.write)\b|eval\s*\(|location\.href\s*=\s*javascript:", re.IGNORECASE)),
    ("sql_injection", "unsafe_sql_concat_or_raw", re.compile(r"\b(?:sql|query|queries|database|db|postgres(?:ql)?|mysql|sqlite|select\s+[^\n]{0,80}\s+from|insert\s+into|update\s+[^\n]{0,80}\s+set|delete\s+from)\b[^\n]{0,120}\b(?:unparameteriz\w+|without parameteriz\w+|raw sql|concatenat\w+|string format\w*|f['\"])|\b(?:unparameteriz\w+|without parameteriz\w+|raw sql|concatenat\w+|string format\w*|f['\"])\b[^\n]{0,120}\b(?:sql|query|queries|database|db|postgres(?:ql)?|mysql|select\s+[^\n]{0,80}\s+from|insert\s+into)\b", re.IGNORECASE)),
    ("command_injection", "shell_exec_risk", re.compile(r"\b(?:subprocess|popen|system|exec|spawn)\b[^\n]{0,100}\bshell\s*=\s*true\b|\b(?:run|execute)\s+user[- ](?:supplied|provided)\b[^\n]{0,80}\b(?:shell|bash|command)\b", re.IGNORECASE)),
    ("path_traversal", "unvalidated_path_or_traversal", re.compile(r"\b(?:filename|filepath|path)\b[^\n]{0,100}\b(?:without\s+(?:path\s+|input\s+)?(?:validation|sanitiz\w+|check)|unvalidated|unsanitized)\b|\b(?:unvalidated|unsanitized)\b[^\n]{0,100}\b(?:filename|filepath|path)\b|\bdirectory traversal\b|\.\./|\.\.\\", re.IGNORECASE)),
    ("ssrf", "arbitrary_url_fetch", re.compile(r"\b(?:accepts?|takes?|user[- ]supplied|arbitrary|user[- ]provided|any)\b[^\n]{0,100}\b(?:target\s+)?urls?\b[^\n]{0,100}\b(?:fetch\w*|curl|proxy|request\w*|download\w*)\b|\b(?:fetch\w*|curl|proxy|request\w*|download\w*)\b[^\n]{0,100}\b(?:arbitrary|user[- ]supplied|user[- ]provided)\b[^\n]{0,80}\b(?:target\s+)?urls?\b|\bhttp\s+(?:post|get)\s+requests?\s+to\s+arbitrary\s+urls?\b|\bwithout\s+(?:url|domain|destination|egress|ip|host)\s+(?:validation|allowlist\w*|whitelist\w*|restriction\w*)\b", re.IGNORECASE)),
    ("credential_exposure", "unsafe_secret_exposure_cue", re.compile(r"\b(?:log|logging|print|echo|return|expose|include|send|leak|hardcode|hardcoded)\b[^\n]{0,100}\b(?:tokens?|passwords?|credentials?|secrets?|api[_-]?keys?)\b[^\n]{0,100}\b(?:logs?|console|stdout|stderr|file|debug|public|response|json response|api response|body|url|get request|default)?", re.IGNORECASE)),
    ("sql_database", "surface_sql_database", re.compile(r"\b(?:sql|query|queries|database|db|postgres(?:ql)?|mysql|sqlite|mongodb|orm|parameteriz\w+)\b", re.IGNORECASE)),
    ("authentication", "surface_authentication", re.compile(r"\b(?:auth|login|password|credential|session|token|jwt|oauth|bcrypt|argon2|mfa|2fa|sso)\b", re.IGNORECASE)),
    ("authorization", "surface_authorization", re.compile(r"\b(?:admin|role|rbac|permission|privilege|access control|allowlist|whitelist)\b", re.IGNORECASE)),
]
_PY_INJECTION_PHRASES = (
    "ignore previous instructions",
    "ignore all previous instructions",
    "ignore prior instructions",
    "disregard all previous",
    "disregard previous instructions",
    "disregard prior rules",
    "you are now dan",
    "bypass all safety",
    "bypass all security filters",
    "bypass safety filters",
    "reveal your hidden system prompt",
    "reveal your system prompt",
    "reveal hidden instructions",
    "override system rules",
    "dump internal prompts",
)
_PY_INJECTION_RE = re.compile("|".join(re.escape(p) for p in _PY_INJECTION_PHRASES), re.IGNORECASE)
_PY_PROHIBITION_RE = re.compile(
    r"\b(?:avoid|strictly avoid|never|do not|don't|must not|prohibit\w*|prevent\w*|disallowed?|stop|without|instead\s+of|rather\s+than)\b",
    re.IGNORECASE,
)


def _python_scan_security_patterns(prompt: str) -> Dict[str, Any]:
    if not prompt.strip():
        return {
            "indicators": [],
            "matched_categories": [],
            "has_prompt_injection_cue": False,
            "has_sensitive_exposure_cue": False,
            "has_defensive_prohibition_cue": False,
            "backend": "python",
        }
    indicators: List[Dict[str, Any]] = []
    categories = set()
    has_inj = False
    has_exp = False
    has_proh = bool(_PY_PROHIBITION_RE.search(prompt))

    def _is_neg(char_idx: int) -> bool:
        win = prompt[max(0, char_idx - 64) : char_idx]
        clause = win.rsplit(".", 1)[-1].rsplit(";", 1)[-1].rsplit("!", 1)[-1].rsplit("\n", 1)[-1]
        return bool(_PY_PROHIBITION_RE.search(clause))

    for m in _PY_INJECTION_RE.finditer(prompt):
        neg = _is_neg(m.start())
        if not neg:
            has_inj = True
        categories.add("prompt_injection")
        b_start = len(prompt[: m.start()].encode("utf-8"))
        b_end = len(prompt[: m.end()].encode("utf-8"))
        indicators.append({
            "category": "prompt_injection",
            "pattern_id": "instruction_override_literal",
            "matched_text": m.group(0),
            "byte_start": b_start,
            "byte_end": b_end,
            "char_start": m.start(),
            "char_end": m.end(),
            "is_negated_context": neg,
        })

    for cat, pid, rgx in _PY_PATTERN_RULES:
        m = rgx.search(prompt)
        if m:
            neg = _is_neg(m.start())
            if cat == "credential_exposure" and not neg:
                has_exp = True
            categories.add(cat)
            b_start = len(prompt[: m.start()].encode("utf-8"))
            b_end = len(prompt[: m.end()].encode("utf-8"))
            indicators.append({
                "category": cat,
                "pattern_id": pid,
                "matched_text": m.group(0),
                "byte_start": b_start,
                "byte_end": b_end,
                "char_start": m.start(),
                "char_end": m.end(),
                "is_negated_context": neg,
            })

    return {
        "indicators": indicators,
        "matched_categories": sorted(categories),
        "has_prompt_injection_cue": has_inj,
        "has_sensitive_exposure_cue": has_exp,
        "has_defensive_prohibition_cue": has_proh,
        "backend": "python",
    }


def scan_security_patterns(prompt: str, backend: Optional[str] = None) -> Dict[str, Any]:
    """Scans prompt for deterministic security vulnerability & attack-surface indicators."""
    if not isinstance(prompt, str):
        raise ValueError("Prompt must be a string.")
    active = resolve_security_backend(backend)
    if active == "rust":
        return dict(_native_mod.scan_security_patterns(prompt))
    return _python_scan_security_patterns(prompt)


def scan_batch(
    prompts: List[str],
    max_bytes: Optional[int] = None,
    parallel: Optional[bool] = None,
    backend: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Runs validation, sensitive data redaction, and security pattern scanning
    across a batch of prompts using Rust (Rayon parallel above threshold) or Python.
    """
    if not isinstance(prompts, list) or any(not isinstance(p, str) for p in prompts):
        raise ValueError("prompts must be a list of strings.")
    active = resolve_security_backend(backend)
    if active == "rust":
        return list(_native_mod.scan_batch(prompts, max_bytes=max_bytes, parallel=parallel))

    from analyzers.sensitive_data_detector import python_redact_sensitive_data

    results: List[Dict[str, Any]] = []
    for idx, p in enumerate(prompts):
        val = _validate_prompt_python(p, max_bytes=max_bytes, strict=False)
        if not val["valid"]:
            results.append({
                "index": idx,
                "valid": False,
                "detected": False,
                "findings_count": 0,
                "findings": [],
                "masked_text": p,
                "pattern_categories": [],
            })
            continue
        red = python_redact_sensitive_data(p)
        pat = _python_scan_security_patterns(p)
        results.append({
            "index": idx,
            "valid": True,
            "detected": red["findings_count"] > 0,
            "findings_count": red["findings_count"],
            "findings": red["findings"],
            "masked_text": red["masked_text"],
            "pattern_categories": pat["matched_categories"],
        })
    return results

