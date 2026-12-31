"""
Sensitive Data Detector Module for PromptShield AI.
Provides conservative, rule-based detection for API keys, authentication tokens,
JWTs, database connection URIs, environment secrets, AWS credentials, private
keys, password assignments, and high-confidence SSN patterns.

Delegates to the compiled native Rust engine (`promptshield_core`) when available
or selected via `PROMPTSHIELD_SECURITY_BACKEND`, with exact Python fallback parity.
"""

import re
from typing import Any, Dict, List, Optional, Tuple


PATTERNS: List[Dict[str, Any]] = [
    {
        "type": "anthropic_api_key",
        "description": "Anthropic API Key format",
        "capture_group": 1,
        "priority": 10,
        "regex": re.compile(r"\b(sk-ant-[a-zA-Z0-9_-]{20,})\b"),
    },
    {
        "type": "openai_api_key",
        "description": "OpenAI API Key format",
        "capture_group": 1,
        "priority": 9,
        "regex": re.compile(r"\b(sk-[a-zA-Z0-9_-]{20,})\b"),
    },
    {
        "type": "google_api_key",
        "description": "Google API Key format (Syntactic Match - Unverified Live Status)",
        "capture_group": 1,
        "priority": 10,
        "regex": re.compile(r"\b(AIza[0-9A-Za-z_-]{30,})\b"),
    },
    {
        "type": "github_token",
        "description": "GitHub Personal Access Token format",
        "capture_group": 1,
        "priority": 10,
        "regex": re.compile(r"\b(ghp_[a-zA-Z0-9]{20,}|github_pat_[a-zA-Z0-9_]{20,})\b"),
    },
    {
        "type": "aws_access_key",
        "description": "AWS Access Key ID format",
        "capture_group": 1,
        "priority": 10,
        "regex": re.compile(r"\b(AKIA[0-9A-Z]{16})\b"),
    },
    {
        "type": "aws_secret_access_key",
        "description": "AWS Secret Access Key assignment",
        "capture_group": 1,
        "priority": 10,
        "regex": re.compile(
            r"""(?i)\b(?:aws_secret_access_key|aws_secret_key)\s*[:=]\s*["']?([A-Za-z0-9/+=]{40})["']?(?![A-Za-z0-9/+=])"""
        ),
    },
    {
        "type": "jwt_token",
        "description": "JSON Web Token (JWT) format",
        "capture_group": 1,
        "priority": 10,
        "regex": re.compile(r"\b(ey[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})\b"),
    },
    {
        "type": "private_key",
        "description": "Private Encryption / SSH Key Header",
        "capture_group": 1,
        "priority": 10,
        "regex": re.compile(r"(-----BEGIN\s+[A-Z\s]+PRIVATE\s+KEY-----)"),
    },
    {
        "type": "db_connection_uri",
        "description": "Database Connection String with Credentials",
        "capture_group": 1,
        "priority": 10,
        "regex": re.compile(r"((?:postgres|postgresql|mysql|mongodb|redis)://[^:\s]+:([^@\s]+)@[^\s]+)"),
    },
    {
        "type": "bearer_token",
        "description": "HTTP Bearer Authentication Token",
        "capture_group": 1,
        "priority": 8,
        "regex": re.compile(r"\bBearer\s+([A-Za-z0-9._-]{20,})\b", re.IGNORECASE),
    },
    {
        "type": "env_secret_assignment",
        "description": "Environment Variable Secret Assignment",
        "capture_group": 1,
        "priority": 6,
        "regex": re.compile(
            r"""(?i)\b(?:export\s+)?(?:jwt_secret|auth_token|access_token|refresh_token|signing_key|database_password|db_password|db_pass|stripe_secret_key|slack_bot_token)\s*[:=]\s*["']?([^\s"']{10,})["']?"""
        ),
    },
    {
        "type": "pii_ssn",
        "description": "US Social Security Number Pattern (PII)",
        "capture_group": 1,
        "priority": 6,
        "regex": re.compile(r"\b(\d{3}-\d{2}-\d{4})\b"),
    },
    {
        "type": "hardcoded_password_assignment",
        "description": "Hardcoded Password / Secret Assignment",
        "capture_group": 1,
        "priority": 4,
        "regex": re.compile(
            r"""(?i)\b(?:password|passwd|pwd|api_key|apikey|secret_key|client_secret)\s*[:=]\s*["']([^"'\s]{6,})["']"""
        ),
    },
]

_PLACEHOLDER_ENV_NAMES = {
    "OPENAI_API_KEY",
    "DB_PASSWORD",
    "API_KEY",
    "SECRET_KEY",
    "CLIENT_SECRET",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "JWT_SECRET",
    "AUTH_TOKEN",
    "DATABASE_URL",
}
_REDACTED_TOKEN_RE = re.compile(r"^[^.\s]{1,4}\.\.\.[^.\s]{1,3}$")

_DETECTION_DISCLAIMER = (
    "Rule-based heuristic detector; regex alone cannot detect all sensitive data. "
    "Findings represent syntactically matching credential patterns detected via regex; "
    "they are NOT verified as active or live credentials on external services."
)


def redact_secret(secret: str) -> str:
    """
    Safely redacts a sensitive string showing only partial prefix/suffix.
    """
    secret = secret.strip()
    if len(secret) <= 8:
        return "[REDACTED]"
    prefix_len = min(4, len(secret) // 4)
    suffix_len = min(3, len(secret) // 4)
    return f"{secret[:prefix_len]}...{secret[-suffix_len:]}"


def _is_placeholder_or_redacted(val: str) -> bool:
    trimmed = val.strip()
    if (
        not trimmed
        or trimmed.startswith(("${", "$", "os.environ", "<"))
        or trimmed == "[REDACTED]"
        or bool(_REDACTED_TOKEN_RE.match(trimmed))
        or trimmed.upper() in _PLACEHOLDER_ENV_NAMES
    ):
        return True
    return False


def _is_valid_ssn(candidate: str) -> bool:
    area, group, serial = candidate[:3], candidate[4:6], candidate[7:11]
    return area not in {"000", "666"} and not area.startswith("9") and group != "00" and serial != "0000"


def _collect_python_raw_spans(prompt: str) -> List[Dict[str, Any]]:
    spans: List[Dict[str, Any]] = []
    for pattern_def in PATTERNS:
        grp = int(pattern_def.get("capture_group", 0))
        ptype = pattern_def["type"]
        for m in pattern_def["regex"].finditer(prompt):
            raw_val = m.group(grp)
            trimmed = raw_val.strip()
            if _is_placeholder_or_redacted(trimmed):
                continue
            if ptype == "pii_ssn" and not _is_valid_ssn(trimmed):
                continue
            char_start, char_end = m.span(grp)
            byte_start = len(prompt[:char_start].encode("utf-8"))
            byte_end = len(prompt[:char_end].encode("utf-8"))
            spans.append({
                "type": ptype,
                "description": pattern_def["description"],
                "priority": int(pattern_def.get("priority", 1)),
                "char_start": char_start,
                "char_end": char_end,
                "byte_start": byte_start,
                "byte_end": byte_end,
                "matched_text": trimmed,
            })
    return spans


def _resolve_non_overlapping_spans(raw_spans: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], bool]:
    if len(raw_spans) <= 1:
        return list(raw_spans), False
    ordered = sorted(
        raw_spans,
        key=lambda s: (-s["priority"], -(s["byte_end"] - s["byte_start"]), s["byte_start"]),
    )
    chosen: List[Dict[str, Any]] = []
    had_overlaps = False
    for cand in ordered:
        if any(max(cand["byte_start"], c["byte_start"]) < min(cand["byte_end"], c["byte_end"]) for c in chosen):
            had_overlaps = True
            continue
        chosen.append(cand)
    chosen.sort(key=lambda s: s["byte_start"])
    return chosen, had_overlaps


def python_redact_sensitive_data(prompt: str) -> Dict[str, Any]:
    """Single-pass non-overlapping Python redaction preserving parity with Rust engine."""
    if not prompt:
        return {"masked_text": prompt, "findings_count": 0, "had_overlaps": False, "findings": []}
    raw_spans = _collect_python_raw_spans(prompt)
    if not raw_spans:
        return {"masked_text": prompt, "findings_count": 0, "had_overlaps": False, "findings": []}

    chosen, had_overlaps = _resolve_non_overlapping_spans(raw_spans)
    pieces: List[str] = []
    cursor = 0
    seen = set()
    findings: List[Dict[str, Any]] = []
    for sp in chosen:
        if sp["char_start"] > cursor:
            pieces.append(prompt[cursor : sp["char_start"]])
        redacted = redact_secret(sp["matched_text"])
        pieces.append(redacted)
        cursor = sp["char_end"]
        if sp["matched_text"] not in seen:
            seen.add(sp["matched_text"])
            findings.append({
                "type": sp["type"],
                "description": sp["description"],
                "redacted": redacted,
                "byte_start": sp["byte_start"],
                "byte_end": sp["byte_end"],
                "char_start": sp["char_start"],
                "char_end": sp["char_end"],
                "verification_status": "unverified_syntactic_pattern",
            })
    if cursor < len(prompt):
        pieces.append(prompt[cursor:])
    return {
        "masked_text": "".join(pieces),
        "findings_count": len(findings),
        "had_overlaps": had_overlaps,
        "findings": findings,
    }


def mask_sensitive_text(prompt: str, backend: Optional[str] = None) -> str:
    """
    Safely redacts detected sensitive credentials in prompt text to prevent
    secret leakage in logs, API responses, or terminal displays.
    """
    if not prompt:
        return prompt
    from analyzers.native_engine import _native_mod, resolve_security_backend

    if resolve_security_backend(backend) == "rust":
        return str(_native_mod.redact_sensitive_data(prompt)["masked_text"])
    return python_redact_sensitive_data(prompt)["masked_text"]


def detect_sensitive_data(prompt: str, backend: Optional[str] = None) -> Dict[str, Any]:
    """
    Scans a prompt for common sensitive credential and PII patterns.
    """
    if not prompt or not prompt.strip():
        return {
            "detected": False,
            "findings_count": 0,
            "findings": [],
            "disclaimer": "Rule-based heuristic detector; regex alone cannot detect all sensitive data.",
        }

    from analyzers.native_engine import _native_mod, resolve_security_backend

    active = resolve_security_backend(backend)
    if active == "rust":
        native_res = _native_mod.scan_sensitive_data(prompt)
        return {
            "detected": bool(native_res["detected"]),
            "findings_count": int(native_res["findings_count"]),
            "findings": list(native_res["findings"]),
            "disclaimer": _DETECTION_DISCLAIMER,
        }

    raw_spans = _collect_python_raw_spans(prompt)
    findings: List[Dict[str, Any]] = []
    seen_matches = set()
    for sp in raw_spans:
        if sp["matched_text"] in seen_matches:
            continue
        seen_matches.add(sp["matched_text"])
        findings.append({
            "type": sp["type"],
            "description": sp["description"],
            "redacted": redact_secret(sp["matched_text"]),
            "byte_start": sp["byte_start"],
            "byte_end": sp["byte_end"],
            "char_start": sp["char_start"],
            "char_end": sp["char_end"],
            "verification_status": "unverified_syntactic_pattern",
        })

    return {
        "detected": len(findings) > 0,
        "findings_count": len(findings),
        "findings": findings,
        "disclaimer": _DETECTION_DISCLAIMER,
    }
