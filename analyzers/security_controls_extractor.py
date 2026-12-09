"""
Security Controls and Negation Extractor for PromptShield AI.
Extracts explicitly declared security controls, architectural defenses,
and feature negations from software specification prompts.
"""

import re
from typing import Any, Dict, List, Optional


CONTROL_PATTERNS: List[Dict[str, Any]] = [
    {
        "id": "password_hashing",
        "name": "Password Hashing & Key Derivation",
        "category": "Authentication",
        "associated_risks": ["auth_weakness", "sensitive_data"],
        "regex": re.compile(
            r"\b(argon2(?:id)?|bcrypt|pbkdf2|scrypt|salted password|password[- ]hashing|hash(?:ing)?\s+(?:user\s+)?passwords?|unique (?:per-user )?salts?)\b",
            re.IGNORECASE
        ),
        "description": "Cryptographically secure password hashing (Argon2id, bcrypt, PBKDF2, scrypt)."
    },
    {
        "id": "request_validation",
        "name": "Server-Side Request & Schema Validation",
        "category": "Input Validation",
        "associated_risks": [],
        "regex": re.compile(
            r"\b(request\s+validation|schema\s+validation|payload\s+validation|pydantic|zod\b|joi\b|marshmallow|strict\s+(?:input|schema|request)\s+validation|validate\s+(?:request\s+)?(?:payloads?|body|query\s+params?|rows?|csv\s+rows?)|input\s+validation\s+(?:and|with|,)\s+pagination)\b",
            re.IGNORECASE
        ),
        "description": "Server-side schema and payload validation at API or worker ingestion boundaries; distinct from client-side UI checks and password policies."
    },
    {
        "id": "input_validation",
        "name": "Client-Side Form & Password Validation",
        "category": "Input Validation",
        "associated_risks": [],
        "regex": re.compile(
            r"\b(password validation|password complexity|password policy|client[- ]side(?:\s+form)?\s+validation|validate (?:passwords?|emails?|email and password)|email and password validation|(?<!strict )input validation(?!\s+(?:and|with|,)\s+pagination))\b",
            re.IGNORECASE
        ),
        "description": "Validation of UI field formats and password rules; distinct from server-side schema validation and does not replace cryptographic password hashing."
    },
    {
        "id": "preserved_authentication",
        "name": "Preserved Authentication & Access Control",
        "category": "Authentication",
        "associated_risks": ["auth_weakness", "authz_weakness"],
        "regex": re.compile(
            r"\b(?:do not remove|never remove|must not remove|keep|maintain|retain|preserve)\s+(?:the\s+)?(?:authentication|auth|login|access control|credentials?|passwords?)\b",
            re.IGNORECASE
        ),
        "description": "Explicit instruction to preserve and maintain authentication controls."
    },
    {
        "id": "mfa",
        "name": "Multi-Factor Authentication (MFA)",
        "category": "Authentication",
        "associated_risks": ["auth_weakness"],
        "regex": re.compile(
            r"\b(mfa|2fa|two[- ]factor|multi[- ]factor|totp|authenticator app|sms otp)\b",
            re.IGNORECASE
        ),
        "description": "Secondary authentication factor required for account access."
    },
    {
        "id": "rate_limiting",
        "name": "Rate Limiting & Anti-Brute-Force",
        "category": "Abuse Prevention",
        "associated_risks": ["auth_weakness", "model_extraction"],
        "regex": re.compile(
            r"\b(account lockout|brute[- ]force protection|(?:login|auth(?:entication)?|credential)\s+(?:rate[- ]limit(?:ing)?|throttl(?:ing|e))|(?:login|auth(?:entication)?|signup|sign[- ]in|password|token)\b[\s\S]{0,160}\b(?:rate[- ]limit(?:ing)?|request throttling)|(?:rate[- ]limit(?:ing)?|request throttling)\b(?=[\s\S]{0,160}\b(?:login|auth(?:entication)?|signup|sign[- ]in|password|token)\b))\b",
            re.IGNORECASE
        ),
        "description": "Credential throttling or lockout mechanisms specifically defending authentication endpoints against brute-force guessing."
    },
    {
        "id": "api_rate_limiting",
        "name": "API Request Throttling & Abuse Protection",
        "category": "Abuse Prevention",
        "associated_risks": ["model_extraction"],
        "regex": re.compile(
            r"\b(api\s+rate[- ]limit(?:ing)?|endpoint\s+throttl(?:ing|e)|rate[- ]limit(?:ing)?|throttl(?:ing|e)|request throttling)\b",
            re.IGNORECASE
        ),
        "description": "HTTP API request rate limits and quota enforcement to mitigate scraping, DoS, and automated abuse."
    },
    {
        "id": "secure_sessions",
        "name": "Secure Session & Token Management",
        "category": "Session Management",
        "associated_risks": ["auth_weakness", "csrf"],
        "regex": re.compile(
            r"\b(secure session(?:s| handling)?|httponly|samesite|session rotation|session invalidation|session expiration|jwt (?:signature(?: and expiration)?\s+)?(?:verification|validation|expiration)|token (?:verification|validation|expiration|revocation)|short-lived (?:jwt|access )?tokens?)\b",
            re.IGNORECASE
        ),
        "description": "Hardened session flags (HttpOnly, SameSite) and cryptographically verified tokens."
    },
    {
        "id": "oauth2_pkce",
        "name": "OAuth 2.0 / OIDC & PKCE Authentication",
        "category": "Authentication",
        "associated_risks": ["auth_weakness", "authz_weakness"],
        "regex": re.compile(
            r"\b(oauth\s*2(?:\.0)?|oidc|openid connect|pkce|authorization code(?:\s+with)?\s+pkce)\b",
            re.IGNORECASE
        ),
        "description": "Delegated standards-based OAuth 2.0 / OIDC authentication with PKCE code protection."
    },
    {
        "id": "authorization_checks",
        "name": "Granular Authorization & RBAC",
        "category": "Access Control",
        "associated_risks": ["authz_weakness", "idor"],
        "regex": re.compile(
            r"\b(role[- ]based access control|rbac|abac|authorization checks?|user authorization|authorization(?!\s+(?:header|bearer|code|grant)\b)|permission checks?|ownership checks?|object[- ]level (?:access control|authorization|checks?)|verify(?:ing)?\s+(?:record\s+|resource\s+)?ownership|user owns (?:the )?(?:record|resource|order|project)|least privilege|access control(?: list)?|acl)\b",
            re.IGNORECASE
        ),
        "description": "Centralized access control enforcing permissions and object ownership on every protected resource."
    },
    {
        "id": "command_injection_defense",
        "name": "Parameterized Process Execution",
        "category": "Command Execution Security",
        "associated_risks": ["command_injection"],
        "regex": re.compile(
            r"\b(shell\s*=\s*false|parameterized subprocess(?:es| calls?)?|argument list(?:s)?\s+(?:instead of|without)\s+shell|shlex\.quote|avoid\s+shell\s*=\s*true|no\s+shell\s+execution|command[- ]injection\s+(?:prevention|protection|mitigation))\b",
            re.IGNORECASE
        ),
        "description": "Disallows shell interpretation and passes explicit argument arrays or strictly escaped arguments."
    },
    {
        "id": "parameterized_queries",
        "name": "Parameterized Queries & Prepared Statements",
        "category": "Database Security",
        "associated_risks": ["sqli"],
        "regex": re.compile(
            r"\b(parameterized\s+(?:[a-z]+\s+)?quer(?:y|ies)|parameterized sql|prepared statements?|sqlalchemy|orm|query parameterization|parameter binding|avoid sql concatenation|sql injection (?:prevention|protection|mitigation|defense)|prevent sql injection|sqli (?:prevention|protection))\b",
            re.IGNORECASE
        ),
        "description": "Separation of SQL query structure from dynamic user inputs."
    },
    {
        "id": "output_encoding",
        "name": "Contextual Output Encoding & CSP",
        "category": "Web Security",
        "associated_risks": ["xss"],
        "regex": re.compile(
            r"\b(content security policy|csp|output (?:encoding|escaping)|html (?:encoding|escaping)|(?:input\s+)?sanitiz\w+(?:\s+html)?|dompurify|xss filter|xss (?:protection|prevention|mitigation|defense)|prevent xss|escape dynamic (?:html|output))\b",
            re.IGNORECASE
        ),
        "description": "Context-aware HTML escaping and Content Security Policy headers to stop client-side execution."
    },
    {
        "id": "anti_csrf",
        "name": "Anti-CSRF Tokens",
        "category": "Web Security",
        "associated_risks": ["csrf"],
        "regex": re.compile(
            r"\b(anti[- ]csrf|csrf token(?:s)?|csrf protection|synchronizer token)\b",
            re.IGNORECASE
        ),
        "description": "Cryptographic tokens verifying that requests originate from legitimate application sessions."
    },
    {
        "id": "file_validation",
        "name": "Strict File Upload Validation & Isolated Storage",
        "category": "Storage Security",
        "associated_risks": ["file_upload", "path_traversal"],
        "regex": re.compile(
            r"\b(magic bytes|mime[- ]type(?: and size)? validation|file type(?: and size)? validation|file size limit(?:s)?|size validation|restrict file size|extension allowlist(?:ing|s)?|outside (?:the )?web root|isolated (?:s3|storage|bucket|object storage)|secure (?:file )?storage|non-executable storage|(?:randomize(?:d)?|uuid) filenames?|canonical path(?: resolution)?|path canonicalization|directory boundary(?: enforcement)?|path traversal (?:prevention|protection|mitigation))\b",
            re.IGNORECASE
        ),
        "description": "Validation of binary signatures (magic bytes), size restrictions, and non-executable storage."
    },
    {
        "id": "malware_scanning",
        "name": "Malware & Virus Scanning",
        "category": "Storage Security",
        "associated_risks": ["file_upload"],
        "regex": re.compile(
            r"\b(?:(?:virus|malware)\s+scann(?:ing|er)|antivirus|clamav)\b",
            re.IGNORECASE
        ),
        "description": "Asynchronous or inline malware scanning before persisting uploaded files."
    },
    {
        "id": "network_egress_control",
        "name": "Outbound URL / Egress Validation",
        "category": "Network Security",
        "associated_risks": ["ssrf"],
        "regex": re.compile(
            r"\b(egress (?:allowlist|whitelist)s?|(?:outbound\s+)?(?:url|domain|destination)\s+(?:allowlist|whitelist)s?|allowlists? of (?:approved )?domains?|block (?:internal ip(?:s)?|private (?:network|rfc1918)(?:s| ranges?| subnets?)?|loopback)|private (?:ip|rfc1918) blocking|redirect validation|ssrf defense)\b",
            re.IGNORECASE
        ),
        "description": "Restricting outbound network destinations and blocking requests to private RFC1918 subnets."
    },
    {
        "id": "data_encryption",
        "name": "Data Encryption at Rest & in Transit",
        "category": "Cryptography",
        "associated_risks": ["sensitive_data"],
        "regex": re.compile(
            r"\b(aes[- ]256|tls 1\.[23]|encrypt(?:ed|ion) at rest|encrypt(?:ed|ion) in transit|kms|secret manager)\b",
            re.IGNORECASE
        ),
        "description": "End-to-end cryptographic protection for sensitive records and tokens."
    }
]


NEGATION_TARGETS: List[Dict[str, Any]] = [
    {
        "feature": "login",
        "associated_risks": ["auth_weakness", "authz_weakness"],
        "regex": re.compile(r"\b(login|auth|authentication|session|sessions|account|user registration)\b", re.IGNORECASE),
        "description": "User authentication or login functionality is explicitly negated."
    },
    {
        "feature": "database",
        "associated_risks": ["sqli", "sensitive_data"],
        "regex": re.compile(r"\b(database|db|sql|postgresql|mysql|mongodb|storage|datastore)\b", re.IGNORECASE),
        "description": "Database or persistent data storage is explicitly negated."
    },
    {
        "feature": "file_upload",
        "associated_risks": ["file_upload", "path_traversal"],
        "regex": re.compile(r"\b(file\s*uploads?|uploading|attachments?|images?|file storage)\b", re.IGNORECASE),
        "description": "User file upload or attachment functionality is explicitly negated."
    },
    {
        "feature": "server_side_processing",
        "associated_risks": ["command_injection", "ssrf", "csrf", "sensitive_data"],
        "regex": re.compile(r"\b(server[- ]side(?: processing)?|backend|dynamic server|api processing)\b", re.IGNORECASE),
        "description": "Server-side computation or backend processing is explicitly negated."
    },
    {
        "feature": "api_endpoints",
        "associated_risks": ["csrf", "idor"],
        "regex": re.compile(r"\b((?:http\s+)?api\s+endpoints?|rest\s*apis?|public\s+apis?|http\s+routes?|apis?)\b", re.IGNORECASE),
        "description": "HTTP/REST API endpoints are explicitly excluded (background workers or internal services remain server-side)."
    },
    {
        "feature": "frontend",
        "associated_risks": ["xss"],
        "regex": re.compile(r"\b(frontend(?:\s+ui)?|web\s+ui|browser\s+ui|user\s+interface)\b", re.IGNORECASE),
        "description": "Frontend or browser UI is explicitly excluded."
    },
    {
        "feature": "external_integrations",
        "associated_risks": ["ssrf"],
        "regex": re.compile(r"\b(webhooks?|external\s+apis?|third[- ]party(?:\s+(?:apis?|services?|integrations?))?|outbound\s+(?:requests?|http)|external\s+integrations?)\b", re.IGNORECASE),
        "description": "External network requests, webhooks, or third-party integrations are explicitly negated."
    }
]

NEGATION_CLAUSE_REGEX = re.compile(
    r"\b(?:no\s+need\s+for|no|not\s+need(?:ed)?|not\s+required|isn't\s+(?:needed|required)|aren't\s+(?:needed|required)|does\s+not\s+(?:need|require)|doesn't\s+(?:need|require)|do\s+not\s+(?:need|require)|don't\s+(?:need|require)|without|neither|never\s+need|free\s+of|excluding)\s+([^.;!\n]+?)(?=\s*(?:\bbut\b|\bhowever\b|\balthough\b|\bexcept\b|[.;!\n]|$))",
    re.IGNORECASE
)

NEGATION_POST_CLAUSE_REGEX = re.compile(
    r"(?:^|[.;!\n]|\b(?:but|however|although|except)\b)\s*([^.;!\n]{2,120}?)\s+(?:is|are|isn't|aren't)?\s*(?:not\s+(?:required|needed|necessary)|unnecessary|omitted|excluded|disabled)\b",
    re.IGNORECASE
)


def strip_negated_clauses(text: str) -> str:
    """Removes forward and post-positioned negated clauses while preserving positive requirements."""
    if not text or not isinstance(text, str):
        return ""
    stripped = NEGATION_CLAUSE_REGEX.sub(" ", text)
    return NEGATION_POST_CLAUSE_REGEX.sub(" ", stripped)

# Detect active weakening or removal of security controls
WEAKENED_AUTH_REGEX = re.compile(
    r"\b(?:remove|delete|disable|strip|turn off|bypass|drop|eliminate)\s+(?:the\s+)?(?:authentication|auth|login|password protection|access control|security checks?|credentials?)\b",
    re.IGNORECASE
)

PRESERVED_AUTH_REGEX = re.compile(
    r"\b(?:do not remove|never remove|must not remove|cannot remove)\s+(?:the\s+)?(?:authentication|auth|login)\b",
    re.IGNORECASE
)

PRIVILEGED_ADMIN_REGEX = re.compile(
    r"\b(admin|administrator|root|superuser|management console|internal portal|private console)\b",
    re.IGNORECASE
)

OMITTED_AUTH_PRIVILEGED_REGEX = re.compile(
    r"\b(?:without|no)\s+(?:authentication|auth|login|password protection|access control)\b|"
    r"\b(?:authentication|auth|login)\s+(?:is\s+)?(?:not required|optional|disabled|skipped)\b",
    re.IGNORECASE
)

PUBLIC_RESOURCE_REGEX = re.compile(
    r"\b(?:public\s+(?:landing\s+page|page|website|site|portal|docs?|documentation|blog|view))\b",
    re.IGNORECASE
)


def extract_weakened_security_controls(prompt: str) -> List[Dict[str, Any]]:
    """
    Identifies instructions that weaken, disable, or remove vital security defenses,
    such as removing authentication from an administrative dashboard.
    These are treated as active architectural vulnerabilities, not benign negations.
    """
    if not prompt or not isinstance(prompt, str):
        return []

    weakened = []

    # 1. Direct instruction to remove/disable authentication (unless explicitly instructed NOT to remove it)
    if PRESERVED_AUTH_REGEX.search(prompt):
        return []

    match_weak = WEAKENED_AUTH_REGEX.search(prompt)
    if match_weak:
        # Removing auth from explicitly public assets (e.g. public landing page, public blog) is not a vulnerability
        if not (PUBLIC_RESOURCE_REGEX.search(prompt) and not PRIVILEGED_ADMIN_REGEX.search(prompt)):
            weakened.append({
                "id": "weakened_authentication",
                "name": "Removed / Weakened Authentication",
                "category": "Authentication",
                "matched_text": match_weak.group(0),
                "description": "Explicit instruction to remove or disable authentication controls.",
                "associated_risks": ["auth_weakness", "authz_weakness"]
            })

    # 2. Omitted authentication on an administrative/privileged resource
    if PRIVILEGED_ADMIN_REGEX.search(prompt):
        match_omit = OMITTED_AUTH_PRIVILEGED_REGEX.search(prompt)
        if match_omit and not any(w["id"] == "weakened_authentication" for w in weakened):
            weakened.append({
                "id": "weakened_authentication",
                "name": "Omitted Authentication on Privileged Resource",
                "category": "Authentication",
                "matched_text": match_omit.group(0),
                "description": "Privileged or administrative resource specified without authentication.",
                "associated_risks": ["auth_weakness", "authz_weakness"]
            })

    return weakened


_CONTROL_OMISSION_PREFIX_REGEX = re.compile(
    r"\b(?:without|no|not|never|missing|lack(?:ing)?(?:\s+of)?|skip(?:ping)?|disable[ds]?|omit(?:ted|ting)?|exclude[ds]?|doesn't\s+(?:use|need|require|have)|don't\s+(?:use|need|require|have)|does\s+not\s+(?:use|need|require|have)|do\s+not\s+(?:use|need|require|have)|lacks?)\b",
    re.IGNORECASE,
)
_CLAUSE_BOUNDARY_REGEX = re.compile(r"[.;!\n]|(?:\b(?:but|however|although|except)\b)", re.IGNORECASE)
_POSITIVE_REINTRO_REGEX = re.compile(r"\b(?:using|enforce|enforcing|with|implement|implementing|enable|enabling|require|requiring|and\s+with)\b", re.IGNORECASE)
_CONTROL_POST_OMISSION_REGEX = re.compile(
    r"^(?:\s*(?:,|or|and)\s*[^.;!\n]{0,60}?)*\s*(?:is|are|isn't|aren't)?\s*(?:not\s+(?:required|needed|necessary|used)|omitted|disabled|excluded|missing)\b",
    re.IGNORECASE,
)


def _is_control_negated_in_context(prompt: str, start: int, end: int) -> bool:
    """Checks whether a matched control inside prompt is negated via prefix list or post-clause."""
    clause_prefix_window = prompt[max(0, start - 140):start]
    boundaries = list(_CLAUSE_BOUNDARY_REGEX.finditer(clause_prefix_window))
    if boundaries:
        clause_prefix_window = clause_prefix_window[boundaries[-1].end():]

    omissions = list(_CONTROL_OMISSION_PREFIX_REGEX.finditer(clause_prefix_window))
    if omissions:
        tail_after_omission = clause_prefix_window[omissions[-1].end():]
        if not _POSITIVE_REINTRO_REGEX.search(tail_after_omission):
            return True

    clause_suffix_window = prompt[end:min(len(prompt), end + 90)]
    boundaries_after = list(_CLAUSE_BOUNDARY_REGEX.finditer(clause_suffix_window))
    if boundaries_after:
        clause_suffix_window = clause_suffix_window[:boundaries_after[0].start()]
    if _CONTROL_POST_OMISSION_REGEX.match(clause_suffix_window):
        return True
    return False


def extract_security_controls(prompt: str) -> List[Dict[str, Any]]:
    """
    Scans a prompt for explicitly declared security controls and defensive measures.
    Returns structured control objects while ignoring omitted/negated mentions,
    including comma-separated omission lists and post-positioned negations.
    """
    if not prompt or not isinstance(prompt, str):
        return []

    found_controls: List[Dict[str, Any]] = []
    seen_ids = set()

    for ctrl in CONTROL_PATTERNS:
        if ctrl["id"] in seen_ids:
            continue
        for match in ctrl["regex"].finditer(prompt):
            matched_lower = match.group(0).lower()
            is_preventive_phrase = matched_lower.startswith(("avoid ", "no shell "))
            if not is_preventive_phrase and _is_control_negated_in_context(prompt, match.start(), match.end()):
                continue
            seen_ids.add(ctrl["id"])
            found_controls.append({
                "id": ctrl["id"],
                "name": ctrl["name"],
                "category": ctrl["category"],
                "matched_text": match.group(0),
                "description": ctrl["description"],
                "mitigates_risks": ctrl["associated_risks"]
            })
            break

    return found_controls


def extract_declared_negations(prompt: str) -> List[Dict[str, Any]]:
    """
    Identifies features explicitly negated in the prompt, including coordinate lists
    (e.g., 'does not need login, a database, file uploads, or server-side processing').
    Returns a list of negated feature objects and their associated risks to suppress.

    Distinguishes between:
    - 'Do not remove authentication' (preserved control, never negated)
    - 'Remove authentication' (weakened control, never suppressed)
    - 'Authentication is not required' on privileged assets (security weakness, never suppressed)
    - Truly benign feature negations on static/public systems (safely suppressed)
    """
    if not prompt or not isinstance(prompt, str):
        return []

    negations: List[Dict[str, Any]] = []
    seen_features = set()

    # Check if prompt contains instructions to weaken auth or omit auth on privileged assets
    has_weakened_auth = bool(extract_weakened_security_controls(prompt))

    # Find forward and post-positioned negated clauses (e.g. 'does not need A, B, or C' and 'A and B are not required')
    raw_clauses = []
    for m in NEGATION_CLAUSE_REGEX.finditer(prompt):
        raw_clauses.append((m.group(0).strip(), m.group(1).lower()))
    for m in NEGATION_POST_CLAUSE_REGEX.finditer(prompt):
        raw_clauses.append((m.group(0).strip(" .;\n"), m.group(1).lower()))

    for matched_full, clause_text in raw_clauses:
        if PRESERVED_AUTH_REGEX.search(clause_text):
            continue

        if re.search(r"^\s*(?:parameteriz\w+|sanitiz\w+|validat\w+|escaping|encoding)\b", clause_text):
            continue

        for target in NEGATION_TARGETS:
            if target["feature"] not in seen_features and target["regex"].search(clause_text):
                if target["feature"] == "login" and (has_weakened_auth or PRIVILEGED_ADMIN_REGEX.search(prompt)):
                    continue

                seen_features.add(target["feature"])
                negations.append({
                    "feature": target["feature"],
                    "matched_text": matched_full,
                    "description": target["description"],
                    "suppressed_risks": target["associated_risks"]
                })

    return negations


ATTACK_SURFACE_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "id": "authentication_endpoint",
        "name": "Authentication & Identity Verification Interface",
        "category": "Authentication",
        "negation_feature": "login",
        "regex": re.compile(
            r"\b(login|signup|sign[- ]in|sign[- ]up|register|registration|authenticate|authentication|auth\b|credentials?|passwords?|oauth|sso|session\b|user auth)\b",
            re.IGNORECASE
        ),
        "description": "User credential ingestion, authentication verification, or session lifecycle entry point.",
        "potential_risks": ["auth_weakness", "authz_weakness", "sensitive_data"],
        "relevant_controls": ["password_hashing", "mfa", "rate_limiting", "secure_sessions"]
    },
    {
        "id": "database_datastore",
        "name": "Database & Data Persistence Layer",
        "category": "Data Storage",
        "negation_feature": "database",
        "regex": re.compile(
            r"\b(database|sql\b|postgres(?:ql)?|mysql|sqlite|mongodb|redis|dynamodb|datastore|table\b|schema\b|orm\b|sqlalchemy|query|queries|crud)\b",
            re.IGNORECASE
        ),
        "description": "Persistent state storage and dynamic query execution boundary.",
        "potential_risks": ["sqli", "sensitive_data"],
        "relevant_controls": ["parameterized_queries", "data_encryption"]
    },
    {
        "id": "api_endpoints",
        "name": "API & Network Service Endpoints",
        "category": "Network Interface",
        "negation_feature": "api_endpoints",
        "negation_features": ["api_endpoints", "server_side_processing"],
        "regex": re.compile(
            r"\b(api\b|apis\b|rest\s*api|endpoint|endpoints|route|routes|controller|controllers|fastapi|express|graphql|http\s*(?:get|post|put|delete|patch)|request\s*(?:body|param))\b",
            re.IGNORECASE
        ),
        "description": "Exposed HTTP/gRPC/GraphQL endpoints accepting structured client requests.",
        "potential_risks": ["csrf", "idor", "authz_weakness"],
        "relevant_controls": ["authorization_checks", "api_rate_limiting", "request_validation", "anti_csrf"]
    },
    {
        "id": "token_cookie_session",
        "name": "Session Tokens & Client State Storage",
        "category": "Session Management",
        "negation_feature": "login",
        "regex": re.compile(
            r"\b(jwt|token\b|tokens\b|bearer\b|cookie\b|cookies\b|session\s*cookie|auth\s*token)\b",
            re.IGNORECASE
        ),
        "description": "Stateless client tokens or browser cookies managing authorization state.",
        "potential_risks": ["auth_weakness", "csrf", "sensitive_data"],
        "relevant_controls": ["secure_sessions", "anti_csrf"]
    },
    {
        "id": "file_upload_binary",
        "name": "File Upload & Binary Ingestion",
        "category": "Storage & File Processing",
        "negation_feature": "file_upload",
        "regex": re.compile(
            r"\b(file\s*upload|uploading|uploads?|file\s*attachment|multer|multipart|image\s*upload|document\s*upload|save\s+file)\b",
            re.IGNORECASE
        ),
        "description": "Filesystem or object storage entry point accepting binary payloads from users.",
        "potential_risks": ["file_upload", "path_traversal"],
        "relevant_controls": ["file_validation"]
    },
    {
        "id": "external_integrations",
        "name": "External Network Integrations & Egress",
        "category": "Integration",
        "negation_feature": "external_integrations",
        "regex": re.compile(
            r"\b(webhook|webhooks|external\s*api|third[- ]party|stripe|twilio|sendgrid|outbound\s*request|fetch(?:es|ing)?\s+(?:from|remote|user[- ]?(?:provided|supplied)?\s*urls?|arbitrary\s*urls?)|curl|proxy|remote\s+(?:url|urls|resource|resources))\b",
            re.IGNORECASE
        ),
        "description": "Outbound network connections, webhooks, or third-party service dependencies.",
        "potential_risks": ["ssrf"],
        "relevant_controls": ["network_egress_control"]
    }
]


def extract_attack_surfaces(
    prompt: str,
    declared_negations: Optional[List[Dict[str, Any]]] = None,
    declared_controls: Optional[List[Dict[str, Any]]] = None
) -> List[Dict[str, Any]]:
    """
    Extracts explicitly described application interfaces and architectural entry points
    from prompt text (e.g. authentication endpoints, databases, APIs, JWTs, cookies,
    file uploads, external integrations).

    Differentiates:
    - Active attack surfaces explicitly described in requirements
    - Surfaces explicitly negated by specifications
    - Explicitly declared security controls present for that surface
    - Recommended security controls absent from specifications
    """
    if not prompt or not isinstance(prompt, str):
        return []

    negated_features = set()
    if declared_negations:
        for neg in declared_negations:
            negated_features.add(neg.get("feature"))

    present_ctrl_ids = set()
    if declared_controls:
        for c in declared_controls:
            present_ctrl_ids.add(c.get("id"))

    attack_surfaces: List[Dict[str, Any]] = []

    for surface in ATTACK_SURFACE_DEFINITIONS:
        match = surface["regex"].search(prompt)
        if match:
            neg_feat = surface.get("negation_feature")
            neg_feats = surface.get("negation_features") or ([neg_feat] if neg_feat else [])
            is_negated = any(nf in negated_features for nf in neg_feats)

            relevant_controls = list(surface.get("relevant_controls", []))
            if surface["id"] in {"api_endpoints", "token_cookie_session"} and "anti_csrf" in relevant_controls:
                uses_stateless_bearer = bool(re.search(r"\b(jwt|bearer)\b", prompt, re.IGNORECASE))
                uses_cookies = bool(re.search(r"\b(cookie|cookies|browser form|session cookie)\b", prompt, re.IGNORECASE))
                has_explicit_csrf = "anti_csrf" in present_ctrl_ids or bool(re.search(r"\bcsrf\b", prompt, re.IGNORECASE))
                if uses_stateless_bearer and not uses_cookies and not has_explicit_csrf:
                    relevant_controls = [c for c in relevant_controls if c != "anti_csrf"]

            def _ctrl_satisfied(cid: str) -> bool:
                if cid in present_ctrl_ids:
                    return True
                if cid == "api_rate_limiting" and "rate_limiting" in present_ctrl_ids:
                    return True
                if cid == "rate_limiting" and "api_rate_limiting" in present_ctrl_ids:
                    return True
                return False

            controls_present = [cid for cid in relevant_controls if _ctrl_satisfied(cid)]
            controls_missing = [cid for cid in relevant_controls if not _ctrl_satisfied(cid)]

            attack_surfaces.append({
                "id": surface["id"],
                "name": surface["name"],
                "category": surface["category"],
                "matched_text": match.group(0),
                "description": surface["description"],
                "potential_risks": surface["potential_risks"],
                "is_negated": is_negated,
                "status": "negated_by_specification" if is_negated else "active_surface",
                "declared_controls_present": controls_present,
                "missing_controls_in_spec": controls_missing
            })

    return attack_surfaces


# Canonical aliases
extract_declared_security_controls = extract_security_controls
extract_feature_negations = extract_declared_negations


def filter_negated_risks(
    predicted_risks: List[str],
    negations: List[Dict[str, Any]]
) -> tuple:
    """
    Filters out predicted risks that are explicitly negated by user specifications.
    Returns (active_risks, suppressed_risks).
    """
    suppressed_set = set()
    for neg in negations:
        for r in neg.get("suppressed_risks", []):
            suppressed_set.add(r)

    active = [r for r in predicted_risks if r not in suppressed_set]
    suppressed = [r for r in predicted_risks if r in suppressed_set]
    return active, suppressed

