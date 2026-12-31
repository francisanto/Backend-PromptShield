use std::collections::HashSet;
use std::sync::OnceLock;

use aho_corasick::{AhoCorasick, AhoCorasickBuilder};
use regex::{Regex, RegexSet};

use crate::types::SecretFinding;
use crate::validation::byte_to_char_offset;

#[derive(Debug, Clone)]
pub(crate) struct RawSecretSpan {
    pub finding_type: &'static str,
    pub description: &'static str,
    pub priority: u8,
    pub byte_start: usize,
    pub byte_end: usize,
    pub matched_text: String,
}

struct DetectorSpec {
    finding_type: &'static str,
    description: &'static str,
    pattern: &'static str,
    capture_group: usize,
    priority: u8,
    trailing_token_guard: bool,
    ssn_validate: bool,
}

const SPECS: &[DetectorSpec] = &[
    DetectorSpec {
        finding_type: "anthropic_api_key",
        description: "Anthropic API Key format",
        pattern: r"(?-u)\b(sk-ant-[a-zA-Z0-9_-]{20,})\b",
        capture_group: 1,
        priority: 10,
        trailing_token_guard: false,
        ssn_validate: false,
    },
    DetectorSpec {
        finding_type: "openai_api_key",
        description: "OpenAI API Key format",
        pattern: r"(?-u)\b(sk-[a-zA-Z0-9_-]{20,})\b",
        capture_group: 1,
        priority: 9,
        trailing_token_guard: false,
        ssn_validate: false,
    },
    DetectorSpec {
        finding_type: "google_api_key",
        description: "Google API Key format (Syntactic Match - Unverified Live Status)",
        pattern: r"(?-u)\b(AIza[0-9A-Za-z_-]{30,})\b",
        capture_group: 1,
        priority: 10,
        trailing_token_guard: false,
        ssn_validate: false,
    },
    DetectorSpec {
        finding_type: "github_token",
        description: "GitHub Personal Access Token format",
        pattern: r"(?-u)\b(ghp_[a-zA-Z0-9]{20,}|github_pat_[a-zA-Z0-9_]{20,})\b",
        capture_group: 1,
        priority: 10,
        trailing_token_guard: false,
        ssn_validate: false,
    },
    DetectorSpec {
        finding_type: "aws_access_key",
        description: "AWS Access Key ID format",
        pattern: r"(?-u)\b(AKIA[0-9A-Z]{16})\b",
        capture_group: 1,
        priority: 10,
        trailing_token_guard: false,
        ssn_validate: false,
    },
    DetectorSpec {
        finding_type: "aws_secret_access_key",
        description: "AWS Secret Access Key assignment",
        pattern: r#"(?i)(?-u)\b(?:aws_secret_access_key|aws_secret_key)\s*[:=]\s*["']?([A-Za-z0-9/+=]{40})["']?"#,
        capture_group: 1,
        priority: 10,
        trailing_token_guard: true,
        ssn_validate: false,
    },
    DetectorSpec {
        finding_type: "jwt_token",
        description: "JSON Web Token (JWT) format",
        pattern: r"(?-u)\b(ey[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})\b",
        capture_group: 1,
        priority: 10,
        trailing_token_guard: false,
        ssn_validate: false,
    },
    DetectorSpec {
        finding_type: "private_key",
        description: "Private Encryption / SSH Key Header",
        pattern: r"(-----BEGIN\s+[A-Z\s]+PRIVATE\s+KEY-----)",
        capture_group: 1,
        priority: 10,
        trailing_token_guard: false,
        ssn_validate: false,
    },
    DetectorSpec {
        finding_type: "db_connection_uri",
        description: "Database Connection String with Credentials",
        pattern: r"((?:postgres|postgresql|mysql|mongodb|redis)://[^:\s]+:([^@\s]+)@[^\s]+)",
        capture_group: 1,
        priority: 10,
        trailing_token_guard: false,
        ssn_validate: false,
    },
    DetectorSpec {
        finding_type: "bearer_token",
        description: "HTTP Bearer Authentication Token",
        pattern: r"(?i)(?-u)\bBearer\s+([A-Za-z0-9._-]{20,})\b",
        capture_group: 1,
        priority: 8,
        trailing_token_guard: false,
        ssn_validate: false,
    },
    DetectorSpec {
        finding_type: "env_secret_assignment",
        description: "Environment Variable Secret Assignment",
        pattern: r#"(?i)(?-u:\b)(?:export\s+)?(?:jwt_secret|auth_token|access_token|refresh_token|signing_key|database_password|db_password|db_pass|stripe_secret_key|slack_bot_token)\s*[:=]\s*["']?([^\s"']{10,})["']?"#,
        capture_group: 1,
        priority: 6,
        trailing_token_guard: false,
        ssn_validate: false,
    },
    DetectorSpec {
        finding_type: "pii_ssn",
        description: "US Social Security Number Pattern (PII)",
        pattern: r"(?-u)\b(\d{3}-\d{2}-\d{4})\b",
        capture_group: 1,
        priority: 6,
        trailing_token_guard: false,
        ssn_validate: true,
    },
    DetectorSpec {
        finding_type: "hardcoded_password_assignment",
        description: "Hardcoded Password / Secret Assignment",
        pattern: r#"(?i)(?-u:\b)(?:password|passwd|pwd|api_key|apikey|secret_key|client_secret)\s*[:=]\s*["']([^"'\s]{6,})["']"#,
        capture_group: 1,
        priority: 4,
        trailing_token_guard: false,
        ssn_validate: false,
    },
];

struct CompiledSecrets {
    prefilter: AhoCorasick,
    regex_set: RegexSet,
    regexes: Vec<Regex>,
}

fn compiled_secrets() -> &'static CompiledSecrets {
    static ENGINE: OnceLock<CompiledSecrets> = OnceLock::new();
    ENGINE.get_or_init(|| {
        // Every detector pattern requires at least one of these ASCII substrings.
        let prefilter = AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build([
                "sk-",
                "aiza",
                "ghp_",
                "github_pat_",
                "akia",
                "ey",
                "-----begin",
                "://",
                "bearer ",
                ":",
                "=",
                "-",
            ])
            .expect("static prefilter literals compile");

        let patterns: Vec<&str> = SPECS.iter().map(|s| s.pattern).collect();
        let regex_set = RegexSet::new(&patterns).expect("static secret RegexSet compiles");
        let regexes = patterns
            .iter()
            .map(|p| Regex::new(p).expect("static secret Regex compiles"))
            .collect();

        CompiledSecrets {
            prefilter,
            regex_set,
            regexes,
        }
    })
}

/// Masks a secret literal showing at most 4 leading and 3 trailing characters.
pub fn redact_secret(secret: &str) -> String {
    let trimmed = secret.trim();
    let chars: Vec<char> = trimmed.chars().collect();
    let len = chars.len();
    if len <= 8 {
        return "[REDACTED]".to_string();
    }
    let prefix_len = std::cmp::min(4, len / 4);
    let suffix_len = std::cmp::min(3, len / 4);
    let prefix: String = chars[..prefix_len].iter().collect();
    let suffix: String = chars[len - suffix_len..].iter().collect();
    format!("{prefix}...{suffix}")
}

#[inline]
fn is_already_redacted(val: &str) -> bool {
    if val == "[REDACTED]" {
        return true;
    }
    if let Some((left, right)) = val.split_once("...") {
        let lchars = left.chars().count();
        let rchars = right.chars().count();
        return !right.contains("...") && (1..=4).contains(&lchars) && (1..=3).contains(&rchars);
    }
    false
}

#[inline]
fn is_placeholder_or_env_ref(val: &str) -> bool {
    let trimmed = val.trim();
    if trimmed.starts_with("${")
        || trimmed.starts_with('$')
        || trimmed.starts_with("os.environ")
        || trimmed.starts_with('<')
        || is_already_redacted(trimmed)
    {
        return true;
    }
    matches!(
        trimmed.to_ascii_uppercase().as_str(),
        "OPENAI_API_KEY"
            | "DB_PASSWORD"
            | "API_KEY"
            | "SECRET_KEY"
            | "CLIENT_SECRET"
            | "AWS_ACCESS_KEY_ID"
            | "AWS_SECRET_ACCESS_KEY"
            | "JWT_SECRET"
            | "AUTH_TOKEN"
            | "DATABASE_URL"
    )
}

#[inline]
fn is_valid_ssn(candidate: &str) -> bool {
    let bytes = candidate.as_bytes();
    if bytes.len() != 11 || bytes[3] != b'-' || bytes[6] != b'-' {
        return false;
    }
    let area = &candidate[0..3];
    let group = &candidate[4..6];
    let serial = &candidate[7..11];
    area != "000" && area != "666" && !area.starts_with('9') && group != "00" && serial != "0000"
}

#[inline]
fn is_aws_secret_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'/' || b == b'+' || b == b'='
}

pub(crate) fn scan_raw_secret_spans(prompt: &str) -> Vec<RawSecretSpan> {
    if prompt.trim().is_empty() {
        return Vec::new();
    }

    let engine = compiled_secrets();
    if !engine.prefilter.is_match(prompt) {
        return Vec::new();
    }

    let set_matches = engine.regex_set.matches(prompt);
    if !set_matches.matched_any() {
        return Vec::new();
    }

    let mut raw_spans: Vec<RawSecretSpan> = Vec::new();
    for idx in set_matches.iter() {
        let spec = &SPECS[idx];
        let re = &engine.regexes[idx];
        for caps in re.captures_iter(prompt) {
            let Some(full) = caps.get(0) else { continue };
            if spec.trailing_token_guard {
                let ends_with_quote = full.as_str().ends_with('"') || full.as_str().ends_with('\'');
                if !ends_with_quote {
                    if let Some(&next_b) = prompt.as_bytes().get(full.end()) {
                        if is_aws_secret_char(next_b) {
                            continue;
                        }
                    }
                }
            }
            let Some(target) = caps.get(spec.capture_group).or(Some(full)) else {
                continue;
            };
            let trimmed = target.as_str().trim();
            if trimmed.is_empty() || is_placeholder_or_env_ref(trimmed) {
                continue;
            }
            if spec.ssn_validate && !is_valid_ssn(trimmed) {
                continue;
            }

            raw_spans.push(RawSecretSpan {
                finding_type: spec.finding_type,
                description: spec.description,
                priority: spec.priority,
                byte_start: target.start(),
                byte_end: target.end(),
                matched_text: trimmed.to_string(),
            });
        }
    }

    raw_spans
}

/// Scans `prompt` for deterministic sensitive credential and PII patterns.
pub fn scan_sensitive_data_items(prompt: &str) -> Vec<SecretFinding> {
    let raw = scan_raw_secret_spans(prompt);
    if raw.is_empty() {
        return Vec::new();
    }

    let mut seen: HashSet<String> = HashSet::with_capacity(raw.len());
    let mut findings: Vec<SecretFinding> = Vec::with_capacity(raw.len());

    for span in raw {
        if seen.contains(&span.matched_text) {
            continue;
        }
        seen.insert(span.matched_text.clone());
        let char_start = byte_to_char_offset(prompt, span.byte_start);
        let char_end = byte_to_char_offset(prompt, span.byte_end);
        findings.push(SecretFinding {
            finding_type: span.finding_type.to_string(),
            description: span.description.to_string(),
            redacted: redact_secret(&span.matched_text),
            byte_start: span.byte_start,
            byte_end: span.byte_end,
            char_start,
            char_end,
            verification_status: "unverified_syntactic_pattern".to_string(),
        });
    }

    findings
}
