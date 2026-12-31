use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ValidationReport {
    pub valid: bool,
    pub is_empty: bool,
    pub byte_length: usize,
    pub char_length: usize,
    pub line_count: usize,
    pub word_count: usize,
    pub control_char_count: usize,
    pub has_null_byte: bool,
    pub exceeds_max_bytes: bool,
    pub max_bytes: usize,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NormalizedPrompt {
    pub original_preserved: bool,
    pub normalized_text: String,
    pub had_crlf: bool,
    pub collapsed_whitespace_count: usize,
    pub control_chars_found: usize,
    pub byte_length: usize,
    pub char_length: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SecretFinding {
    #[serde(rename = "type")]
    pub finding_type: String,
    pub description: String,
    pub redacted: String,
    pub byte_start: usize,
    pub byte_end: usize,
    pub char_start: usize,
    pub char_end: usize,
    pub verification_status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RedactionResult {
    pub masked_text: String,
    pub findings_count: usize,
    pub had_overlaps: bool,
    pub findings: Vec<SecretFinding>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PatternIndicator {
    pub category: String,
    pub pattern_id: String,
    pub matched_text: String,
    pub byte_start: usize,
    pub byte_end: usize,
    pub char_start: usize,
    pub char_end: usize,
    pub is_negated_context: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SecurityPatternScan {
    pub indicators: Vec<PatternIndicator>,
    pub matched_categories: Vec<String>,
    pub has_prompt_injection_cue: bool,
    pub has_sensitive_exposure_cue: bool,
    pub has_defensive_prohibition_cue: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BatchScanItem {
    pub index: usize,
    pub valid: bool,
    pub detected: bool,
    pub findings_count: usize,
    pub findings: Vec<SecretFinding>,
    pub masked_text: String,
    pub pattern_categories: Vec<String>,
}
