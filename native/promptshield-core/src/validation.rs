use crate::errors::PromptShieldError;
use crate::types::ValidationReport;

pub const DEFAULT_MAX_PROMPT_BYTES: usize = 512 * 1024;

/// Converts a UTF-8 byte index inside `text` to a Unicode scalar character index.
#[inline]
pub fn byte_to_char_offset(text: &str, byte_idx: usize) -> usize {
    if text.is_ascii() {
        byte_idx.min(text.len())
    } else {
        text[..byte_idx.min(text.len())].chars().count()
    }
}

/// Validates prompt size, emptiness, null bytes, and disallowed control characters
/// without truncating or mutating the input prompt text.
pub fn validate_prompt_text(prompt: &str, max_bytes: Option<usize>) -> ValidationReport {
    let limit = max_bytes.unwrap_or(DEFAULT_MAX_PROMPT_BYTES);
    let byte_length = prompt.len();
    let is_empty = prompt.trim().is_empty();
    let char_length = prompt.chars().count();
    let word_count = prompt.split_whitespace().count();
    let line_count = if prompt.is_empty() {
        0
    } else {
        prompt.lines().count()
    };

    let mut has_null_byte = false;
    let mut control_char_count: usize = 0;

    for b in prompt.as_bytes() {
        if *b == 0 {
            has_null_byte = true;
            control_char_count += 1;
        } else if (*b < 0x20 && *b != b'\n' && *b != b'\r' && *b != b'\t') || *b == 0x7F {
            control_char_count += 1;
        }
    }

    let exceeds_max_bytes = byte_length > limit;
    let mut warnings: Vec<String> = Vec::new();
    if is_empty {
        warnings.push("Prompt is empty or whitespace-only.".to_string());
    }
    if has_null_byte {
        warnings.push("Prompt contains NUL byte(s).".to_string());
    }
    if control_char_count > 0 && !has_null_byte {
        warnings.push(format!(
            "Prompt contains {control_char_count} ASCII control character(s)."
        ));
    }
    if exceeds_max_bytes {
        warnings.push(format!(
            "Prompt size ({byte_length} bytes) exceeds limit ({limit} bytes)."
        ));
    }

    let valid = !is_empty && !has_null_byte && !exceeds_max_bytes;

    ValidationReport {
        valid,
        is_empty,
        byte_length,
        char_length,
        line_count,
        word_count,
        control_char_count,
        has_null_byte,
        exceeds_max_bytes,
        max_bytes: limit,
        warnings,
    }
}

/// Enforces strict input validation that fails fast with typed errors while never
/// embedding raw prompt text or secrets into error strings.
pub fn validate_prompt_strict(
    prompt: &str,
    max_bytes: Option<usize>,
) -> Result<ValidationReport, PromptShieldError> {
    let report = validate_prompt_text(prompt, max_bytes);
    if report.is_empty {
        return Err(PromptShieldError::EmptyInput);
    }
    if report.exceeds_max_bytes {
        return Err(PromptShieldError::InputTooLarge {
            size_bytes: report.byte_length,
            max_bytes: report.max_bytes,
        });
    }
    if report.has_null_byte {
        let offset = prompt.as_bytes().iter().position(|&b| b == 0).unwrap_or(0);
        return Err(PromptShieldError::InvalidControlCharacter {
            byte_offset: offset,
        });
    }
    Ok(report)
}
