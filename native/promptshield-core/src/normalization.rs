use crate::types::NormalizedPrompt;

/// Produces a deterministic inspection view of whitespace/CRLF normalization
/// while leaving the original prompt untouched for ML vectorizers.
pub fn normalize_prompt_view(prompt: &str) -> NormalizedPrompt {
    let had_crlf = prompt.contains("\r\n");
    let mut normalized = String::with_capacity(prompt.len());
    let mut collapsed_whitespace_count: usize = 0;
    let mut control_chars_found: usize = 0;

    let chars = prompt.chars().peekable();
    let mut prev_space = false;

    for ch in chars {
        if ch == '\r' {
            continue;
        }
        if (ch as u32) < 0x20 && ch != '\n' && ch != '\t' || (ch as u32) == 0x7F {
            control_chars_found += 1;
            continue;
        }
        if ch == ' ' || ch == '\t' {
            if prev_space {
                collapsed_whitespace_count += 1;
                continue;
            }
            normalized.push(' ');
            prev_space = true;
        } else {
            normalized.push(ch);
            prev_space = false;
        }
    }

    let trimmed = normalized.trim();
    let normalized_text = trimmed.to_string();
    let byte_length = normalized_text.len();
    let char_length = normalized_text.chars().count();

    NormalizedPrompt {
        original_preserved: true,
        normalized_text,
        had_crlf,
        collapsed_whitespace_count,
        control_chars_found,
        byte_length,
        char_length,
    }
}
