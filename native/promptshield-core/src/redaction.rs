use std::collections::HashSet;

use crate::secrets::{redact_secret, scan_raw_secret_spans, RawSecretSpan};
use crate::types::{RedactionResult, SecretFinding};

/// Resolves overlapping spans by prioritizing higher specificity, longer matches,
/// and earlier starting byte offset, preserving UTF-8 character boundaries.
fn resolve_non_overlapping_spans(mut spans: Vec<RawSecretSpan>) -> (Vec<RawSecretSpan>, bool) {
    if spans.len() <= 1 {
        return (spans, false);
    }

    spans.sort_by(|a, b| {
        b.priority
            .cmp(&a.priority)
            .then_with(|| (b.byte_end - b.byte_start).cmp(&(a.byte_end - a.byte_start)))
            .then_with(|| a.byte_start.cmp(&b.byte_start))
    });

    let mut chosen: Vec<RawSecretSpan> = Vec::with_capacity(spans.len());
    let mut had_overlaps = false;

    for candidate in spans {
        let overlaps = chosen
            .iter()
            .any(|c| candidate.byte_start.max(c.byte_start) < candidate.byte_end.min(c.byte_end));
        if overlaps {
            had_overlaps = true;
            continue;
        }
        chosen.push(candidate);
    }

    chosen.sort_by_key(|s| s.byte_start);
    (chosen, had_overlaps)
}

/// Masks all sensitive spans in a single non-overlapping allocation pass while
/// preserving surrounding text, Unicode codepoints, and non-sensitive structure.
pub fn redact_prompt_text(prompt: &str) -> RedactionResult {
    if prompt.is_empty() {
        return RedactionResult {
            masked_text: String::new(),
            findings_count: 0,
            had_overlaps: false,
            findings: Vec::new(),
        };
    }

    let raw_spans = scan_raw_secret_spans(prompt);
    if raw_spans.is_empty() {
        return RedactionResult {
            masked_text: prompt.to_string(),
            findings_count: 0,
            had_overlaps: false,
            findings: Vec::new(),
        };
    }

    let (chosen, had_overlaps) = resolve_non_overlapping_spans(raw_spans);
    let is_ascii = prompt.is_ascii();
    let mut masked_text = String::with_capacity(prompt.len());
    let mut cursor: usize = 0;
    let mut char_cursor: usize = 0;
    let mut seen: HashSet<String> = HashSet::with_capacity(chosen.len());
    let mut findings: Vec<SecretFinding> = Vec::with_capacity(chosen.len());

    for span in &chosen {
        if span.byte_start > cursor {
            let chunk = &prompt[cursor..span.byte_start];
            masked_text.push_str(chunk);
            if !is_ascii {
                char_cursor += chunk.chars().count();
            }
        }
        let char_start = if is_ascii {
            span.byte_start
        } else {
            char_cursor
        };
        let match_chars = if is_ascii {
            span.byte_end - span.byte_start
        } else {
            prompt[span.byte_start..span.byte_end].chars().count()
        };
        let char_end = char_start + match_chars;
        if !is_ascii {
            char_cursor = char_end;
        }
        let redacted = redact_secret(&span.matched_text);
        masked_text.push_str(&redacted);
        cursor = span.byte_end;

        if !seen.contains(&span.matched_text) {
            seen.insert(span.matched_text.clone());
            findings.push(SecretFinding {
                finding_type: span.finding_type.to_string(),
                description: span.description.to_string(),
                redacted,
                byte_start: span.byte_start,
                byte_end: span.byte_end,
                char_start,
                char_end,
                verification_status: "unverified_syntactic_pattern".to_string(),
            });
        }
    }

    if cursor < prompt.len() {
        masked_text.push_str(&prompt[cursor..]);
    }

    RedactionResult {
        masked_text,
        findings_count: findings.len(),
        had_overlaps,
        findings,
    }
}
