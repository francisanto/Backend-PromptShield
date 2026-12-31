use rayon::prelude::*;

use crate::patterns::scan_patterns;
use crate::redaction::redact_prompt_text;
use crate::types::BatchScanItem;
use crate::validation::validate_prompt_text;

pub const PARALLEL_BATCH_THRESHOLD: usize = 128;

fn scan_single_batch_item(index: usize, prompt: &str, max_bytes: Option<usize>) -> BatchScanItem {
    let validation = validate_prompt_text(prompt, max_bytes);
    if !validation.valid {
        return BatchScanItem {
            index,
            valid: false,
            detected: false,
            findings_count: 0,
            findings: Vec::new(),
            masked_text: prompt.to_string(),
            pattern_categories: Vec::new(),
        };
    }

    let redaction = redact_prompt_text(prompt);
    let patterns = scan_patterns(prompt);

    BatchScanItem {
        index,
        valid: validation.valid,
        detected: redaction.findings_count > 0,
        findings_count: redaction.findings_count,
        findings: redaction.findings,
        masked_text: redaction.masked_text,
        pattern_categories: patterns.matched_categories,
    }
}

/// Scans a batch of prompts, automatically engaging Rayon parallel execution
/// when batch length meets `PARALLEL_BATCH_THRESHOLD` (or explicit `parallel` override).
pub fn scan_batch_prompts(
    prompts: &[String],
    max_bytes: Option<usize>,
    parallel: Option<bool>,
) -> Vec<BatchScanItem> {
    let use_parallel = parallel.unwrap_or(prompts.len() >= PARALLEL_BATCH_THRESHOLD);
    if use_parallel {
        prompts
            .par_iter()
            .enumerate()
            .map(|(idx, p)| scan_single_batch_item(idx, p, max_bytes))
            .collect()
    } else {
        prompts
            .iter()
            .enumerate()
            .map(|(idx, p)| scan_single_batch_item(idx, p, max_bytes))
            .collect()
    }
}
