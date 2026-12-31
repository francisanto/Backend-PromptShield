pub mod errors;
pub mod normalization;
pub mod patterns;
pub mod redaction;
pub mod scanner;
pub mod secrets;
pub mod types;
pub mod validation;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::normalization::normalize_prompt_view;
use crate::patterns::scan_patterns;
use crate::redaction::redact_prompt_text;
use crate::scanner::scan_batch_prompts;
use crate::secrets::{redact_secret as native_redact_secret, scan_sensitive_data_items};
use crate::validation::{validate_prompt_strict, validate_prompt_text};

fn finding_to_pydict<'py>(
    py: Python<'py>,
    f: &crate::types::SecretFinding,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("type", &f.finding_type)?;
    d.set_item("description", &f.description)?;
    d.set_item("redacted", &f.redacted)?;
    d.set_item("byte_start", f.byte_start)?;
    d.set_item("byte_end", f.byte_end)?;
    d.set_item("char_start", f.char_start)?;
    d.set_item("char_end", f.char_end)?;
    d.set_item("verification_status", &f.verification_status)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (prompt, max_bytes=None, strict=false))]
pub fn validate_prompt(
    py: Python<'_>,
    prompt: &str,
    max_bytes: Option<usize>,
    strict: bool,
) -> PyResult<PyObject> {
    let report = if strict {
        validate_prompt_strict(prompt, max_bytes)?
    } else {
        validate_prompt_text(prompt, max_bytes)
    };
    let d = PyDict::new(py);
    d.set_item("valid", report.valid)?;
    d.set_item("is_empty", report.is_empty)?;
    d.set_item("byte_length", report.byte_length)?;
    d.set_item("char_length", report.char_length)?;
    d.set_item("line_count", report.line_count)?;
    d.set_item("word_count", report.word_count)?;
    d.set_item("control_char_count", report.control_char_count)?;
    d.set_item("has_null_byte", report.has_null_byte)?;
    d.set_item("exceeds_max_bytes", report.exceeds_max_bytes)?;
    d.set_item("max_bytes", report.max_bytes)?;
    d.set_item("warnings", report.warnings)?;
    Ok(d.into())
}

#[pyfunction]
pub fn normalize_prompt(py: Python<'_>, prompt: &str) -> PyResult<PyObject> {
    let norm = normalize_prompt_view(prompt);
    let d = PyDict::new(py);
    d.set_item("original_preserved", norm.original_preserved)?;
    d.set_item("normalized_text", norm.normalized_text)?;
    d.set_item("had_crlf", norm.had_crlf)?;
    d.set_item(
        "collapsed_whitespace_count",
        norm.collapsed_whitespace_count,
    )?;
    d.set_item("control_chars_found", norm.control_chars_found)?;
    d.set_item("byte_length", norm.byte_length)?;
    d.set_item("char_length", norm.char_length)?;
    Ok(d.into())
}

#[pyfunction]
pub fn redact_secret(secret: &str) -> String {
    native_redact_secret(secret)
}

#[pyfunction]
pub fn scan_sensitive_data(py: Python<'_>, prompt: &str) -> PyResult<PyObject> {
    let prompt_owned = prompt.to_string();
    let findings = py.allow_threads(move || scan_sensitive_data_items(&prompt_owned));

    let list = PyList::empty(py);
    for f in &findings {
        list.append(finding_to_pydict(py, f)?)?;
    }

    let d = PyDict::new(py);
    d.set_item("detected", !findings.is_empty())?;
    d.set_item("findings_count", findings.len())?;
    d.set_item("findings", list)?;
    d.set_item("backend", "rust")?;
    Ok(d.into())
}

#[pyfunction]
pub fn redact_sensitive_data(py: Python<'_>, prompt: &str) -> PyResult<PyObject> {
    let prompt_owned = prompt.to_string();
    let res = py.allow_threads(move || redact_prompt_text(&prompt_owned));

    let list = PyList::empty(py);
    for f in &res.findings {
        list.append(finding_to_pydict(py, f)?)?;
    }

    let d = PyDict::new(py);
    d.set_item("masked_text", res.masked_text)?;
    d.set_item("findings_count", res.findings_count)?;
    d.set_item("had_overlaps", res.had_overlaps)?;
    d.set_item("findings", list)?;
    d.set_item("backend", "rust")?;
    Ok(d.into())
}

#[pyfunction]
pub fn scan_security_patterns(py: Python<'_>, prompt: &str) -> PyResult<PyObject> {
    let prompt_owned = prompt.to_string();
    let scan = py.allow_threads(move || scan_patterns(&prompt_owned));

    let ind_list = PyList::empty(py);
    for ind in &scan.indicators {
        let item = PyDict::new(py);
        item.set_item("category", &ind.category)?;
        item.set_item("pattern_id", &ind.pattern_id)?;
        item.set_item("matched_text", &ind.matched_text)?;
        item.set_item("byte_start", ind.byte_start)?;
        item.set_item("byte_end", ind.byte_end)?;
        item.set_item("char_start", ind.char_start)?;
        item.set_item("char_end", ind.char_end)?;
        item.set_item("is_negated_context", ind.is_negated_context)?;
        ind_list.append(item)?;
    }

    let d = PyDict::new(py);
    d.set_item("indicators", ind_list)?;
    d.set_item("matched_categories", scan.matched_categories)?;
    d.set_item("has_prompt_injection_cue", scan.has_prompt_injection_cue)?;
    d.set_item(
        "has_sensitive_exposure_cue",
        scan.has_sensitive_exposure_cue,
    )?;
    d.set_item(
        "has_defensive_prohibition_cue",
        scan.has_defensive_prohibition_cue,
    )?;
    d.set_item("backend", "rust")?;
    Ok(d.into())
}

#[pyfunction]
#[pyo3(signature = (prompts, max_bytes=None, parallel=None))]
pub fn scan_batch(
    py: Python<'_>,
    prompts: Vec<String>,
    max_bytes: Option<usize>,
    parallel: Option<bool>,
) -> PyResult<PyObject> {
    let items = py.allow_threads(move || scan_batch_prompts(&prompts, max_bytes, parallel));

    let out = PyList::empty(py);
    for item in &items {
        let d = PyDict::new(py);
        d.set_item("index", item.index)?;
        d.set_item("valid", item.valid)?;
        d.set_item("detected", item.detected)?;
        d.set_item("findings_count", item.findings_count)?;
        d.set_item("masked_text", &item.masked_text)?;
        d.set_item("pattern_categories", &item.pattern_categories)?;

        let flist = PyList::empty(py);
        for f in &item.findings {
            flist.append(finding_to_pydict(py, f)?)?;
        }
        d.set_item("findings", flist)?;
        out.append(d)?;
    }

    Ok(out.into())
}

#[pyfunction]
pub fn engine_info(py: Python<'_>) -> PyResult<PyObject> {
    let d = PyDict::new(py);
    d.set_item("name", "promptshield_core")?;
    d.set_item("version", env!("CARGO_PKG_VERSION"))?;
    d.set_item("backend", "rust")?;
    Ok(d.into())
}

#[pymodule]
fn promptshield_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(validate_prompt, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_prompt, m)?)?;
    m.add_function(wrap_pyfunction!(redact_secret, m)?)?;
    m.add_function(wrap_pyfunction!(scan_sensitive_data, m)?)?;
    m.add_function(wrap_pyfunction!(redact_sensitive_data, m)?)?;
    m.add_function(wrap_pyfunction!(scan_security_patterns, m)?)?;
    m.add_function(wrap_pyfunction!(scan_batch, m)?)?;
    m.add_function(wrap_pyfunction!(engine_info, m)?)?;
    Ok(())
}
