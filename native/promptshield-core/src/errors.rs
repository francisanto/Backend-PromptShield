use std::fmt;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::PyErr;

/// Safe error type for PromptShield native security operations.
/// Error messages never embed raw prompt contents or secret credentials.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PromptShieldError {
    EmptyInput,
    InputTooLarge { size_bytes: usize, max_bytes: usize },
    InvalidControlCharacter { byte_offset: usize },
    RegexCompileError(String),
    InternalError(String),
}

impl fmt::Display for PromptShieldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => write!(f, "Prompt cannot be empty or whitespace-only."),
            Self::InputTooLarge {
                size_bytes,
                max_bytes,
            } => write!(
                f,
                "Prompt size ({size_bytes} bytes) exceeds maximum allowed limit ({max_bytes} bytes)."
            ),
            Self::InvalidControlCharacter { byte_offset } => write!(
                f,
                "Prompt contains disallowed control/null character at byte offset {byte_offset}."
            ),
            Self::RegexCompileError(msg) => write!(f, "Native pattern initialization failed: {msg}"),
            Self::InternalError(msg) => write!(f, "Native security engine error: {msg}"),
        }
    }
}

impl std::error::Error for PromptShieldError {}

impl From<PromptShieldError> for PyErr {
    fn from(err: PromptShieldError) -> Self {
        match err {
            PromptShieldError::EmptyInput
            | PromptShieldError::InputTooLarge { .. }
            | PromptShieldError::InvalidControlCharacter { .. } => {
                PyValueError::new_err(err.to_string())
            }
            PromptShieldError::RegexCompileError(_) | PromptShieldError::InternalError(_) => {
                PyRuntimeError::new_err(err.to_string())
            }
        }
    }
}
