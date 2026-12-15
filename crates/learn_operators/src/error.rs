//! Structured error type returned by surrogate inference kernels.

use std::error::Error;
use std::fmt;

/// Why a surrogate inference request could not be completed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OperatorError {
    /// A requested family, part, or mode is not implemented; names the capability and its door.
    Unsupported {
        /// What was requested.
        what: String,
        /// Where the capability would come from.
        door: &'static str,
    },
    /// A query coordinate lies outside the fitted design envelope.
    OutsideEnvelope(String),
    /// Malformed fitted state, incompatible dimensions, or non-finite inputs/outputs.
    Failed(String),
}

impl fmt::Display for OperatorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported { what, door } => {
                write!(f, "UNSUPPORTED: {what}; door: {door}")
            }
            Self::OutsideEnvelope(what) | Self::Failed(what) => f.write_str(what),
        }
    }
}

impl Error for OperatorError {}
