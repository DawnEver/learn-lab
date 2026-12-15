//! Learned field leg: two learn-lab ONNX artifacts (`field` raster + `torque`) behind fitted-envelope admission
//! (`HI-013`, `HN-097`).
//!
//! Enforces the fitted design envelope via [`crate::signature::Signature`] BEFORE any ONNX inference runs:
//! out-of-envelope designs, non-finite coordinates, or wrong input order refuse by name without evaluating either
//! artifact. Inside the envelope, both ONNX operators execute through [`LearnedOperator`] (`tract-onnx` CPU `f32`
//! today; other devices refuse `UnsupportedDevice` naming `UNSUPPORTED_DEVICE_DOOR`).

use std::fmt;

use super::onnx::{InferenceDevice, InferenceModel, LearnedError, LearnedOperator};
use crate::signature::{Input, Signature};

#[cfg(test)]
#[path = "field_leg_tests.rs"]
mod tests;

/// Owned bound on one design variable of a learned field leg's fitted envelope.
#[derive(Clone, Debug, PartialEq)]
pub struct EnvelopeBound {
    /// Declared design input name.
    pub name: String,
    /// Inclusive lower bound of the fitted envelope.
    pub lower: f64,
    /// Inclusive upper bound of the fitted envelope.
    pub upper: f64,
}

/// Complete declaration of a two-artifact (`field` raster + `torque`) learned field leg.
#[derive(Clone, Debug, PartialEq)]
pub struct FieldLegSpec {
    /// Ordered design inputs and their closed fitted-envelope bounds.
    pub envelope: Vec<EnvelopeBound>,
    /// Declared `f32` tensor shapes for the field ONNX artifact's inputs.
    pub field_input_shapes: Vec<Vec<usize>>,
    /// Declared `f32` tensor shapes for the torque ONNX artifact's inputs.
    pub torque_input_shapes: Vec<Vec<usize>>,
    /// Target execution device (`"cpu"` today; any other refuses UNSUPPORTED).
    pub device: String,
}

/// Flattened `f32` raster field and torque tensors returned by [`LearnedFieldLeg::evaluate`].
#[derive(Clone, Debug, PartialEq)]
pub struct LearnedFieldResult {
    /// Raster field outputs (row-major `f32` per graph output).
    pub field_outputs: Vec<Vec<f32>>,
    /// Concrete shapes of `field_outputs`.
    pub field_shapes: Vec<Vec<usize>>,
    /// Torque outputs (row-major `f32` per graph output).
    pub torque_outputs: Vec<Vec<f32>>,
    /// Concrete shapes of `torque_outputs`.
    pub torque_shapes: Vec<Vec<usize>>,
}

/// Why loading or evaluating a [`LearnedFieldLeg`] failed.
#[derive(Clone, Debug, PartialEq)]
pub enum FieldLegError {
    /// Malformed envelope declaration, query order mismatch, or out-of-envelope design point.
    Envelope(String),
    /// Error from loading or running the field ONNX operator.
    Field(LearnedError),
    /// Error from loading or running the torque ONNX operator.
    Torque(LearnedError),
    /// Inference produced a non-finite output value.
    NonFiniteOutput {
        /// Which artifact (`"field"` or `"torque"`).
        artifact: &'static str,
        /// Output slot index.
        output: usize,
    },
}

impl fmt::Display for FieldLegError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Envelope(why) => f.write_str(why),
            Self::Field(err) => write!(f, "learned field artifact: {err}"),
            Self::Torque(err) => write!(f, "learned torque artifact: {err}"),
            Self::NonFiniteOutput { artifact, output } => write!(
                f,
                "learned {artifact} artifact output {output} contained a non-finite value"
            ),
        }
    }
}

impl std::error::Error for FieldLegError {}

/// Two compiled ONNX artifacts (`field` raster + `torque`) guarded by their fitted design envelope.
#[derive(Debug)]
pub struct LearnedFieldLeg {
    envelope: Vec<EnvelopeBound>,
    field: LearnedOperator,
    torque: LearnedOperator,
}

impl LearnedFieldLeg {
    /// Load and validate a learned field leg from serialized ONNX bytes for both artifacts on `spec.device`.
    ///
    /// # Errors
    /// [`FieldLegError::Envelope`] for an invalid or empty envelope; [`FieldLegError::Field`] /
    /// [`FieldLegError::Torque`] for unsupported devices, invalid ONNX bytes, or shape/dtype/op errors.
    pub fn from_bytes(
        field_onnx: &[u8],
        torque_onnx: &[u8],
        spec: &FieldLegSpec,
    ) -> Result<Self, FieldLegError> {
        validate_envelope(&spec.envelope)?;
        let field = LearnedOperator::from_bytes_on_device(
            field_onnx,
            &spec.field_input_shapes,
            &spec.device,
        )
        .map_err(FieldLegError::Field)?;
        let torque = LearnedOperator::from_bytes_on_device(
            torque_onnx,
            &spec.torque_input_shapes,
            &spec.device,
        )
        .map_err(FieldLegError::Torque)?;
        Ok(Self {
            envelope: spec.envelope.clone(),
            field,
            torque,
        })
    }

    /// Build a learned field leg from pre-parsed ONNX [`InferenceModel`]s on `spec.device`.
    ///
    /// # Errors
    /// As [`Self::from_bytes`].
    pub fn from_models(
        field_model: InferenceModel,
        torque_model: InferenceModel,
        spec: &FieldLegSpec,
    ) -> Result<Self, FieldLegError> {
        validate_envelope(&spec.envelope)?;
        let _ = InferenceDevice::parse(&spec.device).map_err(FieldLegError::Field)?;
        let field = LearnedOperator::from_model(field_model, &spec.field_input_shapes)
            .map_err(FieldLegError::Field)?;
        let torque = LearnedOperator::from_model(torque_model, &spec.torque_input_shapes)
            .map_err(FieldLegError::Torque)?;
        Ok(Self {
            envelope: spec.envelope.clone(),
            field,
            torque,
        })
    }

    /// Execution device of both compiled operators.
    #[must_use]
    pub const fn device(&self) -> InferenceDevice {
        self.field.device()
    }

    /// Verify that `design_values` (in `design_names` order) sit inside the fitted design envelope, then run both
    /// the field raster and torque ONNX operators.
    ///
    /// # Errors
    /// [`FieldLegError::Envelope`] if any design coordinate is missing, misordered, non-finite, or outside its closed
    /// `[lower, upper]` envelope (neither ONNX model is invoked); [`FieldLegError::Field`] /
    /// [`FieldLegError::Torque`] for input tensor shape or inference failures; [`FieldLegError::NonFiniteOutput`] if
    /// an output contains `NaN` or `Inf`.
    pub fn evaluate(
        &self,
        design_names: &[&str],
        design_values: &[f64],
        field_inputs: &[&[f32]],
        torque_inputs: &[&[f32]],
    ) -> Result<LearnedFieldResult, FieldLegError> {
        let borrowed: Vec<Input<'_>> = self
            .envelope
            .iter()
            .map(|b| Input {
                name: b.name.as_str(),
                lower: b.lower,
                upper: b.upper,
            })
            .collect();
        let signature = Signature {
            inputs: &borrowed,
            outputs: &["field", "torque"],
        };
        signature
            .check_query(design_names, design_values)
            .map_err(FieldLegError::Envelope)?;

        let field_outputs = self.field.run(field_inputs).map_err(FieldLegError::Field)?;
        check_finite("field", &field_outputs)?;
        let torque_outputs = self
            .torque
            .run(torque_inputs)
            .map_err(FieldLegError::Torque)?;
        check_finite("torque", &torque_outputs)?;

        Ok(LearnedFieldResult {
            field_outputs,
            field_shapes: self.field.output_shapes().to_vec(),
            torque_outputs,
            torque_shapes: self.torque.output_shapes().to_vec(),
        })
    }
}

fn validate_envelope(envelope: &[EnvelopeBound]) -> Result<(), FieldLegError> {
    let borrowed: Vec<Input<'_>> = envelope
        .iter()
        .map(|b| Input {
            name: b.name.as_str(),
            lower: b.lower,
            upper: b.upper,
        })
        .collect();
    let signature = Signature {
        inputs: &borrowed,
        outputs: &["field", "torque"],
    };
    signature
        .bind(&borrowed, &["field", "torque"])
        .map_err(FieldLegError::Envelope)
}

fn check_finite(artifact: &'static str, outputs: &[Vec<f32>]) -> Result<(), FieldLegError> {
    for (idx, values) in outputs.iter().enumerate() {
        if values.iter().any(|v| !v.is_finite()) {
            return Err(FieldLegError::NonFiniteOutput {
                artifact,
                output: idx,
            });
        }
    }
    Ok(())
}
