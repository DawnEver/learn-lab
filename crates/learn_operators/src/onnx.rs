//! One learned operator loaded from its ONNX artifact and run on f32 tensors.
//!
//! Each input's shape is declared when the operator is loaded; the outputs' shapes follow from the graph. A run
//! takes exactly the declared inputs, row-major, and returns every output flattened row-major.

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

pub use tract_onnx::prelude::InferenceModel;
use tract_onnx::prelude::{
    DatumType, Framework, InferenceFact, InferenceModelExt, IntoRunnable, Tensor,
    TypedRunnableModel, tvec,
};
use tract_onnx::tract_hir::infer::Factoid;

/// Named inference execution device for ONNX learned operators.
///
/// Today `tract-onnx` runs pure-Rust `Cpu` `f32` inference; any other device refuses UNSUPPORTED naming
/// [`UNSUPPORTED_DEVICE_DOOR`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InferenceDevice {
    /// Pure-Rust CPU execution through `tract-onnx`.
    Cpu,
}

/// The door of a non-CPU inference device request.
pub const UNSUPPORTED_DEVICE_DOOR: &str = "tract-onnx runs cpu f32 inference today; select device = \"cpu\" or enable the ort/openvino backend option";

impl InferenceDevice {
    /// Parse a named device token (`"cpu"`, case-insensitive); any other device refuses UNSUPPORTED by name.
    ///
    /// # Errors
    /// [`LearnedError::UnsupportedDevice`] for any device other than `"cpu"`.
    pub fn parse(name: &str) -> Result<Self, LearnedError> {
        if name.trim().eq_ignore_ascii_case("cpu") {
            Ok(Self::Cpu)
        } else {
            Err(LearnedError::UnsupportedDevice {
                device: name.to_owned(),
                door: UNSUPPORTED_DEVICE_DOOR,
            })
        }
    }

    /// Canonical lowercase device name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
        }
    }
}

/// Why a learned operator could not be loaded or run.
#[derive(Debug, Clone, PartialEq)]
pub enum LearnedError {
    /// The artifact file could not be read; raised by the edge that reads it (this crate takes bytes, never a path).
    Missing {
        /// The artifact path.
        path: PathBuf,
        /// The read error.
        why: String,
    },
    /// The bytes are not an ONNX model tract can read.
    NotOnnx(String),
    /// The graph does not type or optimize under the declared input shapes.
    Graph(String),
    /// A run's inputs differ from the declared ones.
    Shape {
        /// What differs.
        what: String,
    },
    /// Inference itself failed.
    Inference(String),
    /// The graph holds an operator tract does not implement (UNSUPPORTED by name).
    UnsupportedOp {
        /// The ONNX `op_type`.
        op: String,
        /// Where the capability would come from.
        door: &'static str,
    },
    /// A graph input or output is not f32, the one element type a learned operator exchanges.
    Dtype {
        /// Which tensor and its element type.
        what: String,
    },
    /// A requested inference device is not implemented by the active backend.
    UnsupportedDevice {
        /// Requested device name (for example `"gpu"`, `"cuda"`, `"openvino"`).
        device: String,
        /// Where the capability would come from.
        door: &'static str,
    },
}

/// The door of an ONNX operator tract lacks: the op requested upstream, or the `ort` backend named as a later
/// option.
pub const UNSUPPORTED_OP_DOOR: &str =
    "request the operator from tract (tract-onnx), or select the ort backend option";

impl fmt::Display for LearnedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing { path, why } => {
                write!(f, "learned operator artifact {}: {why}", path.display())
            }
            Self::NotOnnx(why) => {
                write!(f, "learned operator artifact is not an ONNX model: {why}")
            }
            Self::Graph(why) => write!(
                f,
                "learned operator graph under its declared input shapes: {why}"
            ),
            Self::Shape { what } => write!(f, "learned operator inputs: {what}"),
            Self::Inference(why) => write!(f, "learned operator inference: {why}"),
            Self::UnsupportedOp { op, door } => write!(
                f,
                "UNSUPPORTED: the ONNX operator {op} is not implemented by tract; door: {door}"
            ),
            Self::Dtype { what } => write!(f, "learned operator element type: {what}"),
            Self::UnsupportedDevice { device, door } => write!(
                f,
                "UNSUPPORTED: inference device {device:?} is not implemented; door: {door}"
            ),
        }
    }
}

impl std::error::Error for LearnedError {}

/// A learned field operator, optimized and ready to run.
#[derive(Debug)]
pub struct LearnedOperator {
    plan: Arc<TypedRunnableModel>,
    inputs: Vec<Vec<usize>>,
    outputs: Vec<Vec<usize>>,
    device: InferenceDevice,
}

impl LearnedOperator {
    /// The operator in the ONNX `bytes`, with each input's declared shape, targeting CPU `f32`.
    ///
    /// # Errors
    /// [`LearnedError::NotOnnx`] for bytes tract cannot read as ONNX, then every [`Self::from_model`] refusal.
    pub fn from_bytes(bytes: &[u8], inputs: &[Vec<usize>]) -> Result<Self, LearnedError> {
        Self::from_bytes_on_device(bytes, inputs, "cpu")
    }

    /// The operator in the ONNX `bytes` on named `device` (`"cpu"` today; other devices refuse UNSUPPORTED).
    ///
    /// # Errors
    /// [`LearnedError::UnsupportedDevice`] for any device other than `"cpu"`, then [`Self::from_model`] refusals.
    pub fn from_bytes_on_device(
        bytes: &[u8],
        inputs: &[Vec<usize>],
        device: &str,
    ) -> Result<Self, LearnedError> {
        let parsed_device = InferenceDevice::parse(device)?;
        let model = tract_onnx::onnx()
            .model_for_read(&mut &bytes[..])
            .map_err(|why| LearnedError::NotOnnx(format!("{why:#}")))?;
        let mut op = Self::from_model(model, inputs)?;
        op.device = parsed_device;
        Ok(op)
    }

    /// The named execution device this operator runs on.
    #[must_use]
    pub const fn device(&self) -> InferenceDevice {
        self.device
    }

    /// The operator of a parsed ONNX `model`, each input fixed to its declared f32 shape, then typed, optimized and
    /// planned.
    ///
    /// # Errors
    /// [`LearnedError::Shape`] for a declared input count unlike the graph's, [`LearnedError::UnsupportedOp`] for an
    /// operator tract does not implement, [`LearnedError::Dtype`] for a graph input or output that is not f32,
    /// [`LearnedError::Graph`] for a graph that does not type, optimize or plan under the declared shapes.
    pub fn from_model(
        mut model: InferenceModel,
        inputs: &[Vec<usize>],
    ) -> Result<Self, LearnedError> {
        let graph_inputs = model.inputs.len();
        if graph_inputs != inputs.len() {
            return Err(LearnedError::Shape {
                what: format!(
                    "{} declared shapes for a graph of {graph_inputs} inputs",
                    inputs.len()
                ),
            });
        }
        if let Some(op) = model.nodes().iter().find_map(|node| {
            node.op
                .name()
                .strip_prefix("Unimplemented(")
                .and_then(|rest| rest.strip_suffix(')'))
                .map(str::to_owned)
        }) {
            return Err(LearnedError::UnsupportedOp {
                op,
                door: UNSUPPORTED_OP_DOOR,
            });
        }
        for slot in 0..graph_inputs {
            let declared = model
                .input_fact(slot)
                .map_err(|why| LearnedError::Graph(format!("{why:#}")))?
                .datum_type
                .concretize();
            if let Some(dt) = declared.filter(|dt| *dt != DatumType::F32) {
                return Err(LearnedError::Dtype {
                    what: format!("input {slot} is {dt:?}, not F32"),
                });
            }
        }
        for (slot, shape) in inputs.iter().enumerate() {
            model = model
                .with_input_fact(slot, InferenceFact::dt_shape(DatumType::F32, shape))
                .map_err(|why| LearnedError::Graph(format!("{why:#}")))?;
        }
        let typed = model
            .into_optimized()
            .map_err(|why| LearnedError::Graph(format!("{why:#}")))?;
        let mut outputs = Vec::new();
        for outlet in typed
            .output_outlets()
            .map_err(|why| LearnedError::Graph(format!("{why:#}")))?
        {
            let fact = typed
                .outlet_fact(*outlet)
                .map_err(|why| LearnedError::Graph(format!("{why:#}")))?;
            if fact.datum_type != DatumType::F32 {
                return Err(LearnedError::Dtype {
                    what: format!("output {outlet:?} is {:?}, not F32", fact.datum_type),
                });
            }
            let shape = fact.shape.as_concrete().ok_or_else(|| {
                LearnedError::Graph(format!(
                    "output {outlet:?} has a symbolic shape under the declared inputs"
                ))
            })?;
            outputs.push(shape.to_vec());
        }
        let plan = typed
            .into_runnable()
            .map_err(|why| LearnedError::Graph(format!("{why:#}")))?;
        Ok(Self {
            plan,
            inputs: inputs.to_vec(),
            outputs,
            device: InferenceDevice::Cpu,
        })
    }

    /// Each output's shape.
    #[must_use]
    pub fn output_shapes(&self) -> &[Vec<usize>] {
        &self.outputs
    }

    /// Every output, row-major, for the declared inputs `values` (each row-major).
    ///
    /// # Errors
    /// [`LearnedError::Shape`] for an input count or length unlike the declared shapes,
    /// [`LearnedError::Inference`] when the run fails.
    pub fn run(&self, values: &[&[f32]]) -> Result<Vec<Vec<f32>>, LearnedError> {
        if values.len() != self.inputs.len() {
            return Err(LearnedError::Shape {
                what: format!(
                    "{} inputs given, {} declared",
                    values.len(),
                    self.inputs.len()
                ),
            });
        }
        let mut tensors = tvec!();
        for (slot, (shape, value)) in self.inputs.iter().zip(values).enumerate() {
            let tensor = Tensor::from_shape(shape, value).map_err(|_| LearnedError::Shape {
                what: format!(
                    "input {slot} holds {} values, its declared shape {shape:?} needs {}",
                    value.len(),
                    shape.iter().product::<usize>()
                ),
            })?;
            tensors.push(tensor.into());
        }
        let outputs = self
            .plan
            .run(tensors)
            .map_err(|why| LearnedError::Inference(format!("{why:#}")))?;
        outputs
            .iter()
            .map(|output| {
                output
                    .to_plain_array_view::<f32>()
                    .map(|view| view.iter().copied().collect())
                    .map_err(|why| LearnedError::Inference(format!("{why:#}")))
            })
            .collect()
    }
}

#[cfg(test)]
#[path = "onnx_tests.rs"]
mod tests;
