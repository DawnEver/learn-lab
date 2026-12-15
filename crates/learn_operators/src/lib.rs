//! Pure-Rust inference for fitted surrogate response models and exported ONNX field operators.
//!
//! Training and validation live in the Python `learn_lab` package; this crate evaluates fitted
//! response state directly in Rust (Gaussian processes, Kriging variants, radial basis functions,
//! polynomials, polynomial chaos, power laws, Clough-Tocher interpolants, trees/forests, nearest
//! neighbors, multilayer perceptrons, ensembles/bags, and law-plus-residual composites) and runs
//! exported ONNX field operators through `tract-onnx` under the `onnx` feature.

pub mod chaos;
pub mod clough_tocher;
pub mod co_kriging;
pub mod coregionalised;
pub mod ensemble;
pub mod error;
#[cfg(feature = "onnx")]
#[deny(warnings, clippy::all, clippy::pedantic)]
pub mod field_leg;
pub mod gaussian_process;
pub mod gradient_enhanced;
pub mod law_residual;
pub mod model;
pub mod nearest_neighbors;
pub mod network;
#[cfg(feature = "onnx")]
pub mod onnx;
pub mod polynomial;
pub mod power_law;
pub mod radial_basis;
pub mod signature;
pub mod tree;

pub use error::OperatorError;
