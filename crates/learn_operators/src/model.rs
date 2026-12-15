//! One fitted learned response model of any native family, and its one batched prediction.
//!
//! A [`Model`] is learn-lab's family name (`learn_lab.artifact.FAMILIES`, the registry's response names) and its
//! fitted state, owned; [`predict`] dispatches it to its family kernel in this module's siblings. A composite (an
//! ensemble or bag of members, a law with a learned residual) holds its parts as models and evaluates each by its own
//! kernel. A part a family does not give is [`OperatorError::Unsupported`] naming the family and the door.

use super::gaussian_process::{self, Prediction};
use super::{
    chaos, clough_tocher, co_kriging, coregionalised, ensemble, gradient_enhanced, law_residual,
    nearest_neighbors, network, polynomial, power_law, radial_basis, tree,
};
use crate::OperatorError;

/// Where a family's or a part's missing inference lands.
pub const DOOR: &str = "its inference lands in learn_operators (crates/learn_operators/src)";

/// One fitted Gaussian-process column: learn-lab's `(family, theta, lower, alpha, level, scale)`.
pub struct ProcessColumn {
    pub family: String,
    pub theta: Vec<f64>,
    pub lower: Vec<Vec<f64>>,
    pub alpha: Vec<f64>,
    pub level: f64,
    pub scale: f64,
}

/// A fitted Gaussian process over its own training rows.
pub struct Process {
    pub training: Vec<Vec<f64>>,
    pub columns: Vec<ProcessColumn>,
}

impl Process {
    fn columns(&self) -> Vec<gaussian_process::Column<'_>> {
        self.columns
            .iter()
            .map(|c| gaussian_process::Column {
                family: &c.family,
                theta: &c.theta,
                lower: &c.lower,
                alpha: &c.alpha,
                level: c.level,
                scale: c.scale,
            })
            .collect()
    }

    fn borrowed(&self) -> co_kriging::Process<'_> {
        co_kriging::Process {
            training: &self.training,
            columns: self.columns(),
        }
    }
}

/// One fitted gradient-enhanced column: `(theta, lower, alpha, level, scale)`.
pub struct EnhancedColumn {
    pub theta: Vec<f64>,
    pub lower: Vec<Vec<f64>>,
    pub alpha: Vec<f64>,
    pub level: f64,
    pub scale: f64,
}

/// One output's co-Kriging step to the next level: `(scale, offset)` and its discrepancy process.
pub struct Step {
    pub scale: f64,
    pub offset: f64,
    pub discrepancy: Process,
}

/// One fitted tree: learn-lab's parallel node arrays.
pub struct TreeNodes {
    pub feature: Vec<i64>,
    pub threshold: Vec<f64>,
    pub left: Vec<i64>,
    pub right: Vec<i64>,
    pub value: Vec<Vec<f64>>,
}

/// The fitted state of each native family, in learn-lab's own order and terms.
pub enum State {
    Polynomial {
        input_width: usize,
        exponents: Vec<Vec<i32>>,
        coefficients: Vec<Vec<f64>>,
        intercept: Vec<f64>,
    },
    RadialBasis {
        kernel: String,
        epsilon: f64,
        centers: Vec<Vec<f64>>,
        weights: Vec<Vec<f64>>,
        exponents: Vec<Vec<i32>>,
        tail: Vec<Vec<f64>>,
    },
    GaussianProcess {
        lower: Vec<f64>,
        span: Vec<f64>,
        process: Process,
    },
    Coregionalised {
        lower: Vec<f64>,
        span: Vec<f64>,
        family: String,
        training: Vec<Vec<f64>>,
        lengths: Vec<f64>,
        coregionalisation: Vec<Vec<f64>>,
        factor: Vec<Vec<f64>>,
        alpha: Vec<f64>,
        level: Vec<f64>,
        scale: Vec<f64>,
    },
    GradientEnhanced {
        lower: Vec<f64>,
        span: Vec<f64>,
        training: Vec<Vec<f64>>,
        columns: Vec<EnhancedColumn>,
    },
    CoKriging {
        lower: Vec<f64>,
        span: Vec<f64>,
        base: Process,
        steps: Vec<Vec<Step>>,
    },
    NearestNeighbors {
        k: usize,
        weights: String,
        x: Vec<Vec<f64>>,
        y: Vec<Vec<f64>>,
    },
    /// One tree, a forest, or a bag of trees (`spread`: its variance is the spread of the tree means).
    Trees {
        input_width: usize,
        trees: Vec<TreeNodes>,
        spread: bool,
    },
    Network {
        activation: String,
        weights: Vec<Vec<Vec<f64>>>,
        biases: Vec<Vec<f64>>,
    },
    PowerLaw {
        exponents: Vec<Vec<f64>>,
        level: Vec<f64>,
    },
    Chaos {
        indices: Vec<Vec<usize>>,
        coefficients: Vec<Vec<f64>>,
    },
    /// A Clough-Tocher interpolant: its nodes `(n, 2)`, values `(n, outputs)` and gradient-estimate settings.
    CloughTocher {
        nodes: Vec<Vec<f64>>,
        values: Vec<Vec<f64>>,
        tolerance: f64,
        max_iterations: usize,
    },
    /// An ensemble or (`bag`) a bag of members; a bag's variance is the spread of its members plus their own.
    Mixture {
        weights: Vec<f64>,
        members: Vec<Model>,
        bag: bool,
    },
    /// A law at the points plus a residual on the envelope's unit box `(x - lower) / span`.
    LawResidual {
        law: Box<Model>,
        residual: Box<Model>,
        lower: Vec<f64>,
        span: Vec<f64>,
    },
}

/// A fitted model: its learn-lab family name and its state.
pub struct Model {
    pub family: String,
    pub state: State,
}

/// The refusal of `what` (a part, or the whole model) of a `family` model, naming the door.
#[must_use]
pub fn unsupported(family: &str, what: &str) -> OperatorError {
    OperatorError::Unsupported {
        what: format!("evaluating the {what} of a '{family}' response model natively"),
        door: DOOR,
    }
}

/// Mean and, when asked, latent variance and input gradient of `model` at SI points already admitted by its
/// envelope.
///
/// # Errors
/// [`OperatorError::Unsupported`] for a part asked that the family does not give natively;
/// [`OperatorError::Failed`] for malformed state or points, as each kernel refuses them.
pub fn predict(
    model: &Model,
    points: &[Vec<f64>],
    variance: bool,
    gradient: bool,
) -> Result<Prediction, OperatorError> {
    let found = parts(model, points, variance, gradient)?;
    if variance && found.variance.is_none() {
        return Err(unsupported(&model.family, "variance"));
    }
    if gradient && found.gradient.is_none() {
        return Err(unsupported(&model.family, "gradient"));
    }
    Ok(found)
}

fn mean_and_slope(
    mean: Vec<Vec<f64>>,
    slope: Option<Result<Vec<Vec<Vec<f64>>>, OperatorError>>,
) -> Result<Prediction, OperatorError> {
    Ok(Prediction {
        mean,
        variance: None,
        gradient: slope.transpose()?,
    })
}

/// What the family gives of the parts asked: a part it does not give is None, the caller decides.
#[allow(clippy::too_many_lines)] // one arm per family: the dispatch table
fn parts(
    model: &Model,
    points: &[Vec<f64>],
    variance: bool,
    gradient: bool,
) -> Result<Prediction, OperatorError> {
    match &model.state {
        State::Polynomial {
            input_width,
            exponents,
            coefficients,
            intercept,
        } => mean_and_slope(
            polynomial::predict_mean(*input_width, exponents, coefficients, intercept, points)?,
            gradient.then(|| {
                polynomial::predict_gradient(
                    *input_width,
                    exponents,
                    coefficients,
                    intercept,
                    points,
                )
            }),
        ),
        State::RadialBasis {
            kernel,
            epsilon,
            centers,
            weights,
            exponents,
            tail,
        } => mean_and_slope(
            radial_basis::predict_mean(
                kernel, *epsilon, centers, weights, exponents, tail, points,
            )?,
            gradient.then(|| {
                radial_basis::predict_gradient(
                    kernel, *epsilon, centers, weights, exponents, tail, points,
                )
            }),
        ),
        State::GaussianProcess {
            lower,
            span,
            process,
        } => gaussian_process::predict(
            lower,
            span,
            &process.training,
            &process.columns(),
            points,
            variance,
            gradient,
        ),
        State::Coregionalised {
            lower,
            span,
            family,
            training,
            lengths,
            coregionalisation,
            factor,
            alpha,
            level,
            scale,
        } => coregionalised::predict(
            lower,
            span,
            &coregionalised::Coregionalised {
                family,
                training,
                lengths,
                coregionalisation,
                lower: factor,
                alpha,
                level,
                scale,
            },
            points,
            variance,
            gradient,
        ),
        State::GradientEnhanced {
            lower,
            span,
            training,
            columns,
        } => {
            let columns: Vec<gradient_enhanced::Column<'_>> = columns
                .iter()
                .map(|c| gradient_enhanced::Column {
                    theta: &c.theta,
                    lower: &c.lower,
                    alpha: &c.alpha,
                    level: c.level,
                    scale: c.scale,
                })
                .collect();
            gradient_enhanced::predict(lower, span, training, &columns, points, variance, gradient)
        }
        State::CoKriging {
            lower,
            span,
            base,
            steps,
        } => {
            let steps: Vec<Vec<co_kriging::Step<'_>>> = steps
                .iter()
                .map(|level| {
                    level
                        .iter()
                        .map(|s| co_kriging::Step {
                            scale: s.scale,
                            offset: s.offset,
                            discrepancy: s.discrepancy.borrowed(),
                        })
                        .collect()
                })
                .collect();
            co_kriging::predict(
                lower,
                span,
                &base.borrowed(),
                &steps,
                points,
                variance,
                gradient,
            )
        }
        State::NearestNeighbors { k, weights, x, y } => mean_and_slope(
            nearest_neighbors::predict_mean(*k, weights, x, y, points)?,
            None,
        ),
        State::Trees {
            input_width,
            trees,
            spread,
        } => {
            let trees: Vec<tree::Tree<'_>> = trees
                .iter()
                .map(|t| tree::Tree {
                    feature: &t.feature,
                    threshold: &t.threshold,
                    left: &t.left,
                    right: &t.right,
                    value: &t.value,
                })
                .collect();
            let (mean, spread) = tree::predict(*input_width, &trees, points, variance && *spread)?;
            Ok(Prediction {
                mean,
                variance: spread,
                gradient: None,
            })
        }
        State::Network {
            activation,
            weights,
            biases,
        } => mean_and_slope(
            network::predict_mean(activation, weights, biases, points)?,
            gradient.then(|| network::predict_gradient(activation, weights, biases, points)),
        ),
        State::PowerLaw { exponents, level } => mean_and_slope(
            power_law::predict_mean(exponents, level, points)?,
            gradient.then(|| power_law::predict_gradient(exponents, level, points)),
        ),
        State::Chaos {
            indices,
            coefficients,
        } => mean_and_slope(
            chaos::predict_mean(indices, coefficients, points)?,
            gradient.then(|| chaos::predict_gradient(indices, coefficients, points)),
        ),
        State::CloughTocher {
            nodes,
            values,
            tolerance,
            max_iterations,
        } => mean_and_slope(
            clough_tocher::predict_mean(nodes, values, *tolerance, *max_iterations, points)?,
            None,
        ),
        State::Mixture {
            weights,
            members,
            bag,
        } => {
            let mut found = Vec::with_capacity(members.len());
            for member in members {
                let p = parts(member, points, variance, gradient)?;
                if gradient && p.gradient.is_none() {
                    return Err(unsupported(&member.family, "gradient"));
                }
                if variance && !bag && p.variance.is_none() {
                    return Err(unsupported(&member.family, "variance"));
                }
                found.push(p);
            }
            ensemble::combine(weights, &found, variance, gradient)
        }
        State::LawResidual {
            law,
            residual,
            lower,
            span,
        } => {
            if lower.len() != span.len() {
                return Err(gaussian_process::failed(
                    "supply the envelope's lower bound and width per input",
                ));
            }
            let width = |j: usize| if span[j] > 0.0 { span[j] } else { 1.0 };
            let unit: Vec<Vec<f64>> = points
                .iter()
                .map(|x| {
                    x.iter()
                        .zip(lower)
                        .enumerate()
                        .map(|(j, (v, l))| (v - l) / width(j))
                        .collect()
                })
                .collect();
            let law_part = predict(law, points, false, gradient)?;
            let residual_part = predict(residual, &unit, variance, gradient)?;
            law_residual::combine(law_part, residual_part, span, variance, gradient)
        }
    }
}

#[cfg(test)]
#[path = "model_tests.rs"]
mod tests;
