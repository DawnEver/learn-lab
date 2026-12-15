//! Batched mean, latent variance and input gradient of fitted autoregressive co-Kriging:
//! the level-0 Gaussian process, then per level above it and per output `mu_t = scale_t mu_{t-1} + offset_t +
//! delta_t`, `var_t = scale_t^2 var_{t-1} + var(delta_t)`, `grad_t = scale_t grad_{t-1} + grad(delta_t)`.
//! Every piece is a [`super::gaussian_process`] prediction in the one envelope; this module only chains them.

use super::gaussian_process::{self, Column, Prediction, failed};
use crate::OperatorError;

/// A fitted Gaussian process over its own training rows: one column per output for the base, one for a step.
pub struct Process<'a> {
    pub training: &'a [Vec<f64>],
    pub columns: Vec<Column<'a>>,
}

/// One output's step to the next fidelity level: `(scale, offset)` and the single-column discrepancy process.
pub struct Step<'a> {
    pub scale: f64,
    pub offset: f64,
    pub discrepancy: Process<'a>,
}

/// Means and, when asked, latent variances and input gradients of the top level at SI points in the envelope.
/// `steps[t][c]` is level `t + 1`'s step for output `c`.
///
/// # Errors
/// [`OperatorError::Failed`] for a malformed level or step, or any refusal of the Gaussian processes chained.
pub fn predict(
    envelope_lower: &[f64],
    span: &[f64],
    base: &Process<'_>,
    steps: &[Vec<Step<'_>>],
    points: &[Vec<f64>],
    variance: bool,
    gradient: bool,
) -> Result<Prediction, OperatorError> {
    let outputs = base.columns.len();
    let mut chained = gaussian_process::predict(
        envelope_lower,
        span,
        base.training,
        &base.columns,
        points,
        variance,
        gradient,
    )?;
    for (t, level) in steps.iter().enumerate() {
        if level.len() != outputs {
            return Err(failed(format!(
                "level {}: supply one step per output ({outputs}), got {}",
                t + 1,
                level.len()
            )));
        }
        for (c, step) in level.iter().enumerate() {
            if step.discrepancy.columns.len() != 1
                || !step.scale.is_finite()
                || !step.offset.is_finite()
            {
                return Err(failed(format!(
                    "level {} output {c}: supply a finite scale, offset and one discrepancy column",
                    t + 1
                )));
            }
            let delta = gaussian_process::predict(
                envelope_lower,
                span,
                step.discrepancy.training,
                &step.discrepancy.columns,
                points,
                variance,
                gradient,
            )?;
            for (row, d) in chained.mean.iter_mut().zip(&delta.mean) {
                row[c] = step.scale * row[c] + step.offset + d[0];
            }
            if let (Some(all), Some(own)) = (chained.variance.as_mut(), &delta.variance) {
                for (row, d) in all.iter_mut().zip(own) {
                    row[c] = step.scale * step.scale * row[c] + d[0];
                }
            }
            if let (Some(all), Some(own)) = (chained.gradient.as_mut(), &delta.gradient) {
                for (row, d) in all.iter_mut().zip(own) {
                    row[c]
                        .iter_mut()
                        .zip(&d[0])
                        .for_each(|(g, s)| *g = step.scale * *g + s);
                }
            }
        }
    }
    Ok(chained)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two levels over one training point each (unit 0), squared exponential, amplitude 1, length 1, noise-free:
    /// each GP's mean at unit u is `level + scale e^{-u^2/2} alpha`, variance `scale^2 (1 - e^{-u^2})`, so the
    /// chain is `rho mu_0 + offset + mu_delta` with the variance and gradient composed the same way.
    #[test]
    fn a_two_level_chain_composes_its_processes() {
        let x = [vec![0.0]];
        let lower = [vec![1.0]];
        let column = |alpha: &'static [f64], level, scale| Column {
            family: "squared_exponential",
            theta: &[0.0, 0.0, -700.0],
            lower: &lower,
            alpha,
            level,
            scale,
        };
        let base = Process {
            training: &x,
            columns: vec![column(&[2.0], 1.0, 1.5)],
        };
        let step = Step {
            scale: 0.8,
            offset: -0.3,
            discrepancy: Process {
                training: &x,
                columns: vec![column(&[-0.5], 0.0, 0.4)],
            },
        };
        let p = predict(
            &[0.0],
            &[1.0],
            &base,
            &[vec![step]],
            &[vec![0.6]],
            true,
            true,
        )
        .unwrap();
        let u = 0.6_f64;
        let e = (-0.5 * u * u).exp();
        let (m0, md) = (1.0 + 1.5 * e * 2.0, 0.4 * e * -0.5);
        assert!((p.mean[0][0] - (0.8 * m0 - 0.3 + md)).abs() < 1e-14);
        let (v0, vd) = (
            1.5_f64.powi(2) * (1.0 - e * e),
            0.4_f64.powi(2) * (1.0 - e * e),
        );
        assert!((p.variance.unwrap()[0][0] - (0.64 * v0 + vd)).abs() < 1e-14);
        let (g0, gd) = (1.5 * -u * e * 2.0, 0.4 * -u * e * -0.5);
        assert!((p.gradient.unwrap()[0][0][0] - (0.8 * g0 + gd)).abs() < 1e-14);
    }

    #[test]
    fn a_level_missing_an_output_is_refused() {
        let x = [vec![0.0]];
        let base = Process {
            training: &x,
            columns: vec![Column {
                family: "matern52",
                theta: &[0.0, 0.0, -5.0],
                lower: &[],
                alpha: &[1.0],
                level: 0.0,
                scale: 1.0,
            }],
        };
        assert!(predict(&[0.0], &[1.0], &base, &[vec![]], &[vec![0.5]], false, false).is_err());
    }
}
