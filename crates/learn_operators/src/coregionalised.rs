//! Batched mean, latent variance and input gradient of a fitted intrinsic coregionalisation model: `k` outputs share one correlation `R` over the unit box, coupled by `B (k, k)`.
//!
//! With `alpha = C^-1 vec(Y)` output-major and the cross-covariance of output `a` at `q` against `vec(Y)` the row
//! `[B_a0 r(q), .., B_a(k-1) r(q)]`: `mean_a = level_a + scale_a * sum_c B_ac r(q) . alpha_c`,
//! `variance_a = scale_a^2 max(B_aa - |L^-1 cross_a|^2, 0)`, and the gradient is the same row with `dr/dq / span`.
//! The correlation is the Gaussian process's ([`super::gaussian_process`]); the solve is numerics-lab's.

use super::gaussian_process::{Correlation, Prediction, UnitBox, explained, failed, square};
use crate::OperatorError;

/// The fitted ICM in learn-lab's `FittedMultiOutput` terms (training rows raw, the rest over the unit box).
pub struct Coregionalised<'a> {
    pub family: &'a str,
    pub training: &'a [Vec<f64>],
    pub lengths: &'a [f64],
    pub coregionalisation: &'a [Vec<f64>],
    pub lower: &'a [Vec<f64>],
    pub alpha: &'a [f64],
    pub level: &'a [f64],
    pub scale: &'a [f64],
}

/// Means and, when asked, latent variances and input gradients at SI points admitted by the envelope.
///
/// # Errors
/// [`OperatorError::Failed`] for an undeclared family, malformed state or points, a singular factor, or a
/// nonfinite prediction.
pub fn predict(
    envelope_lower: &[f64],
    span: &[f64],
    model: &Coregionalised<'_>,
    points: &[Vec<f64>],
    variance: bool,
    gradient: bool,
) -> Result<Prediction, OperatorError> {
    let unit = UnitBox::checked(envelope_lower, span)?;
    let d = unit.width();
    let rho = Correlation::named(model.family)?;
    let n = model.training.len();
    let k = model.level.len();
    let train = unit.rows(model.training, "training point")?;
    let b = model.coregionalisation;
    if n == 0
        || k == 0
        || model.scale.len() != k
        || model.lengths.len() != d
        || model.lengths.iter().any(|l| !(l.is_finite() && *l > 0.0))
        || b.len() != k
        || b.iter()
            .any(|r| r.len() != k || r.iter().any(|v| !v.is_finite()))
        || model.alpha.len() != n * k
        || model
            .alpha
            .iter()
            .chain(model.level)
            .chain(model.scale)
            .any(|v| !v.is_finite())
    {
        return Err(failed(format!(
            "supply an ICM state of one fit: {d} positive lengths, B (k, k), alpha (n k), level and scale (k)"
        )));
    }
    let lower = if variance {
        square(model.lower, n * k, "the ICM")?
    } else {
        Vec::new()
    };
    let queries = unit.rows(points, "point")?;
    let mut means = Vec::with_capacity(points.len());
    let mut variances = variance.then(|| Vec::with_capacity(points.len()));
    let mut gradients = gradient.then(|| Vec::with_capacity(points.len()));
    let mut slope = vec![0.0; d];
    for (i, q) in queries.iter().enumerate() {
        let mut r = Vec::with_capacity(n);
        let mut dr = Vec::with_capacity(if gradient { n } else { 0 });
        for t in &train {
            r.push(rho.at(q, t, model.lengths, gradient.then_some(&mut slope[..])));
            if gradient {
                dr.push(slope.clone());
            }
        }
        // Per output c: r . alpha_c and dr . alpha_c, shared by every output a.
        let projected: Vec<f64> = model
            .alpha
            .chunks(n)
            .map(|a| r.iter().zip(a).map(|(x, y)| x * y).sum())
            .collect();
        let projected_slope: Vec<Vec<f64>> = model
            .alpha
            .chunks(n)
            .map(|a| {
                let mut g = vec![0.0; d];
                for (row, w) in dr.iter().zip(a) {
                    g.iter_mut().zip(row).for_each(|(g, s)| *g += s * w);
                }
                g
            })
            .collect();
        let mut mean = Vec::with_capacity(k);
        let mut var = Vec::with_capacity(k);
        let mut grad = Vec::with_capacity(k);
        for a in 0..k {
            let m = model.level[a]
                + model.scale[a] * b[a].iter().zip(&projected).map(|(x, y)| x * y).sum::<f64>();
            let g: Vec<f64> = (0..d)
                .map(|j| {
                    model.scale[a]
                        * b[a]
                            .iter()
                            .zip(&projected_slope)
                            .map(|(x, s)| x * s[j])
                            .sum::<f64>()
                        / span[j]
                })
                .collect();
            if !m.is_finite() || g.iter().any(|v| !v.is_finite()) {
                return Err(failed(format!(
                    "point {i}: the ICM mean or gradient is not finite"
                )));
            }
            mean.push(m);
            grad.push(g);
            if variance {
                let cross: Vec<f64> = b[a]
                    .iter()
                    .flat_map(|bac| r.iter().map(move |x| bac * x))
                    .collect();
                var.push(
                    (b[a][a] - explained(&lower, n * k, &cross)?).max(0.0) * model.scale[a].powi(2),
                );
            }
        }
        means.push(mean);
        if let Some(all) = variances.as_mut() {
            all.push(var);
        }
        if let Some(all) = gradients.as_mut() {
            all.push(grad);
        }
    }
    Ok(Prediction {
        mean: means,
        variance: variances,
        gradient: gradients,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One training point (unit 0), two outputs, noise-free: C = B (x) [1], so alpha = B^-1 y and at the training
    /// point the mean interpolates both outputs exactly with zero variance; at unit distance s the mean is
    /// `level + scale * R(s) * y` (B B^-1 = I) and the variance `scale^2 B_aa (1 - R(s)^2)`.
    #[test]
    fn a_one_point_icm_matches_its_closed_form() {
        let b = [vec![2.0, 0.6], vec![0.6, 1.0]];
        let det = 2.0 * 1.0 - 0.36;
        let y = [0.8, -0.5];
        let alpha = [
            (1.0 * y[0] - 0.6 * y[1]) / det,
            (-0.6 * y[0] + 2.0 * y[1]) / det,
        ];
        let l00 = 2.0_f64.sqrt();
        let lower = [
            vec![l00, 0.0],
            vec![0.6 / l00, (1.0 - 0.36 / 2.0_f64).sqrt()],
        ];
        let model = Coregionalised {
            family: "squared_exponential",
            training: &[vec![1.0]],
            lengths: &[0.5],
            coregionalisation: &b,
            lower: &lower,
            alpha: &alpha,
            level: &[10.0, -1.0],
            scale: &[2.0, 3.0],
        };
        // envelope [1, 3]: raw 1 -> unit 0, raw 1.5 -> unit 0.25 (r = 0.5).
        let p = predict(&[1.0], &[2.0], &model, &[vec![1.0], vec![1.5]], true, true).unwrap();
        let (mean, var, grad) = (p.mean, p.variance.unwrap(), p.gradient.unwrap());
        for a in 0..2 {
            assert!((mean[0][a] - (model.level[a] + model.scale[a] * y[a])).abs() < 1e-13);
            assert!(var[0][a].abs() < 1e-13);
        }
        let rr = (-0.125_f64).exp();
        for a in 0..2 {
            assert!((mean[1][a] - (model.level[a] + model.scale[a] * rr * y[a])).abs() < 1e-13);
            assert!((var[1][a] - model.scale[a].powi(2) * b[a][a] * (1.0 - rr * rr)).abs() < 1e-12);
            // d/dx R = -R (u / l^2) / span with u = 0.25, l = 0.5.
            let slope = -rr * (0.25 / 0.25) / 2.0;
            assert!((grad[1][a][0] - model.scale[a] * slope * y[a]).abs() < 1e-13);
        }
    }

    #[test]
    fn a_ragged_coregionalisation_is_refused() {
        let model = Coregionalised {
            family: "matern32",
            training: &[vec![0.0]],
            lengths: &[1.0],
            coregionalisation: &[vec![1.0]],
            lower: &[],
            alpha: &[1.0, 2.0],
            level: &[0.0],
            scale: &[1.0],
        };
        assert!(predict(&[0.0], &[1.0], &model, &[vec![0.5]], false, false).is_err());
    }
}
