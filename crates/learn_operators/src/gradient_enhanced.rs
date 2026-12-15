//! Batched mean, latent variance and input gradient of fitted gradient-enhanced Kriging:
//! one squared-exponential GP per output conditioned on values AND gradients over the envelope's unit box.
//!
//! With `k = amplitude exp(-sum_j D_j^2 / (2 l_j^2))`, `D = q - t` and the data stacked values-then-gradients point by
//! point, the cross row of a value at `q` is `[k_n, k_n D_nj / l_j^2]` and `mean = level + scale * cross . alpha`,
//! `variance = scale^2 max(amplitude - |L^-1 cross|^2, 0)`; the gradient is the row's derivative in `q_i`,
//! `[-k_n D_ni / l_i^2, k_n (delta_ij / l_i^2 - D_ni D_nj / (l_i^2 l_j^2))]`, times `scale / span_i`. The solve is
//! numerics-lab's.

use super::gaussian_process::{Prediction, UnitBox, explained, failed, square};
use crate::OperatorError;

/// One fitted output column, in learn-lab's `FittedGradientEnhanced` terms: `theta = log[amplitude, lengths..]`,
/// the `(n (1 + d))` Cholesky factor and `alpha = C^-1 [values; gradients]`.
pub struct Column<'a> {
    pub theta: &'a [f64],
    pub lower: &'a [Vec<f64>],
    pub alpha: &'a [f64],
    pub level: f64,
    pub scale: f64,
}

/// Means and, when asked, latent variances and input gradients at SI points admitted by the envelope.
///
/// # Errors
/// [`OperatorError::Failed`] for malformed state or points, a singular factor, or a nonfinite prediction.
pub fn predict(
    envelope_lower: &[f64],
    span: &[f64],
    training: &[Vec<f64>],
    columns: &[Column<'_>],
    points: &[Vec<f64>],
    variance: bool,
    gradient: bool,
) -> Result<Prediction, OperatorError> {
    let unit = UnitBox::checked(envelope_lower, span)?;
    let d = unit.width();
    let n = training.len();
    let size = n * (1 + d);
    let train = unit.rows(training, "training point")?;
    if n == 0 || columns.is_empty() {
        return Err(failed(
            "supply training points and at least one fitted output column",
        ));
    }
    let mut prepared = Vec::with_capacity(columns.len());
    for (k, c) in columns.iter().enumerate() {
        if c.theta.len() != d + 1
            || c.alpha.len() != size
            || c.theta.iter().chain(c.alpha).any(|v| !v.is_finite())
            || !c.level.is_finite()
            || !c.scale.is_finite()
        {
            return Err(failed(format!(
                "column {k}: supply theta = log[amplitude, {d} lengths], alpha ({size}), finite level and scale"
            )));
        }
        let lower = if variance {
            square(c.lower, size, &format!("column {k}"))?
        } else {
            Vec::new()
        };
        let inv: Vec<f64> = c.theta[1..].iter().map(|t| (-2.0 * t).exp()).collect();
        prepared.push((c.theta[0].exp(), inv, lower));
    }
    let queries = unit.rows(points, "point")?;
    let mut means = Vec::with_capacity(points.len());
    let mut variances = variance.then(|| Vec::with_capacity(points.len()));
    let mut gradients = gradient.then(|| Vec::with_capacity(points.len()));
    for (i, q) in queries.iter().enumerate() {
        let mut mean = Vec::with_capacity(columns.len());
        let mut var = Vec::with_capacity(columns.len());
        let mut grad = Vec::with_capacity(columns.len());
        for (c, (amplitude, inv, lower)) in columns.iter().zip(&prepared) {
            let mut cross = vec![0.0; size];
            let mut g = vec![0.0; d];
            for (p, t) in train.iter().enumerate() {
                let scaled: Vec<f64> = q
                    .iter()
                    .zip(t)
                    .zip(inv)
                    .map(|((a, b), w)| (a - b) * w)
                    .collect();
                let quad: f64 = q
                    .iter()
                    .zip(t)
                    .zip(&scaled)
                    .map(|((a, b), s)| (a - b) * s)
                    .sum();
                let kv = amplitude * (-0.5 * quad).exp();
                cross[p] = kv;
                let slopes = &c.alpha[n + p * d..n + (p + 1) * d];
                for j in 0..d {
                    cross[n + p * d + j] = kv * scaled[j];
                }
                if gradient {
                    for (ii, gi) in g.iter_mut().enumerate() {
                        let mut row = -kv * scaled[ii] * c.alpha[p];
                        for (j, s) in slopes.iter().enumerate() {
                            let delta = if ii == j { inv[ii] } else { 0.0 };
                            row += kv * (delta - scaled[ii] * scaled[j]) * s;
                        }
                        *gi += row;
                    }
                }
            }
            let m = c.level + c.scale * cross.iter().zip(c.alpha).map(|(a, b)| a * b).sum::<f64>();
            let g: Vec<f64> = g.iter().zip(span).map(|(g, s)| c.scale * g / s).collect();
            if !m.is_finite() || g.iter().any(|v| !v.is_finite()) {
                return Err(failed(format!(
                    "point {i}: the gradient-enhanced mean or gradient is not finite"
                )));
            }
            mean.push(m);
            if variance {
                var.push(
                    (amplitude - explained(lower, size, &cross)?).max(0.0) * c.scale * c.scale,
                );
            }
            grad.push(g);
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

    /// One training point at unit 0 with value v and slope s, amplitude 1, length 1, nugget-free: C = diag(1, 1)
    /// (cov(f, f') = 0 at D = 0, var f' = 1/l^2), so alpha = [v, s] and the posterior mean is
    /// `e^{-u^2/2} (v + u s)`: it reproduces value v and slope s at u = 0, with variance `1 - e^{-u^2} (1 + u^2)`.
    #[test]
    fn a_one_point_fit_reproduces_its_value_and_slope() {
        let (val, slope) = (0.7, -1.3);
        let column = Column {
            theta: &[0.0, 0.0],
            lower: &[vec![1.0, 0.0], vec![0.0, 1.0]],
            alpha: &[val, slope],
            level: 2.0,
            scale: 3.0,
        };
        // envelope [5, 7]: raw 5 -> unit 0, raw 6 -> unit 0.5.
        let pred = predict(
            &[5.0],
            &[2.0],
            &[vec![5.0]],
            &[column],
            &[vec![5.0], vec![6.0]],
            true,
            true,
        )
        .unwrap();
        let (mean, var, grad) = (pred.mean, pred.variance.unwrap(), pred.gradient.unwrap());
        assert!((mean[0][0] - (2.0 + 3.0 * val)).abs() < 1e-14);
        assert!((grad[0][0][0] - 3.0 * slope / 2.0).abs() < 1e-14);
        assert!(var[0][0].abs() < 1e-14);
        let unit = 0.5_f64;
        let decay = (-0.5 * unit * unit).exp();
        assert!((mean[1][0] - (2.0 + 3.0 * decay * (val + unit * slope))).abs() < 1e-14);
        // d/du [e (val + u slope)] = e (slope - u (val + u slope))
        assert!(
            (grad[1][0][0] - 3.0 * decay * (slope - unit * (val + unit * slope)) / 2.0).abs()
                < 1e-14
        );
        assert!((var[1][0] - 9.0 * (1.0 - decay * decay * (1.0 + unit * unit))).abs() < 1e-14);
    }

    /// In two inputs, the analytic gradient agrees with a central difference of the (analytically tested) mean.
    #[test]
    fn the_gradient_is_the_slope_of_the_mean_in_two_inputs() {
        let training = [vec![0.0, 1.0], vec![1.5, 0.5]];
        let alpha = [0.4, -0.8, 0.3, 1.1, -0.2, 0.6];
        let theta = [0.2, -0.3, 0.4];
        let at = |x: Vec<f64>, gradient| {
            let column = Column {
                theta: &theta,
                lower: &[],
                alpha: &alpha,
                level: 0.5,
                scale: 1.7,
            };
            predict(
                &[0.0, 0.0],
                &[2.0, 1.5],
                &training,
                &[column],
                &[x],
                false,
                gradient,
            )
            .unwrap()
        };
        let point = vec![0.8, 0.9];
        let g = at(point.clone(), true).gradient.unwrap()[0][0].clone();
        for j in 0..2 {
            let (mut up, mut down) = (point.clone(), point.clone());
            up[j] += 1e-6;
            down[j] -= 1e-6;
            let fd = (at(up, false).mean[0][0] - at(down, false).mean[0][0]) / 2e-6;
            assert!((g[j] - fd).abs() < 1e-7, "input {j}: {} vs {fd}", g[j]);
        }
    }

    #[test]
    fn a_short_alpha_is_refused() {
        let column = Column {
            theta: &[0.0, 0.0],
            lower: &[],
            alpha: &[1.0],
            level: 0.0,
            scale: 1.0,
        };
        assert!(
            predict(
                &[0.0],
                &[1.0],
                &[vec![0.0]],
                &[column],
                &[vec![0.5]],
                false,
                false
            )
            .is_err()
        );
    }
}
