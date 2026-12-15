//! Batched mean, latent variance and input gradient of a fitted Gaussian process / Kriging model.
//!
//! Each output column is its own GP on normalized values over the inputs mapped onto the envelope's unit box
//! `u = (x - lower) / span`, with `theta = log[amplitude, lengths.., noise]` and an ARD stationary correlation:
//! `mean = level + scale * k . alpha`, `variance = scale^2 * max(amplitude - |L^-1 k|^2, 0)` with `k = amplitude R`,
//! `gradient_j = scale * (dk/du_j) . alpha / span_j` with `dR/du_j = -(rho'(r) / r) (u_j - t_j) / l_j^2`.
//! `L` (the fit's Cholesky factor, jitter included) and `alpha = C^-1 y` are the fitted state; the one solve per
//! query point is numerics-lab's dense solve -- no private triangular solver.

use crate::OperatorError;

/// One fitted output column, in learn-lab's `GaussianProcessColumn` terms.
pub struct Column<'a> {
    pub family: &'a str,
    pub theta: &'a [f64],
    pub lower: &'a [Vec<f64>],
    pub alpha: &'a [f64],
    pub level: f64,
    pub scale: f64,
}

/// What a batch of queries answers: means `(m, outputs)`, and when asked latent variances `(m, outputs)` and input
/// gradients `(m, outputs, inputs)` in the raw inputs' units.
pub struct Prediction {
    pub mean: Vec<Vec<f64>>,
    pub variance: Option<Vec<Vec<f64>>>,
    pub gradient: Option<Vec<Vec<Vec<f64>>>>,
}

const S3: f64 = 1.732_050_807_568_877_2;
const S5: f64 = 2.236_067_977_499_79;

/// A declared correlation family (learn-lab `KERNEL_FAMILIES`): its value and `-(drho/dr) / r` in the scaled
/// distance `r`, the factor every derivative shares (0 at `r = 0` for Matern-1/2: the symmetric limit, as learn-lab).
#[derive(Clone, Copy)]
pub(super) struct Correlation {
    value: fn(f64) -> f64,
    radial: fn(f64) -> f64,
}

type KernelFn = fn(f64) -> f64;

impl Correlation {
    /// The family named `family`, else a refusal naming it.
    pub(super) fn named(family: &str) -> Result<Self, OperatorError> {
        let (value, radial): (KernelFn, KernelFn) = match family {
            "squared_exponential" => (|r| (-0.5 * r * r).exp(), |r| (-0.5 * r * r).exp()),
            "matern12" => (
                |r| (-r).exp(),
                |r| if r > 0.0 { (-r).exp() / r } else { 0.0 },
            ),
            "matern32" => (
                |r| (1.0 + S3 * r) * (-S3 * r).exp(),
                |r| 3.0 * (-S3 * r).exp(),
            ),
            "matern52" => (
                |r| (1.0 + S5 * r + 5.0 * r * r / 3.0) * (-S5 * r).exp(),
                |r| 5.0 / 3.0 * (1.0 + S5 * r) * (-S5 * r).exp(),
            ),
            _ => {
                return Err(failed(format!(
                    "kernel family {family:?} is not one learn-lab declares"
                )));
            }
        };
        Ok(Self { value, radial })
    }

    /// `R(q, t)` over unit-box points with ARD `lengths`, and `dR/dq` into `slope` when given.
    pub(super) fn at(
        self,
        q: &[f64],
        t: &[f64],
        lengths: &[f64],
        slope: Option<&mut [f64]>,
    ) -> f64 {
        let r = q
            .iter()
            .zip(t)
            .zip(lengths)
            .map(|((a, b), l)| ((a - b) / l).powi(2))
            .sum::<f64>()
            .sqrt();
        if let Some(slope) = slope {
            let radial = (self.radial)(r);
            for (((s, a), b), l) in slope.iter_mut().zip(q).zip(t).zip(lengths) {
                *s = -radial * (a - b) / (l * l);
            }
        }
        (self.value)(r)
    }
}

pub(super) fn failed(what: impl Into<String>) -> OperatorError {
    OperatorError::Failed(what.into())
}

/// The envelope's unit-box map, checked: `u = (x - lower) / span`.
pub(super) struct UnitBox<'a> {
    pub lower: &'a [f64],
    pub span: &'a [f64],
}

impl UnitBox<'_> {
    pub(super) fn checked<'a>(
        lower: &'a [f64],
        span: &'a [f64],
    ) -> Result<UnitBox<'a>, OperatorError> {
        if lower.is_empty()
            || span.len() != lower.len()
            || span.iter().any(|s| !(s.is_finite() && *s > 0.0))
        {
            return Err(failed(
                "supply the envelope's lower bound and positive span per input",
            ));
        }
        Ok(UnitBox { lower, span })
    }

    pub(super) fn width(&self) -> usize {
        self.lower.len()
    }

    pub(super) fn unit(&self, x: &[f64]) -> Vec<f64> {
        x.iter()
            .zip(self.lower)
            .zip(self.span)
            .map(|((v, l), s)| (v - l) / s)
            .collect()
    }

    /// Finite rows of the box's width mapped onto it, else a refusal naming `what`.
    pub(super) fn rows(&self, x: &[Vec<f64>], what: &str) -> Result<Vec<Vec<f64>>, OperatorError> {
        let d = self.width();
        x.iter()
            .enumerate()
            .map(|(i, row)| {
                if row.len() != d || row.iter().any(|v| !v.is_finite()) {
                    return Err(failed(format!(
                        "{what} {i}: supply {d} finite coordinates in the fitted input order"
                    )));
                }
                Ok(self.unit(row))
            })
            .collect()
    }
}

/// A finite `(n, n)` factor flattened row-major, else a refusal naming `what`.
pub(super) fn square(lower: &[Vec<f64>], n: usize, what: &str) -> Result<Vec<f64>, OperatorError> {
    if lower.len() != n
        || lower
            .iter()
            .any(|r| r.len() != n || r.iter().any(|v| !v.is_finite()))
    {
        return Err(failed(format!(
            "{what}: supply the finite ({n}, {n}) Cholesky factor"
        )));
    }
    Ok(lower.iter().flatten().copied().collect())
}

/// `|L^-1 k|^2` by numerics-lab's dense solve.
pub(super) fn explained(lower: &[f64], n: usize, k: &[f64]) -> Result<f64, OperatorError> {
    let v = numerics::dense::solve(lower, n, k)
        .ok_or_else(|| failed("the fitted Cholesky factor is singular"))?;
    Ok(v.iter().map(|x| x * x).sum())
}

/// Means and, when asked, latent variances and input gradients at SI points admitted by the envelope.
///
/// # Errors
/// [`OperatorError::Failed`] for an undeclared family, malformed state or points, a singular factor, or a
/// nonfinite prediction.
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
    if n == 0 {
        return Err(failed("supply finite training points (n, inputs)"));
    }
    let train = unit.rows(training, "training point")?;
    if columns.is_empty() {
        return Err(failed("supply at least one fitted output column"));
    }
    let mut prepared = Vec::with_capacity(columns.len());
    for (k, c) in columns.iter().enumerate() {
        let rho =
            Correlation::named(c.family).map_err(|why| failed(format!("column {k}: {why}")))?;
        if c.theta.len() != d + 2 || c.theta.iter().any(|v| !v.is_finite()) {
            return Err(failed(format!(
                "column {k}: supply theta = log[amplitude, {d} lengths, noise]"
            )));
        }
        if c.alpha.len() != n
            || c.alpha.iter().any(|v| !v.is_finite())
            || !c.level.is_finite()
            || !c.scale.is_finite()
        {
            return Err(failed(format!(
                "column {k}: supply finite alpha (n), level and scale"
            )));
        }
        let lower = if variance {
            square(c.lower, n, &format!("column {k}"))?
        } else {
            Vec::new()
        };
        let lengths: Vec<f64> = c.theta[1..=d].iter().map(|t| t.exp()).collect();
        prepared.push((rho, c.theta[0].exp(), lengths, lower));
    }
    let queries = unit.rows(points, "point")?;
    let mut means = Vec::with_capacity(points.len());
    let mut variances = variance.then(|| Vec::with_capacity(points.len()));
    let mut gradients = gradient.then(|| Vec::with_capacity(points.len()));
    let mut slope = vec![0.0; d];
    for (i, q) in queries.iter().enumerate() {
        let mut mean = Vec::with_capacity(columns.len());
        let mut var = Vec::with_capacity(columns.len());
        let mut grad = Vec::with_capacity(columns.len());
        for (c, (rho, amplitude, lengths, lower)) in columns.iter().zip(&prepared) {
            let mut kv = Vec::with_capacity(n);
            let mut dk = vec![0.0; d];
            for (t, a) in train.iter().zip(c.alpha) {
                kv.push(amplitude * rho.at(q, t, lengths, gradient.then_some(&mut slope[..])));
                if gradient {
                    dk.iter_mut()
                        .zip(&slope)
                        .for_each(|(g, s)| *g += amplitude * s * a);
                }
            }
            let m = c.level + c.scale * kv.iter().zip(c.alpha).map(|(a, b)| a * b).sum::<f64>();
            let g: Vec<f64> = dk.iter().zip(span).map(|(g, s)| c.scale * g / s).collect();
            if !m.is_finite() || g.iter().any(|v| !v.is_finite()) {
                return Err(failed(format!(
                    "point {i}: the Gaussian process mean or gradient is not finite"
                )));
            }
            mean.push(m);
            if variance {
                var.push((amplitude - explained(lower, n, &kv)?).max(0.0) * c.scale * c.scale);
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

    /// Two training points at unit-box 0 and 1, squared exponential, amplitude 1, length 1, noise 0:
    /// C = [[1, q], [q, 1]], q = e^-1/2; the closed-form posterior at the training points is exact interpolation
    /// with zero variance, and at the midpoint mean = k.alpha, variance = 1 - k^T C^-1 k = 1 - 2 c^2 / (1 + q).
    /// The gradient is `d/dx [level + scale sum_n e^{-(u - t_n)^2/2} alpha_n] = -scale sum_n (u - t_n) k_n alpha_n / span`.
    #[test]
    fn a_two_point_process_matches_its_closed_form() {
        let q = (-0.5_f64).exp();
        let (y0, y1) = (0.5, -1.5);
        let det = 1.0 - q * q;
        let alpha = [(y0 - q * y1) / det, (y1 - q * y0) / det];
        let lower = [vec![1.0, 0.0], vec![q, det.sqrt()]];
        let theta = [0.0, 0.0, -700.0];
        let column = Column {
            family: "squared_exponential",
            theta: &theta,
            lower: &lower,
            alpha: &alpha,
            level: 3.0,
            scale: 2.0,
        };
        // envelope [10, 14]: raw 10, 14 map to unit 0, 1; 12 to 0.5, 11 to 0.25.
        let p = predict(
            &[10.0],
            &[4.0],
            &[vec![10.0], vec![14.0]],
            &[column],
            &[vec![10.0], vec![14.0], vec![12.0], vec![11.0]],
            true,
            true,
        )
        .unwrap();
        let (means, vars, grads) = (p.mean, p.variance.unwrap(), p.gradient.unwrap());
        assert!((means[0][0] - (3.0 + 2.0 * y0)).abs() < 1e-13);
        assert!((means[1][0] - (3.0 + 2.0 * y1)).abs() < 1e-13);
        assert!(vars[0][0].abs() < 1e-13 && vars[1][0].abs() < 1e-13);
        let c = (-0.125_f64).exp();
        assert!((means[2][0] - (3.0 + 2.0 * c * (alpha[0] + alpha[1]))).abs() < 1e-13);
        assert!((vars[2][0] - 4.0 * (1.0 - 2.0 * c * c / (1.0 + q))).abs() < 1e-13);
        let u = 0.25_f64;
        let expected = -2.0
            * ((u - 0.0) * (-0.5 * u * u).exp() * alpha[0]
                + (u - 1.0) * (-0.5 * (u - 1.0).powi(2)).exp() * alpha[1])
            / 4.0;
        assert!((grads[3][0][0] - expected).abs() < 1e-13);
    }

    /// Every family's analytic gradient agrees with a central difference of its (analytically tested) mean.
    #[test]
    fn every_family_gradient_is_the_slope_of_its_mean() {
        let training = [
            vec![0.0, 1.0],
            vec![1.0, 3.0],
            vec![2.0, 0.0],
            vec![0.5, 2.5],
        ];
        let alpha = [0.7, -1.2, 0.4, 0.9];
        let theta = [0.3, -0.4, 0.2, -9.0];
        let point = [1.3, 1.7];
        for family in ["squared_exponential", "matern12", "matern32", "matern52"] {
            let column = || Column {
                family,
                theta: &theta,
                lower: &[],
                alpha: &alpha,
                level: 1.0,
                scale: 1.5,
            };
            let at = |x: Vec<f64>, gradient| {
                predict(
                    &[0.0, 0.0],
                    &[2.0, 3.0],
                    &training,
                    &[column()],
                    &[x],
                    false,
                    gradient,
                )
                .unwrap()
            };
            let g = at(point.to_vec(), true).gradient.unwrap()[0][0].clone();
            for j in 0..2 {
                let h = 1e-6;
                let (mut up, mut down) = (point.to_vec(), point.to_vec());
                up[j] += h;
                down[j] -= h;
                let fd = (at(up, false).mean[0][0] - at(down, false).mean[0][0]) / (2.0 * h);
                assert!(
                    (g[j] - fd).abs() < 1e-7,
                    "{family} input {j}: {} vs {fd}",
                    g[j]
                );
            }
        }
    }

    #[test]
    fn an_undeclared_family_or_short_theta_is_refused() {
        let lower = [vec![1.0]];
        let make = |family, theta| Column {
            family,
            theta,
            lower: &lower,
            alpha: &[1.0],
            level: 0.0,
            scale: 1.0,
        };
        let theta = [0.0, 0.0, -5.0];
        assert!(matches!(
            predict(&[0.0], &[1.0], &[vec![0.0]], &[make("rational_quadratic", &theta)], &[vec![0.0]], false, false),
            Err(OperatorError::Failed(why)) if why.contains("rational_quadratic")
        ));
        assert!(
            predict(
                &[0.0],
                &[1.0],
                &[vec![0.0]],
                &[make("matern52", &theta[..2])],
                &[vec![0.0]],
                false,
                false
            )
            .is_err()
        );
    }
}
