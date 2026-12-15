//! Batched mean of a fitted power law: `y_k = exp(level_k) prod_i x_i^e_ik`.

use crate::OperatorError;

/// Evaluate SI points already admitted by the fit's envelope; `exponents` is `(inputs, outputs)`.
///
/// # Errors
/// [`OperatorError::Failed`] for malformed state, a nonpositive input, or a nonfinite mean.
pub fn predict_mean(
    exponents: &[Vec<f64>],
    level: &[f64],
    points: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, OperatorError> {
    let outputs = level.len();
    if exponents.is_empty()
        || outputs == 0
        || level.iter().any(|v| !v.is_finite())
        || exponents
            .iter()
            .any(|r| r.len() != outputs || r.iter().any(|v| !v.is_finite()))
    {
        return Err(OperatorError::Failed(
            "supply finite exponents (inputs, outputs) and level (outputs) of one fit".into(),
        ));
    }
    let width = exponents.len();
    points
        .iter()
        .map(|point| {
            if point.len() != width || point.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
                return Err(OperatorError::Failed(format!(
                    "a power law takes positive finite points of {width} inputs"
                )));
            }
            let mean: Vec<f64> = (0..outputs)
                .map(|k| {
                    (level[k]
                        + point
                            .iter()
                            .zip(exponents)
                            .map(|(x, e)| x.ln() * e[k])
                            .sum::<f64>())
                    .exp()
                })
                .collect();
            if mean.iter().any(|v| !v.is_finite()) {
                return Err(OperatorError::Failed(
                    "the power-law mean is not finite".into(),
                ));
            }
            Ok(mean)
        })
        .collect()
}

/// Input gradients `(m, outputs, inputs)` of the power law: `dy_k/dx_i = y_k e_ik / x_i`.
///
/// # Errors
/// As [`predict_mean`].
pub fn predict_gradient(
    exponents: &[Vec<f64>],
    level: &[f64],
    points: &[Vec<f64>],
) -> Result<Vec<Vec<Vec<f64>>>, OperatorError> {
    let means = predict_mean(exponents, level, points)?;
    Ok(points
        .iter()
        .zip(means)
        .map(|(x, y)| {
            y.iter()
                .enumerate()
                .map(|(k, yk)| {
                    x.iter()
                        .zip(exponents)
                        .map(|(xi, e)| yk * e[k] / xi)
                        .collect()
                })
                .collect()
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gradient_is_the_closed_form_slope() {
        // y = e^0.5 x0^2 x1^-1: dy/dx0 = 2 y / x0, dy/dx1 = -y / x1.
        let (x0, x1) = (1.5, 4.0);
        let y = 0.5_f64.exp() * x0 * x0 / x1;
        let g = predict_gradient(&[vec![2.0], vec![-1.0]], &[0.5], &[vec![x0, x1]]).unwrap();
        assert!((g[0][0][0] - 2.0 * y / x0).abs() < 1e-14);
        assert!((g[0][0][1] + y / x1).abs() < 1e-14);
    }

    #[test]
    fn an_exact_power_law_is_reproduced() {
        // y = 3 x0^2 / sqrt(x1)
        let m = predict_mean(&[vec![2.0], vec![-0.5]], &[3.0_f64.ln()], &[vec![2.0, 4.0]]).unwrap();
        assert!((m[0][0] - 6.0).abs() < 1e-13);
    }

    #[test]
    fn a_nonpositive_input_or_ragged_state_is_refused() {
        assert!(predict_mean(&[vec![1.0]], &[0.0], &[vec![0.0]]).is_err());
        assert!(predict_mean(&[vec![1.0, 2.0]], &[0.0], &[vec![1.0]]).is_err());
    }
}
