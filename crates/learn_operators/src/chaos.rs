//! Batched mean of a fitted Legendre polynomial chaos: `y = sum_a c_a prod_j psi_{a_j}(x_j)`
//! with `psi_m(x) = sqrt(2m + 1) P_m(2x - 1)` orthonormal under the uniform measure on `[0, 1]`.

use crate::OperatorError;

/// `psi_0..=psi_degree` at `x` by the three-term recurrence.
fn legendre(x: f64, degree: usize) -> Vec<f64> {
    let t = 2.0 * x - 1.0;
    let mut p = vec![1.0, t];
    for m in 1..degree {
        #[allow(clippy::cast_precision_loss)] // a small degree
        let mf = m as f64;
        p.push(((2.0 * mf + 1.0) * t * p[m] - mf * p[m - 1]) / (mf + 1.0));
    }
    p.truncate(degree + 1);
    #[allow(clippy::cast_precision_loss)]
    p.iter_mut()
        .enumerate()
        .for_each(|(m, v)| *v *= (2.0 * m as f64 + 1.0).sqrt());
    p
}

/// Evaluate unit-cube points already admitted by the fit's envelope; `indices (terms, inputs)`,
/// `coefficients (terms, outputs)` in the fit's order.
///
/// # Errors
/// [`OperatorError::Failed`] for malformed state or points.
pub fn predict_mean(
    indices: &[Vec<usize>],
    coefficients: &[Vec<f64>],
    points: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, OperatorError> {
    let width = indices.first().map_or(0, Vec::len);
    let outputs = coefficients.first().map_or(0, Vec::len);
    if width == 0
        || outputs == 0
        || indices.len() != coefficients.len()
        || indices.iter().any(|a| a.len() != width)
        || coefficients
            .iter()
            .any(|c| c.len() != outputs || c.iter().any(|v| !v.is_finite()))
    {
        return Err(OperatorError::Failed(
            "supply multi-indices (terms, inputs) and finite coefficients (terms, outputs) of one fit".into(),
        ));
    }
    let degree = indices.iter().flatten().copied().max().unwrap_or(0);
    points
        .iter()
        .map(|point| {
            if point.len() != width || point.iter().any(|v| !v.is_finite()) {
                return Err(OperatorError::Failed(format!(
                    "supply finite points of {width} inputs"
                )));
            }
            let table: Vec<Vec<f64>> = point.iter().map(|&x| legendre(x, degree)).collect();
            let mut mean = vec![0.0; outputs];
            for (a, c) in indices.iter().zip(coefficients) {
                let psi: f64 = a.iter().zip(&table).map(|(&m, t)| t[m]).product();
                for (y, ck) in mean.iter_mut().zip(c) {
                    *y += psi * ck;
                }
            }
            Ok(mean)
        })
        .collect()
}

/// `d psi_m / dx` for `m = 0..=degree`: `2 sqrt(2m + 1) P_m'(t)` with `P'_{m+1} = P'_{m-1} + (2m + 1) P_m`.
fn legendre_slopes(x: f64, degree: usize) -> Vec<f64> {
    let t = 2.0 * x - 1.0;
    let mut p = vec![1.0, t];
    let mut dp = vec![0.0, 1.0];
    for m in 1..degree {
        #[allow(clippy::cast_precision_loss)] // a small degree
        let mf = m as f64;
        p.push(((2.0 * mf + 1.0) * t * p[m] - mf * p[m - 1]) / (mf + 1.0));
        dp.push(dp[m - 1] + (2.0 * mf + 1.0) * p[m]);
    }
    dp.truncate(degree + 1);
    #[allow(clippy::cast_precision_loss)]
    dp.iter_mut()
        .enumerate()
        .for_each(|(m, v)| *v *= 2.0 * (2.0 * m as f64 + 1.0).sqrt());
    dp
}

/// Input gradients `(m, outputs, inputs)` of the chaos in the coordinates it is evaluated in: input `j`'s factor of
/// each term swapped for its slope (learn-lab's `legendre_table` slopes).
///
/// # Errors
/// As [`predict_mean`].
pub fn predict_gradient(
    indices: &[Vec<usize>],
    coefficients: &[Vec<f64>],
    points: &[Vec<f64>],
) -> Result<Vec<Vec<Vec<f64>>>, OperatorError> {
    predict_mean(indices, coefficients, points)?;
    let width = indices[0].len();
    let outputs = coefficients[0].len();
    let degree = indices.iter().flatten().copied().max().unwrap_or(0);
    Ok(points
        .iter()
        .map(|point| {
            let table: Vec<Vec<f64>> = point.iter().map(|&x| legendre(x, degree)).collect();
            let slopes: Vec<Vec<f64>> = point.iter().map(|&x| legendre_slopes(x, degree)).collect();
            let mut g = vec![vec![0.0; width]; outputs];
            for (a, c) in indices.iter().zip(coefficients) {
                for j in 0..width {
                    let psi: f64 = a
                        .iter()
                        .enumerate()
                        .map(|(i, &m)| if i == j { slopes[i][m] } else { table[i][m] })
                        .product();
                    for (out, ck) in g.iter_mut().zip(c) {
                        out[j] += psi * ck;
                    }
                }
            }
            g
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gradient_of_a_legendre_term_is_its_closed_form() {
        // psi_1(x0) psi_2(x1) with psi_1 = sqrt3 (2x - 1), psi_2 = sqrt5 (3t^2 - 1)/2:
        // d/dx0 = 2 sqrt3 psi_2(x1), d/dx1 = psi_1(x0) sqrt5 6 t (dt/dx = 2, so 3t * 2).
        let (x0, x1) = (0.2, 0.7);
        let t = 2.0 * x1 - 1.0;
        let (s3, s5) = (3.0_f64.sqrt(), 5.0_f64.sqrt());
        let g = predict_gradient(
            &[vec![0, 0], vec![1, 2]],
            &[vec![1.5], vec![2.0]],
            &[vec![x0, x1]],
        )
        .unwrap();
        assert!((g[0][0][0] - 2.0 * 2.0 * s3 * s5 * (3.0 * t * t - 1.0) / 2.0).abs() < 1e-13);
        assert!((g[0][0][1] - 2.0 * s3 * (2.0 * x0 - 1.0) * s5 * 6.0 * t).abs() < 1e-13);
    }

    #[test]
    fn orthonormal_legendre_terms_match_their_closed_forms() {
        // psi_1(x) = sqrt3 (2x-1); psi_2(x) = sqrt5 (3t^2 - 1)/2, t = 2x - 1; term psi_1(x0) psi_2(x1)
        let (x0, x1) = (0.2, 0.7);
        let t = 2.0 * x1 - 1.0;
        let expected = 1.5
            + 2.0 * 3.0_f64.sqrt() * (2.0 * x0 - 1.0) * 5.0_f64.sqrt() * (3.0 * t * t - 1.0) / 2.0;
        let m = predict_mean(
            &[vec![0, 0], vec![1, 2]],
            &[vec![1.5], vec![2.0]],
            &[vec![x0, x1]],
        )
        .unwrap();
        assert!((m[0][0] - expected).abs() < 1e-14);
    }

    #[test]
    fn a_ragged_state_is_refused() {
        assert!(predict_mean(&[vec![0]], &[vec![1.0], vec![2.0]], &[vec![0.5]]).is_err());
    }
}
