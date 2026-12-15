//! Batched mean of a fitted radial basis interpolant with polynomial tail:
//! `s(x) = sum_i w_i phi(epsilon |x - c_i|) + sum_j a_j p_j(x)`. Weights and tail are the fitted state; no solve here.

use super::polynomial;
use crate::OperatorError;

/// The kernels learn-lab declares (`RADIAL_KERNELS`), with its signs: each is conditionally positive definite.
fn kernel(name: &str) -> Option<fn(f64) -> f64> {
    Some(match name {
        "linear" => |s| -s,
        "thin_plate_spline" => |s| if s > 0.0 { s * s * s.ln() } else { 0.0 },
        "cubic" => |s| s * s * s,
        "quintic" => |s| -(s.powi(5)),
        "multiquadric" => |s| -(1.0 + s * s).sqrt(),
        "inverse_multiquadric" => |s| 1.0 / (1.0 + s * s).sqrt(),
        "inverse_quadratic" => |s| 1.0 / (1.0 + s * s),
        "gaussian" => |s| (-(s * s)).exp(),
        _ => return None,
    })
}

/// Evaluate SI points already admitted by the fit's envelope.
/// `weights` is centers-by-outputs; `exponents`/`tail` are the tail's terms (possibly none) in fitted order.
///
/// # Errors
/// [`OperatorError::Failed`] for an undeclared kernel, malformed state or points, or a nonfinite prediction.
pub fn predict_mean(
    kernel_name: &str,
    epsilon: f64,
    centers: &[Vec<f64>],
    weights: &[Vec<f64>],
    exponents: &[Vec<i32>],
    tail: &[Vec<f64>],
    points: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, OperatorError> {
    let phi = kernel(kernel_name).ok_or_else(|| {
        OperatorError::Failed(format!(
            "radial kernel {kernel_name:?} is not one learn-lab declares"
        ))
    })?;
    if !(epsilon.is_finite() && epsilon > 0.0) {
        return Err(OperatorError::Failed("supply a finite epsilon > 0".into()));
    }
    let width = centers.first().map_or(0, Vec::len);
    let outputs = weights.first().map_or(0, Vec::len);
    if width == 0
        || outputs == 0
        || weights.len() != centers.len()
        || centers
            .iter()
            .any(|c| c.len() != width || c.iter().any(|v| !v.is_finite()))
        || weights
            .iter()
            .any(|w| w.len() != outputs || w.iter().any(|v| !v.is_finite()))
    {
        return Err(OperatorError::Failed(
            "supply finite centers (n, inputs) and weights (n, outputs) of one fit".into(),
        ));
    }
    let mut means = polynomial::predict_mean(width, exponents, tail, &vec![0.0; outputs], points)?;
    for (point, mean) in points.iter().zip(&mut means) {
        for (center, w) in centers.iter().zip(weights) {
            let r = point
                .iter()
                .zip(center)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            let value = phi(epsilon * r);
            for (y, &wk) in mean.iter_mut().zip(w) {
                *y += value * wk;
            }
        }
        if mean.iter().any(|v| !v.is_finite()) {
            return Err(OperatorError::Failed(
                "the radial basis mean is not finite".into(),
            ));
        }
    }
    Ok(means)
}

/// `phi'(s) / s` of each declared kernel, so `d phi(epsilon |x - c|) / dx = epsilon^2 (phi'(s) / s) (x - c)`;
/// at `s = 0` its limit where finite (0 for the odd-power kernels and thin-plate, the curvature for the smooth ones).
fn kernel_slope(name: &str) -> Option<fn(f64) -> f64> {
    Some(match name {
        "linear" => |s| if s > 0.0 { -1.0 / s } else { 0.0 },
        "thin_plate_spline" => |s| if s > 0.0 { 2.0 * s.ln() + 1.0 } else { 0.0 },
        "cubic" => |s| 3.0 * s,
        "quintic" => |s| -5.0 * s.powi(3),
        "multiquadric" => |s| -1.0 / (1.0 + s * s).sqrt(),
        "inverse_multiquadric" => |s| -(1.0 + s * s).powf(-1.5),
        "inverse_quadratic" => |s| -2.0 / (1.0 + s * s).powi(2),
        "gaussian" => |s| -2.0 * (-(s * s)).exp(),
        _ => return None,
    })
}

/// Input gradients `(m, outputs, inputs)` of the interpolant: the kernel sum's closed-form slope plus the tail's
/// ([`polynomial::predict_gradient`]).
///
/// # Errors
/// As [`predict_mean`].
pub fn predict_gradient(
    kernel_name: &str,
    epsilon: f64,
    centers: &[Vec<f64>],
    weights: &[Vec<f64>],
    exponents: &[Vec<i32>],
    tail: &[Vec<f64>],
    points: &[Vec<f64>],
) -> Result<Vec<Vec<Vec<f64>>>, OperatorError> {
    predict_mean(
        kernel_name,
        epsilon,
        centers,
        weights,
        exponents,
        tail,
        points,
    )?;
    let slope = kernel_slope(kernel_name).ok_or_else(|| {
        OperatorError::Failed(format!(
            "radial basis kernel {kernel_name:?} is not declared"
        ))
    })?;
    let width = centers[0].len();
    let outputs = weights[0].len();
    let mut gradients =
        polynomial::predict_gradient(width, exponents, tail, &vec![0.0; outputs], points)?;
    for (point, g) in points.iter().zip(&mut gradients) {
        for (center, w) in centers.iter().zip(weights) {
            let r = point
                .iter()
                .zip(center)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            let factor = epsilon * epsilon * slope(epsilon * r);
            for (out, &wk) in g.iter_mut().zip(w) {
                for ((gj, a), b) in out.iter_mut().zip(point).zip(center) {
                    *gj += factor * (a - b) * wk;
                }
            }
        }
        if g.iter().flatten().any(|v| !v.is_finite()) {
            return Err(OperatorError::Failed(
                "the radial basis gradient is not finite".into(),
            ));
        }
    }
    Ok(gradients)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gradient_is_the_slope_of_the_analytically_tested_mean() {
        // Every kernel, two centers in two inputs and a linear tail: the closed-form slope against a central
        // difference of predict_mean, whose kernel values the tests below fix analytically.
        let centers = [vec![0.0, 0.0], vec![1.0, 2.0]];
        let w = [vec![0.7], vec![-0.4]];
        let point = [0.6, 0.9];
        for name in [
            "linear",
            "thin_plate_spline",
            "cubic",
            "quintic",
            "multiquadric",
            "inverse_multiquadric",
            "inverse_quadratic",
            "gaussian",
        ] {
            let tail = [vec![0.3], vec![1.1], vec![-0.6]];
            let exps = [vec![0, 0], vec![1, 0], vec![0, 1]];
            let g =
                predict_gradient(name, 0.8, &centers, &w, &exps, &tail, &[point.to_vec()]).unwrap();
            for j in 0..2 {
                let (mut up, mut down) = (point.to_vec(), point.to_vec());
                up[j] += 1e-6;
                down[j] -= 1e-6;
                let m =
                    |x| predict_mean(name, 0.8, &centers, &w, &exps, &tail, &[x]).unwrap()[0][0];
                let fd = (m(up) - m(down)) / 2e-6;
                assert!(
                    (g[0][0][j] - fd).abs() < 1e-7,
                    "{name} input {j}: {} vs {fd}",
                    g[0][0][j]
                );
            }
        }
    }

    #[test]
    fn a_fit_without_tail_reproduces_its_training_values() {
        // Gaussian kernel on 0 and 1, epsilon 1: Phi = [[1, e^-1], [e^-1, 1]]; weights solve Phi w = y analytically.
        let (y0, y1) = (2.0, -1.0);
        let q = (-1.0_f64).exp();
        let det = 1.0 - q * q;
        let w = [vec![(y0 - q * y1) / det], vec![(y1 - q * y0) / det]];
        let centers = [vec![0.0], vec![1.0]];
        let means = predict_mean("gaussian", 1.0, &centers, &w, &[], &[], &centers).unwrap();
        assert!((means[0][0] - y0).abs() < 1e-14 && (means[1][0] - y1).abs() < 1e-14);
    }

    #[test]
    fn a_linear_kernel_with_constant_tail_interpolates_piecewise_linearly() {
        // phi = -r on 0 and 2 with tail a: [[0,-2,1],[-2,0,1],[1,1,0]] [w0,w1,a] = [y0,y1,0]
        // gives w0 = -w1 = (y0 - y1) / 4 ... solved: w0 = -(y1-y0)/4, w1 = (y1-y0)/4, a = (y0+y1)/2.
        let (y0, y1) = (1.0, 5.0);
        let w = [vec![-(y1 - y0) / 4.0], vec![(y1 - y0) / 4.0]];
        let means = predict_mean(
            "linear",
            1.0,
            &[vec![0.0], vec![2.0]],
            &w,
            &[vec![0]],
            &[vec![f64::midpoint(y0, y1)]],
            &[vec![0.0], vec![1.0], vec![2.0]],
        )
        .unwrap();
        assert_eq!(means, [[1.0], [3.0], [5.0]]);
    }

    #[test]
    fn an_undeclared_kernel_or_ragged_state_is_refused() {
        let c = [vec![0.0]];
        assert!(matches!(
            predict_mean("sinc", 1.0, &c, &[vec![1.0]], &[], &[], &c),
            Err(OperatorError::Failed(why)) if why.contains("sinc")
        ));
        assert!(predict_mean("gaussian", 1.0, &c, &[vec![1.0], vec![2.0]], &[], &[], &c).is_err());
        assert!(predict_mean("gaussian", 0.0, &c, &[vec![1.0]], &[], &[], &c).is_err());
    }
}
