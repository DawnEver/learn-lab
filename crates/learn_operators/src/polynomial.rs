//! Batched mean of a classical fitted polynomial, including ridge and lasso fits.
//! Exponents and coefficient rows are the fitted state's order, not a reconstructed basis.

use crate::OperatorError;

/// A nonzero finite product represented by a signed significand in [1, 2) in magnitude and a binary exponent.
#[derive(Clone, Copy)]
struct Product {
    significand: f64,
    exponent: i128,
}

impl Product {
    const ONE: Self = Self {
        significand: 1.0,
        exponent: 0,
    };
    const FRACTION: u64 = (1 << 52) - 1;
    const SIGN: u64 = 1 << 63;
    const BIAS: i128 = 1023;

    fn from_nonzero(value: f64) -> Self {
        // Lift subnormals by exactly 2^52 before unpacking the biased exponent.
        let (value, adjustment) = if value.is_subnormal() {
            (value * 4_503_599_627_370_496.0, 52)
        } else {
            (value, 0)
        };
        let bits = value.to_bits();
        Self {
            significand: f64::from_bits((bits & (Self::SIGN | Self::FRACTION)) | 1.0_f64.to_bits()),
            exponent: i128::from((bits >> 52) & 0x7ff) - Self::BIAS - adjustment,
        }
    }

    fn multiply(self, other: Self) -> Self {
        let significand = self.significand * other.significand;
        let exponent = self.exponent + other.exponent;
        if significand.abs() >= 2.0 {
            Self {
                significand: significand * 0.5,
                exponent: exponent + 1,
            }
        } else {
            Self {
                significand,
                exponent,
            }
        }
    }

    fn pow(mut self, mut degree: i32) -> Self {
        let mut result = Self::ONE;
        while degree > 0 {
            if degree & 1 != 0 {
                result = result.multiply(self);
            }
            degree >>= 1;
            self = self.multiply(self);
        }
        result
    }

    fn value(self) -> f64 {
        match self.exponent {
            ..=-1076 => 0.0_f64.copysign(self.significand),
            -1075..=-1023 => {
                // Form the normal scaled significand first, so only the last multiply rounds to subnormal.
                let shift = i32::try_from(self.exponent + 1022).expect("normal shift in [-53, -1]");
                (self.significand * 2_f64.powi(shift)) * f64::MIN_POSITIVE
            }
            -1022..=1023 => {
                let shift = i32::try_from(self.exponent).expect("bounded normal exponent");
                self.significand * 2_f64.powi(shift)
            }
            _ => f64::INFINITY.copysign(self.significand),
        }
    }
}

/// Evaluate SI input points already admitted by the source envelope; no fitting or extrapolation policy here.
/// `input_width` comes from the fitted signature even when the model has only an intercept and no fitted terms.
///
/// # Errors
/// Returns [`OperatorError::Failed`] for malformed state, malformed points and nonfinite predictions rather than
/// returning a partial batch.
pub fn predict_mean(
    input_width: usize,
    exponents: &[Vec<i32>],
    coefficients: &[Vec<f64>],
    intercept: &[f64],
    points: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, OperatorError> {
    if input_width == 0 {
        return Err(OperatorError::Failed(
            "supply at least one fitted input in the response signature".into(),
        ));
    }
    if exponents
        .iter()
        .any(|e| e.len() != input_width || e.iter().any(|&p| p < 0))
    {
        return Err(OperatorError::Failed(
            "supply one nonnegative exponent per input in every fitted term".into(),
        ));
    }
    if intercept.is_empty() || intercept.iter().any(|v| !v.is_finite()) {
        return Err(OperatorError::Failed(
            "supply one finite intercept per fitted output".into(),
        ));
    }
    if coefficients.len() != exponents.len()
        || coefficients
            .iter()
            .any(|c| c.len() != intercept.len() || c.iter().any(|v| !v.is_finite()))
    {
        return Err(OperatorError::Failed(
            "supply a finite terms-by-outputs coefficient matrix in fitted term order".into(),
        ));
    }
    points
        .iter()
        .enumerate()
        .map(|(i, point)| {
            if point.len() != input_width || point.iter().any(|v| !v.is_finite()) {
                return Err(OperatorError::Failed(format!(
                    "point {i}: supply {input_width} finite coordinates in the fitted input order"
                )));
            }
            let mut mean = vec![0.0; intercept.len()];
            for (powers, weights) in exponents.iter().zip(coefficients) {
                // A term outside the fitted support contributes nothing, even if its basis value overflows.
                if weights.iter().all(|&weight| weight == 0.0) {
                    continue;
                }
                // An exact zero factor makes the monomial zero, regardless of
                // whether another factor's power fits in an f64.
                if point.iter().zip(powers).any(|(&x, &p)| x == 0.0 && p > 0) {
                    continue;
                }
                let feature = point
                    .iter()
                    .zip(powers)
                    .filter(|&(_, &degree)| degree != 0)
                    .fold(Product::ONE, |value, (&x, &degree)| {
                        value.multiply(Product::from_nonzero(x).pow(degree))
                    });
                for (y, &weight) in mean.iter_mut().zip(weights) {
                    if weight != 0.0 {
                        *y += feature.multiply(Product::from_nonzero(weight)).value();
                    }
                }
            }
            for (y, offset) in mean.iter_mut().zip(intercept) {
                *y += offset;
            }
            if mean.iter().any(|v| !v.is_finite()) {
                return Err(OperatorError::Failed(format!(
                    "point {i}: nonfinite polynomial mean -- check the fitted coefficients and coordinate scale"
                )));
            }
            Ok(mean)
        })
        .collect()
}

/// Input gradients `(m, outputs, inputs)` of the polynomial: `d/dx_i` of each term is the term with exponent
/// `e_i - 1` weighted by `e_i`, evaluated by [`predict_mean`] itself (same overflow-safe products, zero intercept).
///
/// # Errors
/// As [`predict_mean`].
pub fn predict_gradient(
    input_width: usize,
    exponents: &[Vec<i32>],
    coefficients: &[Vec<f64>],
    intercept: &[f64],
    points: &[Vec<f64>],
) -> Result<Vec<Vec<Vec<f64>>>, OperatorError> {
    predict_mean(input_width, exponents, coefficients, intercept, &[])?;
    let zero = vec![0.0; intercept.len()];
    let mut gradients: Vec<Vec<Vec<f64>>> = points
        .iter()
        .map(|_| vec![vec![0.0; input_width]; intercept.len()])
        .collect();
    for i in 0..input_width {
        let lowered: Vec<Vec<i32>> = exponents
            .iter()
            .map(|e| {
                let mut e = e.clone();
                e[i] = (e[i] - 1).max(0);
                e
            })
            .collect();
        let weighted: Vec<Vec<f64>> = exponents
            .iter()
            .zip(coefficients)
            .map(|(e, c)| c.iter().map(|w| f64::from(e[i]) * w).collect())
            .collect();
        let slope = predict_mean(input_width, &lowered, &weighted, &zero, points)?;
        for (g, s) in gradients.iter_mut().zip(slope) {
            for (out, v) in g.iter_mut().zip(s) {
                out[i] = v;
            }
        }
    }
    Ok(gradients)
}

#[cfg(test)]
mod tests {
    use super::{predict_gradient, predict_mean};
    use crate::OperatorError;

    #[test]
    fn the_gradient_of_a_quadratic_surface_is_its_closed_form() {
        // y = 1 + 2 x0 - 3 x0 x1 + 0.5 x1^2: dy/dx0 = 2 - 3 x1, dy/dx1 = -3 x0 + x1.
        let g = predict_gradient(
            2,
            &[vec![1, 0], vec![1, 1], vec![0, 2]],
            &[vec![2.0], vec![-3.0], vec![0.5]],
            &[1.0],
            &[vec![0.4, -1.5]],
        )
        .unwrap();
        assert!((g[0][0][0] - (2.0 + 4.5)).abs() < 1e-14);
        assert!((g[0][0][1] - (-1.2 - 1.5)).abs() < 1e-14);
    }

    #[test]
    fn weighting_preserves_a_representable_term_even_when_the_basis_does_not_fit() {
        for exponent in [-600, 600] {
            let x = 2_f64.powi(exponent);
            let weight = 2_f64.powi(-exponent);
            let prediction = predict_mean(1, &[vec![2]], &[vec![weight]], &[0.0], &[vec![x]])
                .expect("the weighted square equals x and is representable");
            assert_eq!(prediction, vec![vec![x]]);
        }
    }

    #[test]
    fn carries_a_signed_subnormal_factor_and_keeps_inactive_outputs_zero() {
        let tiny = f64::from_bits(1);
        let prediction = predict_mean(
            2,
            &[vec![1, 2]],
            &[vec![1.0, 0.0, 2_f64.powi(-700)]],
            &[0.0; 3],
            &[vec![-tiny, 2_f64.powi(350)]],
        )
        .expect("the weighted terms are representable");
        assert_eq!(prediction, vec![vec![-2_f64.powi(-374), 0.0, -tiny]]);
    }

    #[test]
    fn rounds_the_weighted_term_once_at_the_subnormal_boundary() {
        let weight = 2_f64.powi(125);
        let prediction = predict_mean(
            1,
            &[vec![2]],
            &[vec![weight, -1.5 * weight, 3.0 * weight]],
            &[0.0; 3],
            &[vec![2_f64.powi(-600)]],
        )
        .expect("the weighted terms round to finite values");
        // In units of the smallest subnormal: 1/2 ties to zero, -3/4
        // rounds to -1, and 3/2 ties to 2.
        assert_eq!(prediction, [[0.0, -f64::from_bits(1), f64::from_bits(2)]]);
    }

    #[test]
    fn batch_matches_learn_lab_fitted_polynomial_in_stored_term_order() {
        // Cross term, second input squared, first input. Oracle: learn-lab 15a02d389 FittedPolynomial.predict.
        let means = predict_mean(
            2,
            &[vec![1, 1], vec![0, 2], vec![1, 0]],
            &[vec![3.0, -1.0], vec![2.0, 4.0], vec![-5.0, 6.0]],
            &[7.0, 11.0],
            &[
                vec![2.0, -3.0],
                vec![0.0, 2.0],
                vec![-1.0, 0.0],
                vec![0.0, 0.0],
            ],
        )
        .unwrap();
        assert_eq!(
            means,
            [[-3.0, 65.0], [15.0, 27.0], [12.0, 5.0], [7.0, 11.0]]
        );
    }

    #[test]
    fn rejects_transposed_or_nonfinite_data_and_negative_powers() {
        let state = [vec![1, 1], vec![0, 2], vec![1, 0]];
        assert!(predict_mean(2, &state, &[vec![1.0; 3], vec![1.0; 3]], &[1.0, 2.0], &[]).is_err());
        assert!(predict_mean(2, &[vec![1]], &[vec![1.0]], &[0.0], &[]).is_err());
        assert!(predict_mean(1, &[vec![1]], &[vec![1.0]], &[f64::NAN], &[]).is_err());
        assert!(predict_mean(1, &[vec![-1]], &[vec![1.0]], &[0.0], &[]).is_err());
        assert!(predict_mean(1, &[vec![1]], &[vec![1.0]], &[0.0], &[vec![2.0], vec![]]).is_err());
        assert!(predict_mean(1, &[vec![2]], &[vec![1.0]], &[0.0], &[vec![f64::MAX]]).is_err());
    }

    #[test]
    fn an_intercept_only_fit_keeps_the_fitted_signature_and_output_order() {
        let intercept = [7.0, 11.0];
        let points = [vec![2.0, -3.0], vec![0.0, 10.0]];
        let means = predict_mean(2, &[], &[], &intercept, &points).unwrap();
        assert_eq!(means, [intercept, intercept]);
        assert!(
            predict_mean(2, &[], &[], &intercept, &[])
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn an_inactive_term_cannot_overflow_the_fitted_mean() {
        let means = predict_mean(
            1,
            &[vec![2], vec![0]],
            &[vec![0.0, -0.0], vec![2.0, 3.0]],
            &[1.0, 4.0],
            &[vec![1e200]],
        )
        .unwrap();
        assert_eq!(means, [[3.0, 7.0]]);
    }

    #[test]
    fn an_exact_zero_factor_annihilates_the_term_in_either_input_order() {
        let means = predict_mean(
            2,
            &[vec![2, 2], vec![0, 0]],
            &[vec![3.0], vec![5.0]],
            &[7.0],
            &[vec![1e200, 0.0], vec![0.0, 1e200], vec![2.0, 0.5]],
        )
        .unwrap();
        assert_eq!(means, [[12.0], [12.0], [15.0]]);
    }

    #[test]
    fn an_intercept_only_fit_still_refuses_malformed_points_and_state() {
        let intercept = [7.0, 11.0];
        for bad in [vec![10.0], vec![0.0, f64::NAN]] {
            let points = [vec![2.0, -3.0], bad];
            assert!(matches!(
                predict_mean(2, &[], &[], &intercept, &points),
                Err(OperatorError::Failed(why)) if why.contains("point 1") && why.contains("fitted input order")
            ));
        }
        assert!(matches!(
            predict_mean(2, &[], &[vec![0.0, 0.0]], &intercept, &[]),
            Err(OperatorError::Failed(why)) if why.contains("coefficient matrix")
        ));
        assert!(matches!(
            predict_mean(0, &[], &[], &intercept, &[]),
            Err(OperatorError::Failed(why)) if why.contains("fitted input")
        ));
    }
}
