//! A known law with a learned residual on top: `y = law(x) + residual(u)` with
//! `u = (x - lower) / span` the envelope's unit box. Each part is evaluated by its own native family kernel (the law
//! at `x`, the residual at `u`); this module only composes them: the mean is the sum, the variance the residual's
//! (the law is taken as exact), and the gradient `law' + residual' / span` (a zero width taken as 1).

use super::gaussian_process::{Prediction, failed};
use crate::OperatorError;

/// Compose `law` and `residual` (predictions over the same points) with the envelope's width `span` per input.
///
/// # Errors
/// [`OperatorError::Failed`] for parts of unlike shapes, or a variance or gradient asked of a part without one.
pub fn combine(
    law: Prediction,
    residual: Prediction,
    span: &[f64],
    variance: bool,
    gradient: bool,
) -> Result<Prediction, OperatorError> {
    let alike = law.mean.len() == residual.mean.len()
        && law
            .mean
            .iter()
            .zip(&residual.mean)
            .all(|(a, b)| a.len() == b.len());
    if !alike {
        return Err(failed(
            "supply law and residual means of one shape (points, outputs)",
        ));
    }
    if span.iter().any(|s| !s.is_finite()) {
        return Err(failed("supply a finite envelope width per input"));
    }
    let mean = law
        .mean
        .iter()
        .zip(&residual.mean)
        .map(|(l, r)| l.iter().zip(r).map(|(a, b)| a + b).collect())
        .collect();
    let variance = if variance {
        Some(
            residual
                .variance
                .ok_or_else(|| failed("the residual gives no variance"))?,
        )
    } else {
        None
    };
    let gradient = if gradient {
        let (Some(dl), Some(dr)) = (law.gradient, residual.gradient) else {
            return Err(failed("both the law and the residual must give a gradient"));
        };
        let width = |j: usize| if span[j] > 0.0 { span[j] } else { 1.0 };
        let mut out = Vec::with_capacity(dl.len());
        for (point_l, point_r) in dl.iter().zip(&dr) {
            let mut rows = Vec::with_capacity(point_l.len());
            for (row_l, row_r) in point_l.iter().zip(point_r) {
                if row_l.len() != span.len() || row_r.len() != span.len() {
                    return Err(failed(
                        "each gradient row has one entry per input of the envelope",
                    ));
                }
                rows.push(
                    (0..span.len())
                        .map(|j| row_l[j] + row_r[j] / width(j))
                        .collect(),
                );
            }
            out.push(rows);
        }
        Some(out)
    } else {
        None
    };
    Ok(Prediction {
        mean,
        variance,
        gradient,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(mean: f64, variance: Option<f64>, slope: [f64; 2]) -> Prediction {
        Prediction {
            mean: vec![vec![mean]],
            variance: variance.map(|v| vec![vec![v]]),
            gradient: Some(vec![vec![slope.to_vec()]]),
        }
    }

    #[test]
    fn mean_adds_variance_is_the_residuals_and_the_residual_slope_is_divided_by_the_span() {
        // law 3 x0 + x1 (slope [3, 1]); residual slope [4, 6] per u over a span [2, 0] (a constant input keeps 1).
        let p = combine(
            part(5.0, None, [3.0, 1.0]),
            part(0.5, Some(0.01), [4.0, 6.0]),
            &[2.0, 0.0],
            true,
            true,
        )
        .unwrap();
        assert_eq!(p.mean, vec![vec![5.5]]);
        assert_eq!(p.variance, Some(vec![vec![0.01]]));
        assert_eq!(p.gradient, Some(vec![vec![vec![5.0, 7.0]]]));
    }

    #[test]
    fn a_part_a_side_does_not_give_is_refused() {
        let mut law = part(1.0, None, [1.0, 1.0]);
        law.gradient = None;
        assert!(
            combine(
                law,
                part(0.0, Some(0.0), [0.0, 0.0]),
                &[1.0, 1.0],
                false,
                true
            )
            .is_err()
        );
        assert!(
            combine(
                part(1.0, None, [1.0, 1.0]),
                part(0.0, None, [0.0, 0.0]),
                &[1.0, 1.0],
                true,
                false
            )
            .is_err()
        );
    }
}
