//! Batched mean of fitted k nearest neighbors regression: Euclidean distance, the k
//! nearest training values averaged `uniform`ly or by `1 / distance`; a query on training points takes their mean.

use crate::OperatorError;

/// Evaluate SI points already admitted by the fit's envelope. `x` is the training rows `(n, inputs)`, `y` their
/// values `(n, outputs)`; ties in distance keep training order (learn-lab's stable sort).
///
/// # Errors
/// [`OperatorError::Failed`] for an undeclared weighting, `k` outside `1..=n`, or malformed state or points.
pub fn predict_mean(
    k: usize,
    weights: &str,
    x: &[Vec<f64>],
    y: &[Vec<f64>],
    points: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, OperatorError> {
    let by_distance = match weights {
        "uniform" => false,
        "distance" => true,
        _ => {
            return Err(OperatorError::Failed(format!(
                "neighbor weights {weights:?} are not one learn-lab declares (uniform, distance)"
            )));
        }
    };
    let width = x.first().map_or(0, Vec::len);
    let outputs = y.first().map_or(0, Vec::len);
    if width == 0
        || outputs == 0
        || y.len() != x.len()
        || x.iter()
            .any(|r| r.len() != width || r.iter().any(|v| !v.is_finite()))
        || y.iter()
            .any(|r| r.len() != outputs || r.iter().any(|v| !v.is_finite()))
    {
        return Err(OperatorError::Failed(
            "supply finite training rows (n, inputs) and values (n, outputs) of one fit".into(),
        ));
    }
    if k == 0 || k > x.len() {
        return Err(OperatorError::Failed(format!(
            "k is in 1..={}, got {k}",
            x.len()
        )));
    }
    points
        .iter()
        .map(|point| {
            if point.len() != width || point.iter().any(|v| !v.is_finite()) {
                return Err(OperatorError::Failed(format!(
                    "supply finite points of {width} inputs"
                )));
            }
            let mut near: Vec<(f64, usize)> = x
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    let d = row
                        .iter()
                        .zip(point)
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum::<f64>();
                    (d.sqrt(), i)
                })
                .collect();
            near.sort_by(|a, b| a.0.total_cmp(&b.0));
            near.truncate(k);
            let exact = by_distance && near.iter().any(|&(d, _)| d == 0.0);
            let w: Vec<f64> = near
                .iter()
                .map(|&(d, _)| match (by_distance, exact) {
                    (false, _) => 1.0,
                    (true, true) => f64::from(u8::from(d == 0.0)),
                    (true, false) => 1.0 / d,
                })
                .collect();
            let total: f64 = w.iter().sum();
            let mut mean = vec![0.0; outputs];
            for (&(_, i), wi) in near.iter().zip(&w) {
                for (m, v) in mean.iter_mut().zip(&y[i]) {
                    *m += wi / total * v;
                }
            }
            Ok(mean)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line() -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        (
            vec![vec![0.0], vec![1.0], vec![3.0]],
            vec![vec![10.0], vec![20.0], vec![40.0]],
        )
    }

    #[test]
    fn one_neighbor_returns_the_nearest_training_value() {
        let (x, y) = line();
        let m = predict_mean(1, "uniform", &x, &y, &[vec![0.4], vec![2.1], vec![3.0]]).unwrap();
        assert_eq!(m, [[10.0], [40.0], [40.0]]);
    }

    #[test]
    fn two_neighbors_average_uniformly_or_by_inverse_distance() {
        let (x, y) = line();
        let q = [vec![0.25]];
        assert_eq!(predict_mean(2, "uniform", &x, &y, &q).unwrap(), [[15.0]]);
        // weights 1/0.25 = 4 and 1/0.75 = 4/3: (4*10 + 4/3*20) / (16/3) = 12.5
        let m = predict_mean(2, "distance", &x, &y, &q).unwrap();
        assert!((m[0][0] - 12.5).abs() < 1e-12);
        // a query on a training point takes that point's value alone
        assert_eq!(
            predict_mean(3, "distance", &x, &y, &[vec![1.0]]).unwrap(),
            [[20.0]]
        );
    }

    #[test]
    fn an_undeclared_weighting_or_too_many_neighbors_is_refused() {
        let (x, y) = line();
        assert!(predict_mean(1, "gaussian", &x, &y, &[vec![0.0]]).is_err());
        assert!(predict_mean(4, "uniform", &x, &y, &[vec![0.0]]).is_err());
    }
}
