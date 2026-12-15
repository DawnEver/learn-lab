//! Batched mean of a fitted multilayer perceptron: dense layers `a = act(a W + b)`
//! with the one declared hidden activation, the output layer linear.

use crate::OperatorError;

/// The hidden activations learn-lab declares (`ACTIVATIONS`).
fn activation(name: &str) -> Option<fn(f64) -> f64> {
    Some(match name {
        "identity" => |z| z,
        "logistic" => |z| 1.0 / (1.0 + (-z).exp()),
        "tanh" => f64::tanh,
        "relu" => |z: f64| z.max(0.0),
        _ => return None,
    })
}

/// Evaluate SI points already admitted by the fit's envelope. `weights[l]` is `(in, out)`, `biases[l]` `(out,)`.
///
/// # Errors
/// [`OperatorError::Failed`] for an undeclared activation, layers that do not chain, bad points, or a nonfinite mean.
pub fn predict_mean(
    activation_name: &str,
    weights: &[Vec<Vec<f64>>],
    biases: &[Vec<f64>],
    points: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, OperatorError> {
    let act = activation(activation_name).ok_or_else(|| {
        OperatorError::Failed(format!(
            "activation {activation_name:?} is not one learn-lab declares"
        ))
    })?;
    let malformed = || {
        OperatorError::Failed(
            "supply chained layers: weights (in, out) and biases (out) per layer, finite".into(),
        )
    };
    if weights.is_empty() || weights.len() != biases.len() {
        return Err(malformed());
    }
    let width = weights[0].len();
    let mut fan_in = width;
    for (w, b) in weights.iter().zip(biases) {
        if w.len() != fan_in
            || fan_in == 0
            || b.is_empty()
            || b.iter().any(|v| !v.is_finite())
            || w.iter()
                .any(|r| r.len() != b.len() || r.iter().any(|v| !v.is_finite()))
        {
            return Err(malformed());
        }
        fan_in = b.len();
    }
    let last = weights.len() - 1;
    points
        .iter()
        .map(|point| {
            if point.len() != width || point.iter().any(|v| !v.is_finite()) {
                return Err(OperatorError::Failed(format!(
                    "supply finite points of {width} inputs"
                )));
            }
            let mut a = point.clone();
            for (l, (w, b)) in weights.iter().zip(biases).enumerate() {
                let mut z = b.clone();
                for (ai, row) in a.iter().zip(w) {
                    for (zj, wij) in z.iter_mut().zip(row) {
                        *zj += ai * wij;
                    }
                }
                if l < last {
                    for v in &mut z {
                        *v = act(*v);
                    }
                }
                a = z;
            }
            if a.iter().any(|v| !v.is_finite()) {
                return Err(OperatorError::Failed(
                    "the network mean is not finite".into(),
                ));
            }
            Ok(a)
        })
        .collect()
}

/// Each declared activation's slope in terms of its OUTPUT `a = act(z)` (learn-lab `_slope`).
fn activation_slope(name: &str) -> Option<fn(f64) -> f64> {
    Some(match name {
        "identity" => |_| 1.0,
        "logistic" => |a| a * (1.0 - a),
        "tanh" => |a| 1.0 - a * a,
        "relu" => |a| if a > 0.0 { 1.0 } else { 0.0 },
        _ => return None,
    })
}

/// Input gradients `(m, outputs, inputs)` of the network: the forward pass carrying the Jacobian,
/// `J <- act'(z) . (J W)` through each hidden layer and `J W` through the linear output.
///
/// # Errors
/// As [`predict_mean`].
pub fn predict_gradient(
    activation_name: &str,
    weights: &[Vec<Vec<f64>>],
    biases: &[Vec<f64>],
    points: &[Vec<f64>],
) -> Result<Vec<Vec<Vec<f64>>>, OperatorError> {
    predict_mean(activation_name, weights, biases, points)?;
    let act = activation(activation_name).ok_or_else(|| {
        OperatorError::Failed(format!(
            "network activation {activation_name:?} is not declared"
        ))
    })?;
    let slope = activation_slope(activation_name).ok_or_else(|| {
        OperatorError::Failed(format!(
            "network activation {activation_name:?} is not declared"
        ))
    })?;
    let width = weights[0].len();
    let last = weights.len() - 1;
    Ok(points
        .iter()
        .map(|point| {
            let mut a = point.clone();
            // jacobian[h][d] = d a_h / d x_d
            let mut jacobian: Vec<Vec<f64>> = (0..width)
                .map(|h| (0..width).map(|d| f64::from(u8::from(h == d))).collect())
                .collect();
            for (l, (w, b)) in weights.iter().zip(biases).enumerate() {
                let mut z = b.clone();
                let mut next = vec![vec![0.0; width]; b.len()];
                for ((ai, row), ji) in a.iter().zip(w).zip(&jacobian) {
                    for ((zj, wij), nj) in z.iter_mut().zip(row).zip(&mut next) {
                        *zj += ai * wij;
                        nj.iter_mut().zip(ji).for_each(|(n, s)| *n += wij * s);
                    }
                }
                if l < last {
                    for (zj, nj) in z.iter_mut().zip(&mut next) {
                        *zj = act(*zj);
                        let s = slope(*zj);
                        for v in nj.iter_mut() {
                            *v *= s;
                        }
                    }
                }
                a = z;
                jacobian = next;
            }
            jacobian
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gradient_of_one_hidden_layer_is_its_closed_form() {
        // y = 2 tanh(x0 - x1) - tanh(x0 + 2) + 0.5: dy/dx0 = 2 sech^2(x0 - x1) - sech^2(x0 + 2), dy/dx1 = -2 sech^2(x0 - x1).
        let w = [
            vec![vec![1.0, 1.0], vec![-1.0, 0.0]],
            vec![vec![2.0], vec![-1.0]],
        ];
        let b = [vec![0.0, 2.0], vec![0.5]];
        let (x0, x1) = (0.3, 0.8);
        let sech2 = |z: f64| 1.0 - z.tanh().powi(2);
        let g = predict_gradient("tanh", &w, &b, &[vec![x0, x1]]).unwrap();
        assert!((g[0][0][0] - (2.0 * sech2(x0 - x1) - sech2(x0 + 2.0))).abs() < 1e-15);
        assert!((g[0][0][1] + 2.0 * sech2(x0 - x1)).abs() < 1e-15);
    }

    #[test]
    fn one_hidden_layer_with_hand_set_weights() {
        // hidden h = act([x0 - x1, x0 + 2]), output y = 2 h0 - h1 + 0.5
        let w = [
            vec![vec![1.0, 1.0], vec![-1.0, 0.0]],
            vec![vec![2.0], vec![-1.0]],
        ];
        let b = [vec![0.0, 2.0], vec![0.5]];
        let (x0, x1) = (0.3, 0.8);
        let tanh = predict_mean("tanh", &w, &b, &[vec![x0, x1]]).unwrap()[0][0];
        let expected = 2.0 * (x0 - x1).tanh() - (x0 + 2.0_f64).tanh() + 0.5;
        assert!((tanh - expected).abs() < 1e-15);
        let relu = predict_mean("relu", &w, &b, &[vec![x0, x1]]).unwrap()[0][0];
        assert!((relu - (0.0 - (x0 + 2.0) + 0.5)).abs() < 1e-15);
        let logistic = predict_mean("logistic", &w, &b, &[vec![0.0, 0.0]]).unwrap()[0][0];
        let s = |z: f64| 1.0 / (1.0 + (-z).exp());
        assert!((logistic - (2.0 * 0.5 - s(2.0) + 0.5)).abs() < 1e-15);
    }

    #[test]
    fn an_undeclared_activation_or_unchained_layers_are_refused() {
        let w = [vec![vec![1.0]]];
        assert!(predict_mean("softplus", &w, &[vec![0.0]], &[vec![0.0]]).is_err());
        assert!(predict_mean("tanh", &w, &[vec![0.0, 1.0]], &[vec![0.0]]).is_err());
        assert!(predict_mean("tanh", &w, &[vec![0.0]], &[vec![0.0, 1.0]]).is_err());
    }
}
