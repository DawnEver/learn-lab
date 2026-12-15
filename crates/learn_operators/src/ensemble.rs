//! The weighted combination of member predictions: each member is
//! evaluated by its own native family kernel; this module only mixes them. With weights `w` (summing to one):
//! `mean = sum w_i mu_i`, `variance = max(sum w_i (var_i + mu_i^2) - mean^2, 0)` (the mixture's law of total
//! variance; a member without its own variance contributes `var_i = 0`, a bag's spread of member means), and
//! `gradient = sum w_i grad_i`.

use super::gaussian_process::{Prediction, failed};
use crate::OperatorError;

/// Mix `members` (one [`Prediction`] each, over the same points) by `weights`; `variance` asks for the mixture's.
///
/// # Errors
/// [`OperatorError::Failed`] for weights that are not finite, nonnegative and summing to one, members of unlike
/// shapes, or a gradient asked of a member that has none.
pub fn combine(
    weights: &[f64],
    members: &[Prediction],
    variance: bool,
    gradient: bool,
) -> Result<Prediction, OperatorError> {
    let total: f64 = weights.iter().sum();
    if members.is_empty()
        || weights.len() != members.len()
        || weights.iter().any(|w| !(w.is_finite() && *w >= 0.0))
        || (total - 1.0).abs() > 1e-9
    {
        return Err(failed(
            "supply one finite nonnegative weight per member, summing to one",
        ));
    }
    let first = &members[0].mean;
    let shape = |m: &Vec<Vec<f64>>| {
        m.len() == first.len() && m.iter().zip(first).all(|(a, b)| a.len() == b.len())
    };
    if members.iter().any(|p| !shape(&p.mean)) {
        return Err(failed("supply member means of one shape (points, outputs)"));
    }
    if gradient && members.iter().any(|p| p.gradient.is_none()) {
        return Err(failed(
            "every member must give a gradient for the mixture to give one",
        ));
    }
    let mut mean: Vec<Vec<f64>> = first.iter().map(|r| vec![0.0; r.len()]).collect();
    let mut second = mean.clone();
    let mut grad: Vec<Vec<Vec<f64>>> = if gradient {
        let Some(first_grad) = members[0].gradient.as_ref() else {
            return Err(failed(
                "every member must give a gradient for the mixture to give one",
            ));
        };
        first_grad
            .iter()
            .map(|r| r.iter().map(|o| vec![0.0; o.len()]).collect())
            .collect()
    } else {
        Vec::new()
    };
    for (w, p) in weights.iter().zip(members) {
        for (i, row) in p.mean.iter().enumerate() {
            for (k, mu) in row.iter().enumerate() {
                let own = p.variance.as_ref().map_or(0.0, |v| v[i][k]);
                mean[i][k] += w * mu;
                second[i][k] += w * (own + mu * mu);
            }
        }
        if let Some(g) = p.gradient.as_ref().filter(|_| gradient) {
            if g.len() != grad.len() {
                return Err(failed(
                    "supply member gradients of one shape (points, outputs, inputs)",
                ));
            }
            for (acc, row) in grad.iter_mut().zip(g) {
                for (a, o) in acc.iter_mut().zip(row) {
                    a.iter_mut().zip(o).for_each(|(x, s)| *x += w * s);
                }
            }
        }
    }
    let var = variance.then(|| {
        second
            .iter()
            .zip(&mean)
            .map(|(s, m)| s.iter().zip(m).map(|(s, m)| (s - m * m).max(0.0)).collect())
            .collect()
    });
    Ok(Prediction {
        mean,
        variance: var,
        gradient: gradient.then_some(grad),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn member(mean: f64, var: Option<f64>, slope: f64) -> Prediction {
        Prediction {
            mean: vec![vec![mean]],
            variance: var.map(|v| vec![vec![v]]),
            gradient: Some(vec![vec![vec![slope]]]),
        }
    }

    /// Two members 1 and 3 weighted 1/4, 3/4: mean 2.5; with own variances 0.5 and 1 the mixture's is
    /// 1/4 (0.5 + 1) + 3/4 (1 + 9) - 6.25 = 1.625; an equal-weight bag without own variance gives the spread 1.
    #[test]
    fn a_mixture_follows_the_law_of_total_variance() {
        let p = combine(
            &[0.25, 0.75],
            &[member(1.0, Some(0.5), 2.0), member(3.0, Some(1.0), -2.0)],
            true,
            true,
        )
        .unwrap();
        assert!((p.mean[0][0] - 2.5).abs() < 1e-15);
        assert!((p.variance.unwrap()[0][0] - 1.625).abs() < 1e-15);
        assert!((p.gradient.unwrap()[0][0][0] - -1.0).abs() < 1e-15);
        let bag = combine(
            &[0.5, 0.5],
            &[member(1.0, None, 0.0), member(3.0, None, 0.0)],
            true,
            false,
        )
        .unwrap();
        assert!((bag.variance.unwrap()[0][0] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn weights_that_do_not_sum_to_one_are_refused() {
        assert!(
            combine(
                &[0.5, 0.6],
                &[member(1.0, None, 0.0), member(2.0, None, 0.0)],
                false,
                false
            )
            .is_err()
        );
    }
}
