//! Batched mean of fitted regression trees and their equal-weight ensembles: one CART tree,
//! a forest (random forest, extra trees) and bagged trees all evaluate as the mean of their trees' leaf values; the
//! ensemble's variance is the population spread of the tree means (learn-lab's bagging variance).

use crate::OperatorError;

/// One fitted tree as learn-lab's parallel node arrays; a leaf has `feature < 0` and predicts its `value` row.
pub struct Tree<'a> {
    pub feature: &'a [i64],
    pub threshold: &'a [f64],
    pub left: &'a [i64],
    pub right: &'a [i64],
    pub value: &'a [Vec<f64>],
}

impl Tree<'_> {
    fn check(&self, width: usize, outputs: usize) -> Result<(), OperatorError> {
        let n = self.value.len();
        let index = |i: i64| usize::try_from(i).ok().filter(|&i| i < n);
        let sound = n > 0
            && [
                self.feature.len(),
                self.threshold.len(),
                self.left.len(),
                self.right.len(),
            ]
            .iter()
            .all(|&l| l == n)
            && self
                .value
                .iter()
                .all(|v| v.len() == outputs && v.iter().all(|x| x.is_finite()))
            && (0..n).all(|i| {
                self.feature[i] < 0
                    || (usize::try_from(self.feature[i]).is_ok_and(|f| f < width)
                        && self.threshold[i].is_finite()
                        // children follow their parent (learn-lab appends them), so a walk always ends
                        && index(self.left[i]).is_some_and(|c| c > i)
                        && index(self.right[i]).is_some_and(|c| c > i))
            });
        if sound {
            Ok(())
        } else {
            Err(OperatorError::Failed(
                "supply a tree's parallel node arrays (feature, threshold, left, right, value) of one fit".into(),
            ))
        }
    }

    fn leaf(&self, point: &[f64]) -> &[f64] {
        let mut at = 0;
        while let Ok(f) = usize::try_from(self.feature[at]) {
            let next = if point[f] <= self.threshold[at] {
                self.left[at]
            } else {
                self.right[at]
            };
            at = usize::try_from(next).unwrap_or_default();
        }
        &self.value[at]
    }
}

/// Mean predictions and optional per-point ensemble variance across trees.
pub type TreePrediction = (Vec<Vec<f64>>, Option<Vec<Vec<f64>>>);

/// Mean (and, when asked, the spread of the tree means) at SI points already admitted by the fit's envelope.
///
/// # Errors
/// [`OperatorError::Failed`] for no trees, a malformed tree, or points of the wrong width.
pub fn predict(
    width: usize,
    trees: &[Tree<'_>],
    points: &[Vec<f64>],
    variance: bool,
) -> Result<TreePrediction, OperatorError> {
    let outputs = trees
        .first()
        .and_then(|t| t.value.first())
        .map_or(0, Vec::len);
    if width == 0 || outputs == 0 {
        return Err(OperatorError::Failed(
            "supply at least one fitted tree".into(),
        ));
    }
    for tree in trees {
        tree.check(width, outputs)?;
    }
    if points
        .iter()
        .any(|p| p.len() != width || p.iter().any(|v| !v.is_finite()))
    {
        return Err(OperatorError::Failed(format!(
            "supply finite points of {width} inputs"
        )));
    }
    #[allow(clippy::cast_precision_loss)] // a tree count
    let count = trees.len() as f64;
    let mut means = Vec::with_capacity(points.len());
    let mut spreads = Vec::with_capacity(if variance { points.len() } else { 0 });
    for point in points {
        let leaves: Vec<&[f64]> = trees.iter().map(|t| t.leaf(point)).collect();
        let mean: Vec<f64> = (0..outputs)
            .map(|c| leaves.iter().map(|l| l[c]).sum::<f64>() / count)
            .collect();
        if variance {
            spreads.push(
                (0..outputs)
                    .map(|c| leaves.iter().map(|l| (l[c] - mean[c]).powi(2)).sum::<f64>() / count)
                    .collect(),
            );
        }
        means.push(mean);
    }
    Ok((means, variance.then_some(spreads)))
}

#[cfg(test)]
mod tests {
    use super::*;

    type DepthTwoTree = (Vec<i64>, Vec<f64>, Vec<i64>, Vec<i64>, Vec<Vec<f64>>);

    /// Depth 2 on (x0, x1): x0 <= 0.5 ? (x1 <= 0.2 ? 1 : 2) : 3.
    fn depth_two() -> DepthTwoTree {
        (
            vec![0, 1, -1, -1, -1],
            vec![0.5, 0.2, 0.0, 0.0, 0.0],
            vec![1, 3, -1, -1, -1],
            vec![2, 4, -1, -1, -1],
            vec![vec![2.0], vec![1.5], vec![3.0], vec![1.0], vec![2.0]],
        )
    }

    #[test]
    fn a_hand_built_depth_two_tree_routes_each_point_to_its_leaf() {
        let (feature, threshold, left, right, value) = depth_two();
        let tree = Tree {
            feature: &feature,
            threshold: &threshold,
            left: &left,
            right: &right,
            value: &value,
        };
        let points = [
            vec![0.1, 0.1],
            vec![0.5, 0.9],
            vec![0.9, 0.0],
            vec![0.3, 0.2],
        ];
        let (mean, spread) = predict(2, &[tree], &points, false).unwrap();
        assert_eq!(mean, [[1.0], [2.0], [3.0], [1.0]]);
        assert!(spread.is_none());
    }

    #[test]
    fn an_ensemble_averages_its_trees_and_spreads_their_means() {
        let (feature, threshold, left, right, value) = depth_two();
        let stump_value = [vec![5.0]];
        let trees = [
            Tree {
                feature: &feature,
                threshold: &threshold,
                left: &left,
                right: &right,
                value: &value,
            },
            Tree {
                feature: &[-1],
                threshold: &[0.0],
                left: &[-1],
                right: &[-1],
                value: &stump_value,
            },
        ];
        let (mean, spread) = predict(2, &trees, &[vec![0.9, 0.0]], true).unwrap();
        assert_eq!(mean, [[4.0]]);
        assert_eq!(spread.unwrap(), [[1.0]]);
    }

    #[test]
    fn a_cyclic_or_ragged_tree_is_refused() {
        let v = [vec![1.0], vec![2.0]];
        let cyclic = Tree {
            feature: &[0, 0],
            threshold: &[0.0, 0.0],
            left: &[1, 0],
            right: &[1, 0],
            value: &v,
        };
        assert!(predict(1, &[cyclic], &[vec![0.0]], false).is_err());
        let ragged = Tree {
            feature: &[-1],
            threshold: &[],
            left: &[-1],
            right: &[-1],
            value: &v[..1],
        };
        assert!(predict(1, &[ragged], &[vec![0.0]], false).is_err());
    }
}
