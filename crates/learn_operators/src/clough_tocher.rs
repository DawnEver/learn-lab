//! Batched mean of a fitted Clough-Tocher interpolant (learn-lab `FittedCloughTocher`).
//!
//! learn-lab stores only the nodes `(n, 2)`, the values `(n, outputs)` and the gradient-estimate settings, and
//! rebuilds `scipy.interpolate.CloughTocher2DInterpolator` from them; so does this kernel: the nodes' 2D Delaunay
//! triangulation (Bowyer-Watson using exact Shewchuk `orient2d`/`incircle` predicates), the nodal gradients by the
//! global curvature-minimizing Gauss-Seidel estimate (scipy's `estimate_gradients_2d_global`), then the C1 piecewise
//! cubic on each triangle's three Clough-Tocher sub-triangles. A point outside every triangle is refused, as
//! learn-lab refuses it: an interpolant never extrapolates.
//!
//! Where the nodes hold four or more cocircular points (a regular grid) the Delaunay diagonal is a free choice and
//! may differ from Qhull's; the surface then differs from scipy's inside those cells while staying C1 and exact on
//! the nodes and on every plane.

use std::collections::HashMap;

use robust::{Coord, incircle, orient2d};

use crate::OperatorError;

/// A point counts as inside a triangle down to this barycentric coordinate (scipy's `find_simplex` epsilon).
const INSIDE: f64 = 100.0 * f64::EPSILON;

fn failed(what: impl Into<String>) -> OperatorError {
    OperatorError::Failed(what.into())
}

fn coord(p: [f64; 2]) -> Coord<f64> {
    Coord { x: p[0], y: p[1] }
}

/// Unconstrained 2D Delaunay triangulation via Bowyer-Watson with exact Shewchuk predicates.
///
/// Every returned triangle is oriented counter-clockwise (`orient2d > 0`).
///
/// # Errors
/// [`OperatorError::Failed`] for fewer than 3 nodes, non-finite coordinates, duplicate nodes, or collinear nodes.
pub fn delaunay_2d(nodes: &[[f64; 2]]) -> Result<Vec<[usize; 3]>, OperatorError> {
    let n = nodes.len();
    if n < 3 {
        return Err(failed("a 2D triangulation requires at least 3 nodes"));
    }
    if nodes.iter().any(|p| !p[0].is_finite() || !p[1].is_finite()) {
        return Err(failed(
            "every triangulation node must have finite coordinates",
        ));
    }
    let (mut min_x, mut max_x) = (nodes[0][0], nodes[0][0]);
    let (mut min_y, mut max_y) = (nodes[0][1], nodes[0][1]);
    for &[x, y] in &nodes[1..] {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    let span = (max_x - min_x).max(max_y - min_y);
    if span == 0.0 {
        return Err(failed("triangulation nodes are coincident"));
    }
    let dup_tol = 1e-12 * span;
    for i in 0..n {
        for j in (i + 1)..n {
            if (nodes[i][0] - nodes[j][0]).hypot(nodes[i][1] - nodes[j][1]) <= dup_tol {
                return Err(failed(format!(
                    "duplicate triangulation nodes at indices {i} and {j}"
                )));
            }
        }
    }
    // Check non-collinearity against the first two distinct nodes.
    let mut non_collinear = false;
    for k in 2..n {
        if orient2d(coord(nodes[0]), coord(nodes[1]), coord(nodes[k])) != 0.0 {
            non_collinear = true;
            break;
        }
    }
    if !non_collinear {
        return Err(failed("triangulation nodes are collinear"));
    }

    // Super-triangle strictly enclosing all nodes with generous margin.
    let cx = f64::midpoint(min_x, max_x);
    let cy = f64::midpoint(min_y, max_y);
    let radius = 16.0 * span;
    let mut pts = nodes.to_vec();
    let s0 = n;
    let s1 = n + 1;
    let s2 = n + 2;
    pts.push([cx - 2.0 * radius, cy - radius]);
    pts.push([cx + 2.0 * radius, cy - radius]);
    pts.push([cx, cy + 2.0 * radius]);

    let mut tris: Vec<[usize; 3]> = vec![[s0, s1, s2]];
    for i in 0..n {
        let p = coord(pts[i]);
        let mut bad = Vec::new();
        for (t_idx, &[a, b, c]) in tris.iter().enumerate() {
            // `incircle` > 0 when p lies strictly inside the circumcircle of CCW (a, b, c).
            if incircle(coord(pts[a]), coord(pts[b]), coord(pts[c]), p) > 0.0 {
                bad.push(t_idx);
            }
        }
        // Collect directed boundary edges of the polygonal cavity (edges not shared by two bad triangles).
        let mut edge_counts: HashMap<(usize, usize), usize> = HashMap::new();
        for &t_idx in &bad {
            let tri = tris[t_idx];
            for k in 0..3 {
                let u = tri[k];
                let v = tri[(k + 1) % 3];
                let key = if u < v { (u, v) } else { (v, u) };
                *edge_counts.entry(key).or_insert(0) += 1;
            }
        }
        let mut boundary: Vec<(usize, usize)> = Vec::new();
        for &t_idx in &bad {
            let tri = tris[t_idx];
            for k in 0..3 {
                let u = tri[k];
                let v = tri[(k + 1) % 3];
                let key = if u < v { (u, v) } else { (v, u) };
                if edge_counts[&key] == 1 {
                    boundary.push((u, v));
                }
            }
        }
        // Remove bad triangles in reverse index order.
        bad.sort_unstable();
        for t_idx in bad.into_iter().rev() {
            tris.swap_remove(t_idx);
        }
        // Re-triangulate the cavity with CCW triangles.
        for (u, v) in boundary {
            let o = orient2d(coord(pts[u]), coord(pts[v]), p);
            if o > 0.0 {
                tris.push([u, v, i]);
            } else if o < 0.0 {
                tris.push([v, u, i]);
            }
        }
    }

    // Drop every triangle referencing a super-triangle vertex.
    tris.retain(|tri| tri.iter().all(|&v| v < n));
    if tris.is_empty() {
        return Err(failed("triangulation produced no triangles"));
    }
    Ok(tris)
}

/// The fitted interpolant's triangulation, triangle neighbors and nodal gradients `(outputs, n, 2)`.
struct Surface<'a> {
    nodes: &'a [[f64; 2]],
    values: &'a [Vec<f64>],
    triangles: Vec<[usize; 3]>,
    /// The triangle across the edge opposite each vertex, if any.
    neighbors: Vec<[Option<usize>; 3]>,
    gradients: Vec<Vec<[f64; 2]>>,
}

/// `(b0, b1, b2)` of `point` in the triangle `(v0, v1, v2)`.
fn barycentric(corners: [[f64; 2]; 3], point: [f64; 2]) -> [f64; 3] {
    let [v0, v1, v2] = corners;
    let det = (v1[0] - v0[0]) * (v2[1] - v0[1]) - (v2[0] - v0[0]) * (v1[1] - v0[1]);
    let b1 = ((point[0] - v0[0]) * (v2[1] - v0[1]) - (v2[0] - v0[0]) * (point[1] - v0[1])) / det;
    let b2 = ((v1[0] - v0[0]) * (point[1] - v0[1]) - (point[0] - v0[0]) * (v1[1] - v0[1])) / det;
    [1.0 - b1 - b2, b1, b2]
}

fn neighbors(triangles: &[[usize; 3]]) -> Vec<[Option<usize>; 3]> {
    let mut by_edge = HashMap::new();
    for (t, tri) in triangles.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (tri[(k + 1) % 3], tri[(k + 2) % 3]);
            by_edge
                .entry((a.min(b), a.max(b)))
                .or_insert_with(Vec::new)
                .push(t);
        }
    }
    triangles
        .iter()
        .enumerate()
        .map(|(t, tri)| {
            std::array::from_fn(|k| {
                let (a, b) = (tri[(k + 1) % 3], tri[(k + 2) % 3]);
                by_edge[&(a.min(b), a.max(b))]
                    .iter()
                    .copied()
                    .find(|&o| o != t)
            })
        })
        .collect()
}

/// scipy's `estimate_gradients_2d_global` for one value column: Gauss-Seidel sweeps over the nodes, each solving
/// its 2x2 curvature-minimizing system over its edges, until the largest relative change is below `tolerance` or
/// `max_iterations` sweeps ran.
fn estimate(
    nodes: &[[f64; 2]],
    adjacent: &[Vec<usize>],
    data: &[f64],
    tolerance: f64,
    max_iterations: usize,
) -> Vec<[f64; 2]> {
    let mut y = vec![[0.0; 2]; nodes.len()];
    for _ in 0..max_iterations {
        let mut err: f64 = 0.0;
        for i in 0..nodes.len() {
            let (mut q, mut s) = ([0.0; 3], [0.0; 2]);
            for &j in &adjacent[i] {
                let (ex, ey) = (nodes[j][0] - nodes[i][0], nodes[j][1] - nodes[i][1]);
                let l3 = ex.hypot(ey).powi(3);
                let df2 = -ex * y[j][0] - ey * y[j][1];
                q[0] += 4.0 * ex * ex / l3;
                q[1] += 4.0 * ex * ey / l3;
                q[2] += 4.0 * ey * ey / l3;
                let lhs = 6.0 * (data[i] - data[j]) - 2.0 * df2;
                s[0] += lhs * ex / l3;
                s[1] += lhs * ey / l3;
            }
            let det = q[0] * q[2] - q[1] * q[1];
            let r = [
                (q[2] * s[0] - q[1] * s[1]) / det,
                (-q[1] * s[0] + q[0] * s[1]) / det,
            ];
            let change = (y[i][0] + r[0]).abs().max((y[i][1] + r[1]).abs());
            y[i] = [-r[0], -r[1]];
            err = err.max(change / 1.0_f64.max(r[0].abs().max(r[1].abs())));
        }
        if err < tolerance {
            break;
        }
    }
    y
}

impl<'a> Surface<'a> {
    fn fit(
        nodes: &'a [[f64; 2]],
        values: &'a [Vec<f64>],
        triangles: Vec<[usize; 3]>,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<Self, OperatorError> {
        let outputs = values.first().map_or(0, Vec::len);
        if nodes.len() != values.len()
            || outputs == 0
            || values
                .iter()
                .any(|v| v.len() != outputs || v.iter().any(|x| !x.is_finite()))
            || tolerance.is_nan()
            || tolerance <= 0.0
            || max_iterations == 0
        {
            return Err(failed(
                "supply finite nodes (n, 2), values (n, outputs), tolerance > 0 and max_iterations >= 1 of one fit",
            ));
        }
        if triangles.is_empty()
            || triangles
                .iter()
                .any(|tri| tri.iter().any(|&idx| idx >= nodes.len()))
        {
            return Err(failed(
                "the Clough-Tocher triangulation is empty or references an out-of-range node",
            ));
        }
        let mut adjacent = vec![Vec::new(); nodes.len()];
        for tri in &triangles {
            for k in 0..3 {
                let (a, b) = (tri[k], tri[(k + 1) % 3]);
                if !adjacent[a].contains(&b) {
                    adjacent[a].push(b);
                    adjacent[b].push(a);
                }
            }
        }
        let gradients = (0..outputs)
            .map(|o| {
                let data: Vec<f64> = values.iter().map(|v| v[o]).collect();
                estimate(nodes, &adjacent, &data, tolerance, max_iterations)
            })
            .collect();
        Ok(Self {
            nodes,
            values,
            neighbors: neighbors(&triangles),
            triangles,
            gradients,
        })
    }

    fn corners(&self, t: usize) -> [[f64; 2]; 3] {
        self.triangles[t].map(|v| self.nodes[v])
    }

    /// The triangle holding `x` and its barycentric coordinates, else None.
    fn locate(&self, x: [f64; 2]) -> Option<(usize, [f64; 3])> {
        (0..self.triangles.len())
            .map(|t| (t, barycentric(self.corners(t), x)))
            .find(|(_, b)| b.iter().all(|&v| v >= -INSIDE))
    }

    /// scipy's `_clough_tocher_2d_single`: the cubic Bezier ordinates of the three sub-triangles, the free
    /// cross-boundary ordinates fixed so the derivative across each edge is linear along it (toward the
    /// neighbor's centroid, or perpendicular-like `-1/2` on the hull), evaluated in the sub-triangle holding `b`.
    #[allow(
        clippy::many_single_char_names,
        clippy::similar_names,
        clippy::float_cmp, // scipy picks the sub-triangle by an exact zero
        clippy::too_many_lines // the Bezier ordinates in scipy's order
    )]
    fn value(&self, t: usize, b: [f64; 3], output: usize) -> f64 {
        let tri = self.triangles[t];
        let [p1, p2, p3] = self.corners(t);
        let e12 = [p2[0] - p1[0], p2[1] - p1[1]];
        let e23 = [p3[0] - p2[0], p3[1] - p2[1]];
        let e31 = [p1[0] - p3[0], p1[1] - p3[1]];
        let f = tri.map(|v| self.values[v][output]);
        let df = tri.map(|v| self.gradients[output][v]);
        let dot = |g: [f64; 2], e: [f64; 2]| g[0] * e[0] + g[1] * e[1];
        let (df12, df21) = (dot(df[0], e12), -dot(df[1], e12));
        let (df23, df32) = (dot(df[1], e23), -dot(df[2], e23));
        let (df31, df13) = (dot(df[2], e31), -dot(df[0], e31));

        let c3000 = f[0];
        let c2100 = (df12 + 3.0 * c3000) / 3.0;
        let c2010 = (df13 + 3.0 * c3000) / 3.0;
        let c0300 = f[1];
        let c1200 = (df21 + 3.0 * c0300) / 3.0;
        let c0210 = (df23 + 3.0 * c0300) / 3.0;
        let c0030 = f[2];
        let c1020 = (df31 + 3.0 * c0030) / 3.0;
        let c0120 = (df32 + 3.0 * c0030) / 3.0;
        let c2001 = (c2100 + c2010 + c3000) / 3.0;
        let c0201 = (c1200 + c0300 + c0210) / 3.0;
        let c0021 = (c1020 + c0120 + c0030) / 3.0;

        let g: [f64; 3] = std::array::from_fn(|k| {
            let Some(o) = self.neighbors[t][k] else {
                return -0.5;
            };
            let q = self.corners(o);
            let center = [
                (q[0][0] + q[1][0] + q[2][0]) / 3.0,
                (q[0][1] + q[1][1] + q[2][1]) / 3.0,
            ];
            let c = barycentric([p1, p2, p3], center);
            let (u, v) = match k {
                0 => (c[2], c[1]),
                1 => (c[0], c[2]),
                _ => (c[1], c[0]),
            };
            (2.0 * u + v - 1.0) / (2.0 - 3.0 * u - 3.0 * v)
        });

        let c0111 = (g[0] * (-c0300 + 3.0 * c0210 - 3.0 * c0120 + c0030)
            + (-c0300 + 2.0 * c0210 - c0120 + c0021 + c0201))
            / 2.0;
        let c1011 = (g[1] * (-c0030 + 3.0 * c1020 - 3.0 * c2010 + c3000)
            + (-c0030 + 2.0 * c1020 - c2010 + c2001 + c0021))
            / 2.0;
        let c1101 = (g[2] * (-c3000 + 3.0 * c2100 - 3.0 * c1200 + c0300)
            + (-c3000 + 2.0 * c2100 - c1200 + c2001 + c0201))
            / 2.0;
        let c1002 = (c1101 + c1011 + c2001) / 3.0;
        let c0102 = (c1101 + c0111 + c0201) / 3.0;
        let c0012 = (c1011 + c0111 + c0021) / 3.0;
        let c0003 = (c1002 + c0102 + c0012) / 3.0;

        let low = b[0].min(b[1]).min(b[2]);
        let (b1, b2, b3, b4) = (b[0] - low, b[1] - low, b[2] - low, 3.0 * low);
        if b1 == 0.0 {
            b2.powi(3) * c0300
                + 3.0 * b2 * b2 * b3 * c0210
                + 3.0 * b2 * b3 * b3 * c0120
                + b3.powi(3) * c0030
                + 3.0 * b2 * b2 * b4 * c0201
                + 6.0 * b2 * b3 * b4 * c0111
                + 3.0 * b3 * b3 * b4 * c0021
                + 3.0 * b2 * b4 * b4 * c0102
                + 3.0 * b3 * b4 * b4 * c0012
                + b4.powi(3) * c0003
        } else if b2 == 0.0 {
            b3.powi(3) * c0030
                + 3.0 * b3 * b3 * b1 * c1020
                + 3.0 * b3 * b1 * b1 * c2010
                + b1.powi(3) * c3000
                + 3.0 * b3 * b3 * b4 * c0021
                + 6.0 * b1 * b3 * b4 * c1011
                + 3.0 * b1 * b1 * b4 * c2001
                + 3.0 * b3 * b4 * b4 * c0012
                + 3.0 * b1 * b4 * b4 * c1002
                + b4.powi(3) * c0003
        } else {
            b1.powi(3) * c3000
                + 3.0 * b1 * b1 * b2 * c2100
                + 3.0 * b1 * b2 * b2 * c1200
                + b2.powi(3) * c0300
                + 3.0 * b1 * b1 * b4 * c2001
                + 6.0 * b1 * b2 * b4 * c1101
                + 3.0 * b2 * b2 * b4 * c0201
                + 3.0 * b1 * b4 * b4 * c1002
                + 3.0 * b2 * b4 * b4 * c0102
                + b4.powi(3) * c0003
        }
    }
}

/// Evaluate SI points already admitted by the fit's hull using a caller-supplied triangulation;
/// `nodes` `(n, 2)`, `values` `(n, outputs)`.
///
/// # Errors
/// [`OperatorError::Failed`] for malformed state, invalid triangulation, a point not of two finite inputs,
/// or a point outside every triangle (named by row, as learn-lab refuses it).
pub fn predict_mean_with_triangulation(
    nodes: &[Vec<f64>],
    values: &[Vec<f64>],
    triangles: Vec<[usize; 3]>,
    tolerance: f64,
    max_iterations: usize,
    points: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, OperatorError> {
    let nodes: Vec<[f64; 2]> = nodes
        .iter()
        .map(|p| match p.as_slice() {
            [x, y] => Ok([*x, *y]),
            _ => Err(failed("a Clough-Tocher node has two inputs")),
        })
        .collect::<Result<_, _>>()?;
    let surface = Surface::fit(&nodes, values, triangles, tolerance, max_iterations)?;
    let outputs = values[0].len();
    points
        .iter()
        .enumerate()
        .map(|(row, p)| {
            let x = match p.as_slice() {
                [a, b] if a.is_finite() && b.is_finite() => [*a, *b],
                _ => {
                    return Err(failed(
                        "a Clough-Tocher interpolant takes points of two finite inputs",
                    ));
                }
            };
            let (t, b) = surface.locate(x).ok_or_else(|| {
                failed(format!(
                    "point row {row} = {p:?} lies outside every triangle of the Clough-Tocher nodes; an interpolant \
                     never extrapolates -- classify against the fit's hull and answer outside it yourself"
                ))
            })?;
            Ok((0..outputs).map(|o| surface.value(t, b, o)).collect())
        })
        .collect()
}

/// Evaluate SI points already admitted by the fit's hull; `nodes` `(n, 2)`, `values` `(n, outputs)`.
///
/// Builds the 2D Delaunay triangulation with [`delaunay_2d`] and evaluates the C1 piecewise cubic.
///
/// # Errors
/// [`OperatorError::Failed`] for malformed state, nodes that do not triangulate (collinear, repeated), a point
/// not of two finite inputs, or a point outside every triangle (named by row, as learn-lab refuses it).
pub fn predict_mean(
    nodes: &[Vec<f64>],
    values: &[Vec<f64>],
    tolerance: f64,
    max_iterations: usize,
    points: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, OperatorError> {
    let pts: Vec<[f64; 2]> = nodes
        .iter()
        .map(|p| match p.as_slice() {
            [x, y] => Ok([*x, *y]),
            _ => Err(failed("a Clough-Tocher node has two inputs")),
        })
        .collect::<Result<_, _>>()?;
    let triangles = delaunay_2d(&pts)
        .map_err(|why| failed(format!("the Clough-Tocher nodes do not triangulate: {why}")))?;
    predict_mean_with_triangulation(nodes, values, triangles, tolerance, max_iterations, points)
}

#[cfg(test)]
#[path = "clough_tocher_tests.rs"]
mod tests;
