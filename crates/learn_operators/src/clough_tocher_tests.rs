//! Against analytic references: the nodes reproduced, a plane exact everywhere, C1 across an interior edge,
//! and refusals outside the hull or of malformed state.

use super::*;

/// Scattered nodes in the unit square, no four cocircular.
fn nodes() -> Vec<Vec<f64>> {
    [
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.05],
        [0.41, 0.37],
        [0.73, 0.21],
        [0.22, 0.81],
        [0.66, 0.69],
        [0.13, 0.48],
        [0.91, 0.55],
    ]
    .iter()
    .map(|p| p.to_vec())
    .collect()
}

fn sampled(f: impl Fn(f64, f64) -> f64) -> Vec<Vec<f64>> {
    nodes().iter().map(|p| vec![f(p[0], p[1])]).collect()
}

fn bowl(x: f64, y: f64) -> f64 {
    (3.0 * x).sin() + x * y * y
}

#[test]
fn every_node_is_reproduced() {
    let values = sampled(bowl);
    let m = predict_mean(&nodes(), &values, 1e-6, 400, &nodes()).unwrap();
    for (got, want) in m.iter().zip(&values) {
        assert!((got[0] - want[0]).abs() < 1e-12, "{got:?} vs {want:?}");
    }
}

#[test]
fn a_plane_is_exact_everywhere_inside_the_hull() {
    let plane = |x: f64, y: f64| 2.0 * x - 3.0 * y + 0.5;
    let values: Vec<Vec<f64>> = nodes()
        .iter()
        .map(|p| vec![plane(p[0], p[1]), -plane(p[0], p[1])])
        .collect();
    let points: Vec<Vec<f64>> = (0..9)
        .flat_map(|i| {
            (0..9).map(move |j| vec![0.05 + 0.1 * f64::from(i), 0.05 + 0.1 * f64::from(j)])
        })
        .collect();
    let m = predict_mean(&nodes(), &values, 1e-12, 2000, &points).unwrap();
    for (p, got) in points.iter().zip(&m) {
        let want = plane(p[0], p[1]);
        assert!(
            (got[0] - want).abs() < 1e-9 && (got[1] + want).abs() < 1e-9,
            "{p:?}: {got:?}"
        );
    }
}

#[test]
fn the_surface_and_its_slope_are_continuous_across_an_interior_edge() {
    let values = sampled(bowl);
    let flat: Vec<[f64; 2]> = nodes().iter().map(|p| [p[0], p[1]]).collect();
    let tris = delaunay_2d(&flat).unwrap();
    let surface = Surface::fit(&flat, &values, tris, 1e-6, 400).unwrap();
    let (tri_idx, edge_idx) = (0..surface.triangles.len())
        .flat_map(|t| (0..3).map(move |k| (t, k)))
        .find(|&(t, k)| surface.neighbors[t][k].is_some())
        .unwrap();
    let tri = surface.triangles[tri_idx];
    let (v0, v1) = (flat[tri[(edge_idx + 1) % 3]], flat[tri[(edge_idx + 2) % 3]]);
    let mid = [0.6 * v0[0] + 0.4 * v1[0], 0.6 * v0[1] + 0.4 * v1[1]];
    let normal = [v1[1] - v0[1], v0[0] - v1[0]];
    let step = 1e-6;
    let at = |offset: f64| {
        let query = vec![mid[0] + offset * normal[0], mid[1] + offset * normal[1]];
        predict_mean(&nodes(), &values, 1e-6, 400, &[query]).unwrap()[0][0]
    };
    let (left, center, right) = (at(-step), at(0.0), at(step));
    let (left2, right2) = (at(-2.0 * step), at(2.0 * step));
    assert!((left - center).abs() < 1e-5 && (right - center).abs() < 1e-5);
    let slope_left = (center - left2) / (2.0 * step);
    let slope_right = (right2 - center) / (2.0 * step);
    assert!(
        (slope_left - slope_right).abs() < 1e-4,
        "slope jumps across the edge: {slope_left} vs {slope_right}"
    );
}

#[test]
fn a_point_outside_the_hull_or_malformed_state_is_refused() {
    let values = sampled(bowl);
    let outside = predict_mean(&nodes(), &values, 1e-6, 400, &[vec![1.5, 0.5]]);
    assert!(matches!(outside, Err(OperatorError::Failed(w)) if w.contains("row 0")));
    assert!(predict_mean(&nodes(), &values[1..], 1e-6, 400, &[vec![0.5, 0.5]]).is_err());
    let line: Vec<Vec<f64>> = (0..4).map(|i| vec![f64::from(i), f64::from(i)]).collect();
    assert!(predict_mean(&line, &values[..4], 1e-6, 400, &[vec![0.5, 0.5]]).is_err());
}

#[test]
fn the_scattered_bowl_matches_learn_lab_predict() {
    // learn-lab 15a02d3 `CloughTocher().fit(nodes, bowl).predict(points)` (scipy CloughTocher2DInterpolator,
    // tol 1e-6): the gradient estimate stops at a relative change below 1e-6, so agreement is to that order.
    let points = [
        [0.3, 0.3],
        [0.5, 0.5],
        [0.8, 0.4],
        [0.2, 0.6],
        [0.6, 0.9],
        [0.95, 0.9],
        [0.05, 0.1],
    ];
    let reference = [
        0.787_015_848_139_286,
        1.137_989_438_457_295_5,
        0.842_119_771_359_700_2,
        0.659_214_059_439_367_2,
        1.239_699_233_349_226_7,
        1.073_087_365_629_375,
        0.136_603_839_942_393_47,
    ];
    let points: Vec<Vec<f64>> = points.iter().map(|p| p.to_vec()).collect();
    let m = predict_mean(&nodes(), &sampled(bowl), 1e-6, 400, &points).unwrap();
    for ((p, got), want) in points.iter().zip(&m).zip(reference) {
        assert!(
            (got[0] - want).abs() < 1e-5,
            "{p:?}: {} vs learn-lab {want}",
            got[0]
        );
    }
}

#[test]
fn delaunay_2d_refuses_too_few_nonfinite_duplicate_and_collinear_nodes() {
    assert!(delaunay_2d(&[[0.0, 0.0], [1.0, 0.0]]).is_err());
    assert!(delaunay_2d(&[[0.0, 0.0], [1.0, 0.0], [f64::NAN, 1.0]]).is_err());
    assert!(delaunay_2d(&[[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]]).is_err());
    assert!(delaunay_2d(&[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]).is_err());
}

#[test]
fn predict_mean_with_triangulation_accepts_caller_triangles_and_refuses_bad_indices() {
    let linear = |x: f64, y: f64| 1.5 - 2.0 * x + 0.7 * y;
    let square = vec![
        vec![0.0, 0.0],
        vec![1.0, 0.0],
        vec![1.0, 1.0],
        vec![0.0, 1.0],
    ];
    let vals: Vec<Vec<f64>> = square.iter().map(|p| vec![linear(p[0], p[1])]).collect();
    let tris = vec![[0, 1, 2], [0, 2, 3]];
    let got = predict_mean_with_triangulation(
        &square,
        &vals,
        tris,
        1e-12,
        400,
        &[vec![0.25, 0.75], vec![0.8, 0.2]],
    )
    .unwrap();
    assert!((got[0][0] - linear(0.25, 0.75)).abs() < 1e-9);
    assert!((got[1][0] - linear(0.8, 0.2)).abs() < 1e-9);
    assert!(
        predict_mean_with_triangulation(
            &square,
            &vals,
            vec![[0, 1, 9]],
            1e-9,
            200,
            &[vec![0.5, 0.5]]
        )
        .is_err()
    );
}
