//! End-to-end degree-2 polynomial inference parity check over 1,000 queries.

use learn_operators::polynomial::predict_mean;

#[test]
fn degree_two_three_input_batch_reproduces_exact_quadratic() {
    let exponents = vec![
        vec![1, 0, 0],
        vec![0, 1, 0],
        vec![0, 0, 1],
        vec![2, 0, 0],
        vec![1, 1, 0],
        vec![1, 0, 1],
        vec![0, 2, 0],
        vec![0, 1, 1],
        vec![0, 0, 2],
    ];
    let coefficients = vec![
        vec![2.0, 0.0],
        vec![0.0, 0.0],
        vec![0.0, 0.8],
        vec![0.0, 0.0],
        vec![0.0, 0.0],
        vec![0.3, 0.0],
        vec![-0.5, 0.0],
        vec![0.0, 1.2],
        vec![0.0, 0.0],
    ];
    let intercept = vec![1.5, -0.4];
    let points: Vec<Vec<f64>> = (0..1000)
        .map(|i| {
            let t = f64::from(i) / 1000.0;
            vec![0.2 + 0.6 * t, 0.8 - 0.5 * t, 0.3 + 0.4 * (1.0 - t)]
        })
        .collect();
    let out = predict_mean(3, &exponents, &coefficients, &intercept, &points).unwrap();
    assert_eq!(out.len(), 1000);
    for (p, y) in points.iter().zip(&out) {
        let want0 = 1.5 + 2.0 * p[0] - 0.5 * p[1] * p[1] + 0.3 * p[0] * p[2];
        let want1 = -0.4 + 0.8 * p[2] + 1.2 * p[1] * p[2];
        assert!((y[0] - want0).abs() < 1e-13);
        assert!((y[1] - want1).abs() < 1e-13);
    }
}
