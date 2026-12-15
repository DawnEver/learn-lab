//! The one dispatch against analytic references: a power law, a composite law with residual, a mixture, refusals.

use super::*;

fn power_law(family: &str, exponents: Vec<Vec<f64>>, level: f64) -> Model {
    Model {
        family: family.into(),
        state: State::PowerLaw {
            exponents,
            level: vec![level],
        },
    }
}

/// `y = 2 x0 + 3 x1 + 1` as a degree-1 polynomial in two inputs.
fn plane() -> Model {
    Model {
        family: "polynomial".into(),
        state: State::Polynomial {
            input_width: 2,
            exponents: vec![vec![1, 0], vec![0, 1]],
            coefficients: vec![vec![2.0], vec![3.0]],
            intercept: vec![1.0],
        },
    }
}

fn neighbors() -> Model {
    Model {
        family: "nearest_neighbors".into(),
        state: State::NearestNeighbors {
            k: 1,
            weights: "uniform".into(),
            x: vec![vec![1.0, 1.0]],
            y: vec![vec![4.0]],
        },
    }
}

#[test]
fn a_power_law_dispatches_to_its_kernel_in_mean_and_gradient() {
    // y = e x0^2 x1^-1 at (2, 4): e, slope [e, -e / 4]
    let p = predict(
        &power_law("power_law", vec![vec![2.0], vec![-1.0]], 1.0),
        &[vec![2.0, 4.0]],
        false,
        true,
    )
    .unwrap();
    let e = 1.0_f64.exp();
    assert!((p.mean[0][0] - e).abs() < 1e-12);
    let g = &p.gradient.unwrap()[0][0];
    assert!((g[0] - e).abs() < 1e-12 && (g[1] + e / 4.0).abs() < 1e-12);
}

#[test]
fn a_law_residual_reads_its_residual_on_the_unit_box() {
    // law: power law x0 (exponent 1, level 0); residual: the plane 2 u0 + 3 u1 + 1 over lower [1, 0], span [2, 0].
    let model = Model {
        family: "law_residual".into(),
        state: State::LawResidual {
            law: Box::new(power_law("power_law", vec![vec![1.0], vec![0.0]], 0.0)),
            residual: Box::new(plane()),
            lower: vec![1.0, 0.0],
            span: vec![2.0, 0.0],
        },
    };
    // x = (3, 0.5): u = (1, 0.5), law 3, residual 2 + 1.5 + 1 = 4.5; gradient [1 + 2/2, 0 + 3/1]
    let p = predict(&model, &[vec![3.0, 0.5]], false, true).unwrap();
    assert!((p.mean[0][0] - 7.5).abs() < 1e-12);
    let g = &p.gradient.unwrap()[0][0];
    assert!((g[0] - 2.0).abs() < 1e-12 && (g[1] - 3.0).abs() < 1e-12);
}

#[test]
fn a_bag_spreads_its_members_and_an_ensemble_needs_every_variance() {
    let members = || vec![plane(), neighbors()];
    let bag = Model {
        family: "bagging".into(),
        state: State::Mixture {
            weights: vec![0.5, 0.5],
            members: members(),
            bag: true,
        },
    };
    // plane at (1, 1) is 6, the neighbor 4: mean 5, spread 1
    let p = predict(&bag, &[vec![1.0, 1.0]], true, false).unwrap();
    assert!((p.mean[0][0] - 5.0).abs() < 1e-12);
    assert!((p.variance.unwrap()[0][0] - 1.0).abs() < 1e-12);
    let ensemble = Model {
        family: "ensemble".into(),
        state: State::Mixture {
            weights: vec![0.5, 0.5],
            members: members(),
            bag: false,
        },
    };
    let refused = predict(&ensemble, &[vec![1.0, 1.0]], true, false)
        .err()
        .unwrap();
    assert!(
        refused.to_string().contains("variance of a 'polynomial'"),
        "{refused}"
    );
}

#[test]
fn a_part_a_family_does_not_give_is_unsupported_naming_the_door() {
    let refused = predict(&neighbors(), &[vec![1.0, 1.0]], false, true)
        .err()
        .unwrap();
    let text = refused.to_string();
    assert!(
        text.contains("gradient of a 'nearest_neighbors'") && text.contains(DOOR),
        "{text}"
    );
}
