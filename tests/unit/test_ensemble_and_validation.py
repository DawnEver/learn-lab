"""D56 ensemble, D57 cross-validation and calibration, against scikit-learn / scipy.stats (tests only).

Scores and folds must agree with sklearn EXACTLY (absolute, in the score's own unit). Calibration is
checked on data whose calibration is known by construction: draws from the predicted distribution
cover at the nominal rate, and a predicted spread that is planted too narrow is read as over-confident.
"""

import numpy as np
import pytest
from scipy.stats import norm
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold

from learn_lab.calibration import conformal
from learn_lab.errors import Refused
from learn_lab.models.response import Ensemble, GaussianProcess, NearestNeighbors, Polynomial
from learn_lab.protocol import Prediction
from learn_lab.validation import SCORES, box_predictions, calibration, cross_validate, folds, kfold, score, scored_fit
from learn_lab.validity import BoxEnvelope

_SKLEARN = {
    'r2': r2_score,
    'mse': mean_squared_error,
    'rmse': root_mean_squared_error,
    'mae': mean_absolute_error,
    'median_absolute_error': median_absolute_error,
}


def _cube_of(x) -> BoxEnvelope:
    """The unit cube in the width of *x*: the declared domain of data drawn on [0, 1)."""
    return BoxEnvelope(np.zeros(np.shape(x)[1]), np.ones(np.shape(x)[1]))


@pytest.fixture(scope='module')
def data():
    rng = np.random.default_rng(16)
    x = rng.random((40, 2))
    y = np.column_stack([np.sin(4 * x[:, 0]) + x[:, 1], x[:, 0] * x[:, 1]])
    return x, y


@pytest.mark.parametrize('metric', SCORES)
def test_every_score_equals_sklearns(metric) -> None:
    rng = np.random.default_rng(17)
    measured, predicted = rng.random((30, 2)), rng.random((30, 2))
    assert abs(score(metric, measured, predicted) - _SKLEARN[metric](measured, predicted)) <= 1e-12


def test_the_score_set_is_exactly_the_oracle_set() -> None:
    assert set(SCORES) == set(_SKLEARN)
    with pytest.raises(Refused, match='r2'):
        score('accuracy', np.zeros((2, 1)), np.zeros((2, 1)))


@pytest.mark.parametrize('shape', [(), (0, 2), (2, 0), (2, 2, 1)])
def test_held_out_score_requires_nonempty_rows_and_outputs(shape) -> None:
    values = np.zeros(shape)
    with pytest.raises(Refused, match='measured.*nonempty.*rows.*outputs'):
        score('r2', values, values)


@pytest.mark.parametrize(('measured', 'predicted', 'role'), [([np.nan], [1], 'measured'), ([1], [np.inf], 'predicted')])
def test_score_names_nonfinite_input(measured, predicted, role) -> None:
    with pytest.raises(Refused, match=rf'{role}.*finite'):
        score('rmse', measured, predicted)


@pytest.mark.parametrize(
    ('measured', 'predicted', 'role'), [(['bad'], [1], 'measured'), ([1], [[1], [1, 2]], 'predicted')]
)
def test_score_names_values_that_cannot_be_read_as_numeric_rows(measured, predicted, role) -> None:
    with pytest.raises(Refused, match=rf'{role}.*numeric'):
        score('rmse', measured, predicted)


def test_a_genuinely_unrepresentable_mse_is_refused() -> None:
    with pytest.raises(Refused, match='mse.*rescale'):
        score('mse', [-1e200, 1e200], [1e200, -1e200])


@pytest.mark.parametrize('scale', [1e-200, 1.0, 1e200])
def test_r2_is_scale_invariant_when_the_squared_terms_are_not_representable(scale: float) -> None:
    # Swapping the two predictions gives residual sum of squares 8*a**2 and spread 2*a**2.
    assert score('r2', [-scale, scale], [scale, -scale]) == pytest.approx(-3.0)


def test_r2_preserves_each_outputs_scale_and_the_constant_output_policy() -> None:
    measured = [[-1e-200, -1e200, 1e300], [1e-200, 1e200, 1e300]]
    predicted = [[1e-200, -1e200, -1e300], [-1e-200, 1e200, -1e300]]
    assert score('r2', measured, predicted) == pytest.approx((-3.0 + 1.0 + 0.0) / 3)


def test_r2_refuses_when_the_residual_to_spread_ratio_itself_overflows() -> None:
    with pytest.raises(Refused, match='r2.*rescale'):
        score('r2', [-1e-200, 1e-200], [-1e200, 1e200])


def test_r2_averages_finite_scores_without_overflowing_their_unscaled_sum() -> None:
    measured = [[-1.0, -1.0], [1.0, 1.0]]
    predicted = [[-1e154, -1e154], [1e154, 1e154]]
    assert score('r2', measured, predicted) == pytest.approx(-1e308)


def test_score_keeps_single_output_vectors_and_column_matrices_interchangeable() -> None:
    assert score('rmse', [1, 2], [[3], [4]]) == 2


@pytest.mark.parametrize(('n', 'k'), [(10, 3), (40, 5), (7, 7)])
def test_unshuffled_folds_equal_sklearns(n, k) -> None:
    ours = folds(n, k)
    theirs = [test for _, test in KFold(n_splits=k).split(np.zeros((n, 1)))]
    assert len(ours) == len(theirs)
    for a, b in zip(ours, theirs, strict=True):
        assert np.array_equal(a, b)


def test_shuffled_folds_partition_the_points_and_the_seed_fixes_them() -> None:
    a = folds(23, 4, seed=1)
    assert np.array_equal(np.sort(np.concatenate(a)), np.arange(23))
    assert all(np.array_equal(p, q) for p, q in zip(a, folds(23, 4, seed=1), strict=True))
    assert not all(np.array_equal(p, q) for p, q in zip(a, folds(23, 4, seed=2), strict=True))


def test_grouped_folds_hold_out_whole_units_using_distinct_group_count() -> None:
    groups = np.array(['c', 'b', 'a', 'c', 'e', 'a', 'd', 'c'])
    actual = kfold(len(groups), 3, seed=17, groups=groups)
    names = sorted(set(groups))
    expected = [
        np.array([row for row, name in enumerate(groups) if name in {names[i] for i in folded}])
        for folded in folds(len(names), 3, seed=17)
    ]
    for (train, test), held in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(test, held)
        np.testing.assert_array_equal(train, np.setdiff1d(np.arange(len(groups)), held))
        assert set(groups[train]).isdisjoint(groups[test])
    np.testing.assert_array_equal(np.sort(np.concatenate([test for _, test in actual])), np.arange(len(groups)))


@pytest.mark.parametrize('plain', [False, True], ids=['numpy-scalars', 'mixed-with-python'])
def test_grouped_folds_do_not_round_mixed_integer_identifiers(plain: bool) -> None:
    left, right = 2**63 - 1, 2**63
    groups = [np.int64(left), np.uint64(right), right if plain else np.uint64(right), left if plain else np.int64(left)]
    ((train_first, test_first), (train_second, test_second)) = kfold(4, np.uint64(2), groups=groups)
    np.testing.assert_array_equal(test_first, [0, 3])
    np.testing.assert_array_equal(test_second, [1, 2])
    np.testing.assert_array_equal(train_first, test_second)
    np.testing.assert_array_equal(train_second, test_first)


@pytest.mark.parametrize('groups', [None, ['a', 'b', 'c', 'd']], ids=['rows', 'groups'])
@pytest.mark.parametrize('count', [2.5, '2', np.nan, True])
def test_noninteger_fold_count_is_refused_before_constructing_splits(groups, count) -> None:
    with pytest.raises(Refused, match='fold count.*integer'):
        kfold(4, count, groups=groups)


@pytest.mark.parametrize(
    ('groups', 'reason'),
    [
        (['a', 'b'], 'one group.*row'),
        ([['a'], ['b'], ['c'], ['d']], 'one group.*row'),
        (['a', 'a', 'b', 'b'], '3 folds.*2 distinct groups'),
        (['a', 'b', '', 'd'], 'group.*nonempty'),
        ([1, 2, 3, np.nan], 'group.*identifiers'),
        (['1', 1, 2, 3], 'group.*all.*strings.*integers'),
    ],
)
def test_grouped_folds_refuse_a_bad_unit_assignment(groups, reason) -> None:
    with pytest.raises(Refused, match=reason):
        kfold(4, 3, groups=groups)


def test_cross_validation_cannot_memorize_another_snapshot_of_the_held_unit() -> None:
    unit = np.tile(np.arange(4), 2)
    inputs = unit[:, None].astype(float)
    targets = (10.0 + unit)[:, None]
    model = NearestNeighbors(k=1)
    row_predictions = cross_validate(model, inputs, targets, k=2).mean
    grouped_predictions = cross_validate(model, inputs, targets, k=2, groups=unit).mean
    np.testing.assert_array_equal(row_predictions, targets)
    assert np.all(grouped_predictions != targets)


def test_scored_fit_and_box_predictions_use_grouped_scores_but_refit_all_rows() -> None:
    # Plant two copies of every unit in different row-wise test folds. There are fewer than five units.
    groups = np.empty(8, dtype=int)
    groups[np.concatenate(folds(8, 5, seed=3))] = np.tile(np.arange(4), 2)
    x, y = groups[:, None].astype(float), (10.0 + groups)[:, None]
    model = NearestNeighbors(k=1)

    assert scored_fit(model, x, y).scores['rmse'] == 0.0
    grouped = scored_fit(model, x, y, groups=groups)
    assert grouped.scores['rmse'] == 1.0
    np.testing.assert_array_equal(grouped.fitted.predict(x).mean, y)

    direct, _ = box_predictions(model, x, y, samples=10, seed=7)
    grouped_grid, grouped_r2 = box_predictions(model, x, y, samples=10, seed=7, groups=groups)
    np.testing.assert_array_equal(grouped_grid, direct)
    assert grouped_r2 == pytest.approx(0.2)


def test_scored_fit_refuses_insufficient_independent_groups_without_a_row_fallback() -> None:
    x = np.arange(4.0)[:, None]
    with pytest.raises(Refused, match='1 distinct groups'):
        scored_fit(NearestNeighbors(k=1), x, x, groups=np.zeros(len(x), dtype=int))


def test_cross_validation_predicts_every_point_from_the_other_folds(data) -> None:
    x, y = data
    held_out = cross_validate(Polynomial(degree=2), x, y, k=5)
    for test in folds(len(x), 5):
        train = np.setdiff1d(np.arange(len(x)), test)
        expected = Polynomial(degree=2).fit(x[train], y[train], domain=_cube_of(x[train])).predict(x[test]).mean
        assert np.max(np.abs(held_out.mean[test] - expected)) <= 1e-12


def test_draws_from_the_predicted_distribution_are_calibrated() -> None:
    rng = np.random.default_rng(18)
    mean = rng.standard_normal((4000, 1))
    sigma = 0.5 + rng.random((4000, 1))
    measured = mean + sigma * rng.standard_normal((4000, 1))
    report = calibration(measured, Prediction(mean, sigma**2))
    # Absolute, dimensionless coverage fractions: four binomial standard errors at n = 4000.
    for nominal, observed in report.coverage.items():
        assert abs(observed - nominal) <= 4 * np.sqrt(nominal * (1 - nominal) / 4000)
    assert abs(report.standardized_variance - 1.0) <= 0.1
    expected = -np.mean(norm.logpdf(measured, mean, sigma))
    assert abs(report.negative_log_density - expected) <= 1e-12 * abs(expected)
    # Planted control: a spread three times too narrow must read as over-confident.
    narrow = calibration(measured, Prediction(mean, (sigma / 3) ** 2))
    assert narrow.coverage[0.9] < 0.5
    assert narrow.standardized_variance > 5


def test_calibration_needs_a_variance() -> None:
    with pytest.raises(Refused, match='variance'):
        calibration(np.zeros((3, 1)), Prediction(np.zeros((3, 1))))


def test_validation_reports_refuse_empty_holdouts() -> None:
    empty = np.zeros((0, 1))
    prediction = Prediction(empty)
    interval = conformal([1, 2], Prediction([[1], [2]]), coverage=0.5)
    with pytest.raises(Refused, match='measured.*nonempty'):
        interval.report(empty, prediction)
    with pytest.raises(Refused, match='measured.*nonempty'):
        calibration(empty, Prediction(empty, empty))


def test_validation_does_not_count_nonfinite_values_as_missed_intervals() -> None:
    prediction = Prediction([[1], [2]])
    interval = conformal([1, 2], prediction, coverage=0.5)
    with pytest.raises(Refused, match='measured.*finite'):
        interval.report([1, np.nan], prediction)
    with pytest.raises(Refused, match='measured.*finite'):
        conformal([1, np.nan], prediction, coverage=0.5)


@pytest.mark.parametrize('variance', [np.nan, np.inf])
def test_validation_names_nonfinite_variance(variance) -> None:
    prediction = Prediction([[1], [2]], [[1], [variance]])
    with pytest.raises(Refused, match='variance.*finite'):
        calibration([1, 2], prediction)
    with pytest.raises(Refused, match='variance.*finite'):
        conformal([1, 2], prediction, coverage=0.5)


@pytest.mark.parametrize(
    ('count', 'coverage', 'expected'),
    [(3, 1e-12, 1.0), (3, 0.5, 2.0), (3, np.nextafter(0.5, 1.0), 3.0), (99, 0.14, 14.0)],
)
def test_conformal_does_not_round_away_a_positive_or_just_crossed_rank(
    count: int, coverage: float, expected: float
) -> None:
    scores = np.arange(1.0, count + 1)[:, None]
    interval = conformal(scores, Prediction(np.zeros_like(scores)), coverage=coverage)
    assert interval.quantile[0] == expected


def test_conformal_refuses_an_unrepresentable_quantile_not_a_guaranteed_interval() -> None:
    with pytest.raises(Refused, match='conformal.*quantile.*finite'):
        conformal([1e308], Prediction([[-1e308]]), coverage=0.5)


def test_scaled_conformal_keeps_a_representable_score_after_a_large_subtraction() -> None:
    band = conformal([1e308], Prediction([[-1e308]], [[1e308]]), coverage=0.5)
    assert band.quantile[0] == pytest.approx(2e154)
    lower, upper = band.interval(Prediction([[0.0]], [[1.0]]))
    np.testing.assert_allclose([lower[0, 0], upper[0, 0]], [-2e154, 2e154])


def test_conformal_report_refuses_an_unrepresentable_endpoint_or_width() -> None:
    band = conformal([1e308], Prediction([[0.0]]), coverage=0.5)
    with pytest.raises(Refused, match='conformal.*endpoint.*finite'):
        band.report([0.0], Prediction([[1e308]]))
    with pytest.raises(Refused, match='conformal.*width.*finite'):
        band.report([0.0], Prediction([[0.0]]))


def test_conformal_report_averages_widths_before_an_intermediate_overflow() -> None:
    band = conformal([1e154], Prediction([[0.0]], [[1.0]]), coverage=0.5)
    report = band.report([0.0, 0.0], Prediction([[0.0], [0.0]], [[1e308], [1.0]]))
    assert report.width[0] == pytest.approx(1e308)


def test_gaussian_log_density_stays_finite_for_large_finite_variance() -> None:
    report = calibration([0], Prediction([[0]], [[1e308]]))
    assert report.negative_log_density == pytest.approx(0.5 * (np.log(2 * np.pi) + np.log(1e308)))


def test_gaussian_calibration_refuses_overflow_not_a_coverage_miss() -> None:
    with pytest.raises(Refused, match='calibration.*residual and variance scale'):
        calibration([1e200], Prediction([[0]], [[1]]))


def test_the_ensemble_is_the_score_weighted_mean_of_its_members(data) -> None:
    x, y = data
    members = (Polynomial(degree=2), NearestNeighbors(k=3))
    fitted = Ensemble(members, k=5).fit(x, y, domain=_cube_of(x))
    r2 = np.array([score('r2', y, cross_validate(m, x, y, k=5).mean) for m in members])
    weights = np.maximum(r2, 0) / np.maximum(r2, 0).sum()
    assert np.allclose(fitted.weights, weights, rtol=0, atol=1e-12)
    q = np.random.default_rng(19).random((5, 2))
    expected = sum(w * m.fit(x, y, domain=_cube_of(x)).predict(q).mean for w, m in zip(weights, members, strict=True))
    assert np.max(np.abs(fitted.predict(q).mean - expected)) <= 1e-12
    # Planted control: the weighting is live -- the combination is not the plain mean of the members.
    plain = np.mean([m.fit(x, y, domain=_cube_of(x)).predict(q).mean for m in members], axis=0)
    assert np.max(np.abs(fitted.predict(q).mean - plain)) > 1e-3
    best = Ensemble(members, weighting='best', k=5).fit(x, y, domain=_cube_of(x))
    assert np.array_equal(best.weights, np.eye(2)[int(np.argmax(r2))])


def test_the_ensemble_gives_only_what_every_member_gives(data) -> None:
    x, y = data
    assert Ensemble((Polynomial(), NearestNeighbors())).gives == frozenset()
    both = Ensemble((GaussianProcess(), GaussianProcess('matern52'))).fit(x, y, domain=_cube_of(x))
    p = both.predict(x[:3], variance=True, gradient=True)
    assert p.variance.shape == (3, 2)
    assert np.all(p.variance >= 0)


def test_an_ensemble_whose_every_member_scores_nothing_is_refused() -> None:
    rng = np.random.default_rng(20)
    x, y = rng.random((30, 1)), rng.standard_normal((30, 1))
    with pytest.raises(Refused, match='r2'):
        Ensemble((NearestNeighbors(k=1), Polynomial(degree=1))).fit(x, y, domain=_cube_of(x))
