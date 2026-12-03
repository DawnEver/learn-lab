"""k-fold and region-held-out splits partition the data as declared, and their per-split scores expose an overfit.

PLANTED CONTROL: a 1-nearest-neighbor model reproduces every training row (in-sample error zero), so it scores
worse on every held-out fold and on the held-out region than in sample; a fold set that dropped or repeated a
row, or a region that leaked a row across its boundary, fails the partition checks.
"""

import numpy as np
import pytest

from learn_lab.errors import Refused
from learn_lab.models.response.neighbors import NearestNeighbors
from learn_lab.validation import kfold, region, split_scores

RNG = np.random.default_rng(0)
X = RNG.uniform(0, 1, (60, 2))
Y = (np.sin(4 * X[:, 0]) + X[:, 1] + 0.1 * RNG.standard_normal(60))[:, None]
#: The noise is 0.1 in y's unit; a held-out RMS below this would mean the noise was memorized.
NOISE = 0.1


@pytest.mark.parametrize('seed', [None, 3])
def test_k_folds_partition_the_rows_exactly(seed) -> None:
    splits = kfold(len(X), 5, seed=seed)
    tests = np.concatenate([test for _, test in splits])
    assert np.array_equal(np.sort(tests), np.arange(len(X)))
    for train, test in splits:
        assert len(np.intersect1d(train, test)) == 0
        assert np.array_equal(np.sort(np.concatenate([train, test])), np.arange(len(X)))


def test_the_region_split_holds_out_exactly_the_declared_box() -> None:
    lower, upper = np.array([0.2, 0.5]), np.array([0.6, 1.0])
    train, test = region(X, lower, upper)
    inside = np.all((lower <= X) & (upper >= X), axis=1)
    assert np.array_equal(test, np.flatnonzero(inside))
    assert np.array_equal(train, np.flatnonzero(~inside))
    assert 0 < len(test) < len(X)


def test_a_region_holding_every_row_or_none_is_refused() -> None:
    with pytest.raises(Refused, match='hold some rows'):
        region(X, [0, 0], [1, 1])
    with pytest.raises(Refused, match='hold some rows'):
        region(X, [2, 2], [3, 3])


@pytest.mark.parametrize('lower', [[0.1, 0.2, 0.3], [0.1, np.nan], ['not a bound', 0.0]])
def test_a_malformed_region_names_the_bound_and_its_door(lower: list) -> None:
    with pytest.raises(Refused, match='held-out region lower bound.*provide a scalar or one bound per input'):
        region(X, lower, 1.0)


def test_a_region_can_leave_an_axis_unbounded() -> None:
    train, test = region(X, [0.5, -np.inf], [np.inf, np.inf])
    assert np.array_equal(train, np.flatnonzero(X[:, 0] < 0.5))
    assert np.array_equal(test, np.flatnonzero(X[:, 0] >= 0.5))


def test_an_overfit_model_scores_worse_held_out_than_in_sample() -> None:
    overfit = NearestNeighbors(k=1)
    folds = split_scores(overfit, X, Y, kfold(len(X), 5, seed=1))
    assert len(folds) == 5
    for fold in folds:
        assert fold.in_sample == pytest.approx(0.0, abs=1e-12)  # y's unit: it memorized its rows
        assert fold.held_out > NOISE
    (held,) = split_scores(overfit, X, Y, [region(X, [0.2, 0.5], [0.6, 1.0])])
    assert held.held_out > held.in_sample + NOISE


def test_a_split_that_tests_on_its_training_rows_is_refused() -> None:
    rows = np.arange(len(X))
    with pytest.raises(Refused, match='disjoint'):
        split_scores(NearestNeighbors(k=1), X, Y, [(rows, rows[:5])])


@pytest.mark.parametrize(
    ('train', 'test', 'reason'),
    [
        ([-1], [len(X) - 1], 'training set contains a row outside'),
        ([0], [len(X)], 'held-out set contains a row outside'),
        ([0, 0], [1], 'training set repeats a row'),
        ([0], [1, 1], 'held-out set repeats a row'),
        ([0], [True], 'held-out set needs.*integer row indices'),
        ([[0]], [1], 'training set needs.*one-dimensional'),
    ],
)
def test_invalid_split_rows_refuse_before_fitting_any_split(
    train: list, test: list, reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_fit(*_args: object, **_kwargs: object) -> None:
        pytest.fail('validate all train/test positions before any estimator is fitted')

    monkeypatch.setattr(NearestNeighbors, 'fit', unexpected_fit)
    splits = [(np.array([0]), np.array([1])), (np.array(train), np.array(test))]
    with pytest.raises(Refused, match=f'split 2 {reason}'):
        split_scores(NearestNeighbors(k=1), X, Y, splits)
