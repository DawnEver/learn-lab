"""A declared fidelity makes the tuning objective multi-fidelity, for a search promoting through cheap levels.

The planted controls: the full level (and no level) is the single-fidelity score bit-for-bit; a rows level
fits every fold on fewer rows while scoring the same held-out rows, so on noisy data its error falls as its
cost rises, and under one seed it is reproducible; a level the fidelity does not name, costs that do not
increase, a rows fidelity whose last level is not the full set and a steps fidelity on a family with no
step budget are each refused by name.
"""

import numpy as np
import pytest

from learn_lab.errors import Refused
from learn_lab.models.response import Polynomial
from learn_lab.tuning import Fidelity, objective, scaled_steps
from learn_lab.validation import cross_validate

RNG = np.random.default_rng(0)
X = RNG.uniform(-1.0, 1.0, size=(120, 2))
Y = (np.sin(2 * X[:, 0]) + X[:, 1] ** 2)[:, None] + 0.3 * RNG.standard_normal((120, 1))
ROWS = Fidelity('rows', {'eighth': 0.125, 'quarter': 0.25, 'half': 0.5, 'full': 1.0})
SETTINGS = {'k': 8, 'weights': 'uniform'}


def test_the_full_level_is_the_single_fidelity_score_exactly():
    plain = objective('nearest_neighbors', X, Y, metric='rmse', seed=2)
    graded = objective('nearest_neighbors', X, Y, metric='rmse', seed=2, fidelity=ROWS)
    truth = plain(SETTINGS)
    assert graded(SETTINGS) == truth
    assert graded(SETTINGS, 'full') == truth
    assert graded.evaluations[-1].level == 'full'


def test_a_cheaper_rows_level_scores_worse_and_reproducibly():
    f = objective('polynomial', X, Y, metric='rmse', seed=2, fidelity=ROWS)
    scores = [f({'degree': 4}, level) for level in ROWS.costs()]
    assert scores == sorted(scores, reverse=True)  # fewer training rows, larger held-out error
    again = objective('polynomial', X, Y, metric='rmse', seed=2, fidelity=ROWS)
    assert again({'degree': 4}, 'quarter') == scores[1]


def test_a_rows_level_holds_out_every_row_and_nests_its_training_rows():
    full = cross_validate(Polynomial(degree=2), X, Y, k=5, seed=3)
    part = cross_validate(Polynomial(degree=2), X, Y, k=5, seed=3, rows=0.5)
    assert part.mean.shape == full.mean.shape and np.all(np.isfinite(part.mean))
    assert np.array_equal(cross_validate(Polynomial(degree=2), X, Y, k=5, seed=3, rows=1.0).mean, full.mean)
    with pytest.raises(Refused, match='fraction'):
        cross_validate(Polynomial(degree=2), X, Y, rows=0.0)


def test_costs_are_the_levels_a_search_takes():
    assert dict(ROWS.costs()) == {'eighth': 0.125, 'quarter': 0.25, 'half': 0.5, 'full': 1.0}
    assert list(ROWS.costs()) == ['eighth', 'quarter', 'half', 'full']
    assert ROWS.full == 'full'
    assert Fidelity('steps', {'short': 10, 'long': 40}).fraction('short') == 0.25


def test_the_step_budget_scales_by_the_level_and_keeps_one_step():
    assert scaled_steps(2000, 1.0) == 2000
    assert scaled_steps(2000, 0.25) == 500
    assert scaled_steps(3, 0.01) == 1


@pytest.mark.parametrize(
    ('scales', 'levels', 'match'),
    [
        ('epochs', {'full': 1.0}, 'scales one of'),
        ('rows', {}, 'at least one level'),
        ('rows', {'a': 0.5, 'b': 0.5, 'full': 1.0}, 'strictly increasing'),
        ('rows', {'a': 0.5, 'b': 0.25, 'full': 1.0}, 'strictly increasing'),
        ('rows', {'a': 0.25, 'b': 0.5}, 'costs 1.0'),
        ('steps', {'a': 0.0, 'b': 1.0}, '> 0'),
    ],
)
def test_an_ill_formed_fidelity_is_refused(scales, levels, match):
    with pytest.raises(Refused, match=match):
        Fidelity(scales, levels)


def test_an_unknown_level_and_an_undeclared_fidelity_are_refused():
    f = objective('polynomial', X, Y, seed=2, fidelity=ROWS)
    with pytest.raises(Refused, match="'tenth'"):
        f({'degree': 2}, 'tenth')
    with pytest.raises(Refused, match='one fidelity'):
        objective('polynomial', X, Y, seed=2)({'degree': 2}, 'half')
    assert f.evaluations == ()


def test_a_steps_fidelity_on_a_family_with_no_step_budget_is_refused():
    with pytest.raises(Refused, match='no training-step budget'):
        objective('polynomial', X, Y, fidelity=Fidelity('steps', {'short': 0.1, 'full': 1.0}))
