"""Where the extra starts of a likelihood search are drawn: on a clean curve the default count finds the optimum.

Drawn over the whole of ten decades of each hyperparameter, most starts end where all is noise, and the best of them was
that answer: the worst error of the co-kriging fit below was 0.27, where the drawn starts now give under 0.01.
"""

import numpy as np
import pytest

from learn_lab.models.response import CoKriging, GaussianProcess
from learn_lab.models.response.likelihood import plausible
from learn_lab.validity import BoxEnvelope

DOMAIN = BoxEnvelope(np.zeros(1), np.ones(1))
CHEAP_AT = np.linspace(0.0, 1.0, 21)[:, None]
DEAR_AT = np.array([0.0, 0.2, 0.4, 0.63, 0.81, 1.0])[:, None]
UNSEEN = np.linspace(0.0, 1.0, 101)[:, None]
#: The worst error of a fit that found the curve, whose values span about 2.
LEARNED = 0.01
#: The nats a fit may end below the best of many starts: the two then name one optimum.
SAME_OPTIMUM = 1e-3


def _dear(x: np.ndarray) -> np.ndarray:
    return np.sin(8.0 * x) + x


def _cheap(x: np.ndarray) -> np.ndarray:
    return 0.8 * _dear(x) - 0.3


def test_the_default_starts_of_a_gaussian_process_reach_what_many_do() -> None:
    few = GaussianProcess().fit(CHEAP_AT, _cheap(CHEAP_AT), domain=DOMAIN)
    many = GaussianProcess(restarts=40).fit(CHEAP_AT, _cheap(CHEAP_AT), domain=DOMAIN)
    assert few.columns[0].log_likelihood >= many.columns[0].log_likelihood - SAME_OPTIMUM
    assert np.abs(few.predict(UNSEEN).mean - _cheap(UNSEEN)).max() < LEARNED


def test_the_default_starts_of_a_co_kriging_learn_the_accurate_curve_from_six_of_its_values() -> None:
    x = np.vstack([CHEAP_AT, DEAR_AT])
    y = np.vstack([_cheap(CHEAP_AT), _dear(DEAR_AT)])
    level = np.r_[np.zeros(len(CHEAP_AT), int), np.ones(len(DEAR_AT), int)]
    fitted = CoKriging().fit(x, y, level, domain=DOMAIN)
    assert np.abs(fitted.predict(UNSEEN).mean - _dear(UNSEEN)).max() < LEARNED


@pytest.mark.parametrize('bounds', [(1e-5, 1e5), (0.5, 2.0), (1e-3, 1e-2)])
def test_the_starts_are_drawn_inside_the_declared_bounds(bounds: tuple[float, float]) -> None:
    box = plausible(20, 3, bounds)
    assert box.lo.shape == box.hi.shape == (5,)
    assert (np.log(bounds[0]) <= box.lo).all()
    assert (box.lo <= box.hi).all()
    assert (box.hi <= np.log(bounds[1])).all()
