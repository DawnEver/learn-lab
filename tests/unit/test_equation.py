"""Sparse identification recovers a planted law's support exactly and its coefficients within a bar."""

import numpy as np
import pytest

from learn_lab.equation import Library, Monomial, SparseRegression, polynomial_library, time_derivative
from learn_lab.errors import Refused

SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0
TRUE = {
    'x': {'x': -SIGMA, 'y': SIGMA},
    'y': {'x': RHO, 'y': -1.0, 'x*z': -1.0},
    'z': {'x*y': 1.0, 'z': -BETA},
}


def _lorenz(s):
    x, y, z = s
    return np.array([SIGMA * (y - x), x * (RHO - z) - y, x * y - BETA * z])


def _trajectory(dt=1e-3, steps=10_000):
    s, out = np.array([-8.0, 7.0, 27.0]), []
    for _ in range(steps):
        out.append(s)
        k1 = _lorenz(s)
        k2 = _lorenz(s + dt / 2 * k1)
        k3 = _lorenz(s + dt / 2 * k2)
        k4 = _lorenz(s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.array(out), dt


@pytest.fixture(scope='module')
def data():
    states, dt = _trajectory()
    return states, time_derivative(states, dt)


def test_the_lorenz_law_is_recovered_with_its_exact_support(data):
    states, rates = data
    law = SparseRegression(threshold=0.5).fit(polynomial_library(('x', 'y', 'z'), degree=2), states, rates)
    assert {name: set(terms) for name, terms in law.terms().items()} == {k: set(v) for k, v in TRUE.items()}
    for name, terms in TRUE.items():
        for term, value in terms.items():
            assert law.terms()[name][term] == pytest.approx(
                value, abs=1e-3 * abs(value)
            )  # unit of the coefficient; measured 3.7e-4 relative
    # PLANTED CONTROL: without thresholding, the same data gives a dense law -- the support test can say no.
    dense = SparseRegression(threshold=0.0).fit(polynomial_library(('x', 'y', 'z'), degree=2), states, rates)
    assert sum(len(t) for t in dense.terms().values()) > sum(len(t) for t in TRUE.values())


def test_the_identified_rate_matches_and_refuses_a_state_outside_the_data(data):
    states, rates = data
    law = SparseRegression(threshold=0.5).fit(polynomial_library(('x', 'y', 'z'), degree=2), states, rates)
    probe = states[::997]
    np.testing.assert_allclose(law.rate(probe), np.array([_lorenz(s) for s in probe]), rtol=0, atol=0.05)  # 1/time
    with pytest.raises(Refused, match='out_of_domain'):
        law.rate(np.array([[100.0, 0.0, 0.0]]))


def test_the_library_names_its_terms_and_a_mismatched_width_is_refused():
    library = polynomial_library(('a', 'b'), degree=2)
    assert library.names == ('1', 'a', 'b', 'a^2', 'a*b', 'b^2')
    np.testing.assert_array_equal(library.evaluate(np.array([[2.0, 3.0]])), [[1, 2, 3, 4, 6, 9]])
    with pytest.raises(Refused, match='variables'):
        library.evaluate(np.zeros((1, 3)))


@pytest.mark.parametrize('names', [('torque', 'torque'), ('torque', '')])
def test_library_states_must_have_distinct_names(names) -> None:
    with pytest.raises(Refused, match='state variables.*distinct nonempty names'):
        Library(names, ('term',), (Monomial((0,)),))


@pytest.mark.parametrize('degree', [0, 1])
def test_polynomial_library_refuses_a_non_string_state_before_naming_terms(degree) -> None:
    with pytest.raises(Refused, match='state variables.*distinct nonempty names'):
        polynomial_library(('speed', None), degree=degree)


@pytest.mark.parametrize('name', ['', '  ', None, ['rate']])
def test_library_refuses_an_unnamed_term_before_assembling_the_law(name) -> None:
    with pytest.raises(Refused, match='library term names.*nonempty strings'):
        Library(('speed',), (name,), (Monomial((0,)),))


@pytest.mark.parametrize('factor', [-1, 2, 0.5, True])
def test_library_refuses_an_invalid_monomial_binding_by_term_and_factor(factor) -> None:
    with pytest.raises(Refused, match=r"'rate_term'.*factor.*zero-based"):
        Library(('torque', 'speed'), ('rate_term',), (Monomial((factor,)),))


def test_library_keeps_powers_constants_and_callable_terms() -> None:
    library = Library(
        ('torque', 'speed'),
        ('bias', 'speed squared', 'difference'),
        (Monomial(()), Monomial((np.int64(1), 1)), lambda states: states[:, 0] - states[:, 1]),
    )
    np.testing.assert_array_equal(library.evaluate([[2.0, 3.0]]), [[1.0, 9.0, -1.0]])


def test_sparse_identification_refuses_a_scalar_state_before_indexing_its_rows() -> None:
    library = polynomial_library(('x',), degree=1)
    with pytest.raises(Refused, match='states.*one column per library variable'):
        SparseRegression().fit(library, np.array(2.0), np.zeros((3, 1)))


@pytest.mark.parametrize('result', [np.zeros((3, 1)), np.array([0.0, np.inf, 0.0])])
def test_library_names_a_malformed_callable_term_before_fitting(result: np.ndarray) -> None:
    library = Library(('x',), ('bad term',), (lambda _states: result,))
    with pytest.raises(Refused, match=r"library term 'bad term'.*(one value per row|finite)"):
        SparseRegression().fit(library, np.array([[0.0], [1.0], [2.0]]), np.zeros((3, 1)))


def test_time_derivative_is_second_order_accurate():
    t = np.linspace(0, 1, 201)
    np.testing.assert_allclose(time_derivative(np.sin(t)[:, None], t[1] - t[0])[:, 0], np.cos(t), atol=1e-4)  # 1/s
