"""PDE-Net recovers a planted linear PDE ``u_t = a u_xx + b u_x`` on a periodic line from snapshot pairs.

The data is exact (each Fourier mode evolves in closed form). The moment constraint fixes each stencil's leading
moments, so the stencil IS a derivative and its coefficient is the PDE's; without it a coefficient and its kernel's
scale trade off and the coefficient is not identified. Pinned to CPU float64.
"""

import numpy as np
import pytest
import torch

from learn_lab.deep import pdenet
from learn_lab.deep.fit import Schedule
from learn_lab.deep.pdenet import FittedPDENet, PDENet, StencilResponse
from learn_lab.deep.runtime import Runtime
from learn_lab.errors import Refused
from learn_lab.validity import BoxEnvelope

pytestmark = pytest.mark.torch

ALPHA, BETA = 0.5, 1.0  # m^2/s, m/s
POINTS, LENGTH, DT = 64, 2 * np.pi, 1e-3
BAR = 0.01  # relative error of each recovered coefficient, dimensionless
# Measured 2026-11-12 (CPU float64): constrained 2.7e-4 (u_x), 1.2e-4 (u_xx); unconstrained 0.78 (u_x), 0.30 (u_xx).
CPU64 = Runtime(device='cpu', dtype='float64')
SCHEDULE = Schedule(adam_steps=1500, learning_rate=1e-2)


def _pairs(count, seed):
    """``u(0)`` from random modes k <= 4; ``u(DT)`` from the exact mode evolution ``exp((-a k^2 + i b k) DT)``."""
    rng = np.random.default_rng(seed)
    k = np.fft.rfftfreq(POINTS, LENGTH / POINTS) * 2 * np.pi
    spectrum = np.zeros((count, k.size), complex)
    spectrum[:, 1:5] = (rng.standard_normal((count, 4)) + 1j * rng.standard_normal((count, 4))) * POINTS / 4
    spectrum[:, 0] = rng.standard_normal(count) * POINTS / 4
    before = np.fft.irfft(spectrum, POINTS)
    after = np.fft.irfft(spectrum * np.exp((-ALPHA * k**2 + 1j * BETA * k) * DT), POINTS)
    return before, after


@pytest.fixture(scope='module')
def pairs():
    return _pairs(64, 0)


def _relative(terms):
    return abs(terms.get('u_xx', 0.0) / ALPHA - 1), abs(terms.get('u_x', 0.0) / BETA - 1)


def test_the_constrained_stencils_recover_the_coefficients(pairs):
    fitted = PDENet(schedule=SCHEDULE, runtime=CPU64).fit(*pairs, dt=DT, dx=LENGTH / POINTS)
    terms = fitted.terms()
    assert max(_relative(terms)) < BAR
    assert set(terms) == {'u_x', 'u_xx'}  # the sparse response keeps only the planted terms


def test_unconstrained_kernels_miss_the_coefficients(pairs):
    """PLANTED CONTROL: the same fit with every moment free does not identify the coefficients."""
    fitted = PDENet(constrained=False, schedule=SCHEDULE, runtime=CPU64).fit(*pairs, dt=DT, dx=LENGTH / POINTS)
    terms = fitted.terms()
    assert max(_relative(terms)) > BAR


def test_the_learned_rate_advances_a_held_out_state(pairs):
    fitted = PDENet(schedule=SCHEDULE, runtime=CPU64).fit(*pairs, dt=DT, dx=LENGTH / POINTS)
    before, after = _pairs(4, 1)
    predicted = fitted.advance(before, DT)
    assert np.linalg.norm(predicted - after) < 0.05 * np.linalg.norm(after - before)
    stencils = fitted.stencils()
    assert stencils.shape == (3, 5)


def test_a_state_outside_the_envelope_is_refused(pairs):
    fitted = PDENet(schedule=Schedule(adam_steps=3, learning_rate=1e-2), runtime=CPU64).fit(*pairs, dt=DT, dx=0.1)
    fitted.rate(pairs[0][:1])  # PLANTED CONTROL: inside, it answers
    with pytest.raises(Refused):
        fitted.rate(pairs[0][:1] + 100.0)


@pytest.mark.parametrize(('dt', 'dx'), [(float('inf'), 0.1), (0.1, float('inf'))])
def test_fit_refuses_nonfinite_grid_spacing_before_training(dt, dx):
    snapshots = np.zeros((1, POINTS))
    with pytest.raises(Refused, match='finite positive dt and dx'):
        PDENet(runtime=CPU64).fit(snapshots, snapshots, dt=dt, dx=dx)


def test_a_stencil_too_short_for_its_order_is_refused():
    with pytest.raises(Refused):
        PDENet(order=2, kernel=3, accuracy=2)


@pytest.fixture
def constant_rate():
    net = StencilResponse(order=1, kernel=3, accuracy=2, degree=0, dx=1.0, constrained=True, seed=0)
    with torch.no_grad():
        net.coefficients[net.factors.index(())] = 1.0
    return FittedPDENet(net, CPU64, BoxEnvelope(np.array([0.0]), np.array([1.0])), [])


@pytest.mark.parametrize('dt', [0.0, -0.25, np.inf, np.nan])
def test_advance_requires_a_finite_positive_step(constant_rate, dt):
    with pytest.raises(Refused, match='finite positive time step'):
        constant_rate.advance(np.full((1, 3), 0.5), dt)


def test_advance_refuses_to_return_a_state_outside_the_fitted_envelope(constant_rate):
    before = np.full((1, 3), 0.5)
    np.testing.assert_allclose(constant_rate.advance(before, 0.25), 0.75)
    with pytest.raises(Refused, match='PDE-Net (RK4 stage|advanced state)'):
        constant_rate.advance(before, 0.75)


def test_advance_refuses_an_outside_rk4_stage_even_if_the_endpoint_is_inside():
    net = StencilResponse(order=1, kernel=3, accuracy=2, degree=1, dx=1.0, constrained=True, seed=0)
    with torch.no_grad():
        net.coefficients.zero_()
        net.coefficients[net.factors.index((0,))] = -1.0
    law = FittedPDENet(net, CPU64, BoxEnvelope(np.array([0.0]), np.array([1.0])), [])
    # For u'=-u and dt=3, RK4 tries -0.25 at its second stage, but returns 0.6875.
    with pytest.raises(Refused, match='PDE-Net RK4 stage'):
        law.advance(np.full((1, 3), 0.5), 3.0)


def test_the_stencils_invert_the_moment_matrix():
    net = StencilResponse(order=2, kernel=5, accuracy=2, degree=1, dx=1.0, constrained=True, seed=0)
    moments = pdenet._moment_matrix(5)
    np.testing.assert_allclose(net.inverse.numpy() @ moments, np.eye(5), atol=1e-12)


def test_a_singular_moment_matrix_is_refused_naming_the_kernel(monkeypatch):
    monkeypatch.setattr(pdenet, '_moment_matrix', lambda kernel: np.ones((kernel, kernel)))
    with pytest.raises(Refused, match='5-point moment matrix is singular'):
        StencilResponse(order=2, kernel=5, accuracy=2, degree=1, dx=1.0, constrained=True, seed=0)
