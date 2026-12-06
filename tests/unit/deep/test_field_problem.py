"""The declared stationary field problem fitted by both methods (collocation, Ritz), judged against closed forms.

Each acceptance case is analytic: the 1-D and 2-D Poisson ``-lap u = 1`` with ``u = 0`` on the boundary (the 2-D one
by its sine series), and a layered planar actuator -- a 1-D stack in ``y`` of piecewise-constant reluctivity and
current density, ``A = 0`` at both ends, solved exactly by integrating the flux. The bar is the p95 absolute error
over a dense grid as a fraction of the peak |field|; the Ritz first variation is checked against the weak residual.
"""

import time

import numpy as np
import pytest
import torch

from learn_lab.deep.field_problem import FieldProblem, FieldTrainer, Points, Region, Trace, fit
from learn_lab.deep.fit import Schedule
from learn_lab.deep.physics import Energy
from learn_lab.deep.runtime import Runtime
from learn_lab.errors import Refused

pytestmark = pytest.mark.torch

CPU = Runtime(device='cpu')
NU0 = 1.0 / (4e-7 * np.pi)  # air reluctivity, m/A per H
GAUSS = Points(rule='gauss', order=12, cells=2)


def _p95(predicted: np.ndarray, truth: np.ndarray) -> float:
    return float(np.percentile(np.abs(predicted - truth), 95) / np.max(np.abs(truth)))


def _dirichlet_box_1d(length: float) -> tuple[Trace, ...]:
    return (Trace('dirichlet', ((0.0,),), 0.0), Trace('dirichlet', ((length,),), 0.0))


def _square_sides(side: float, kind: str = 'dirichlet') -> tuple[Trace, ...]:
    c = ((0.0, 0.0), (side, 0.0), (side, side), (0.0, side))
    return tuple(Trace(kind, (c[i], c[(i + 1) % 4]), 0.0) for i in range(4))


# -- the analytic references ------------------------------------------------------------------------------------------


def poisson_1d() -> FieldProblem:
    return FieldProblem((Region.box('rod', (0.0,), (1.0,), coefficient=1.0, source=1.0),), _dirichlet_box_1d(1.0))


def poisson_1d_truth(x: np.ndarray) -> np.ndarray:
    return x[:, 0] * (1.0 - x[:, 0]) / 2.0


def poisson_2d() -> FieldProblem:
    return FieldProblem((Region.box('plate', (0.0, 0.0), (1.0, 1.0), coefficient=1.0, source=1.0),), _square_sides(1.0))


def poisson_2d_truth(xy: np.ndarray) -> np.ndarray:
    """``-lap u = 1`` on the unit square, ``u = 0`` on its sides: the double sine series over odd modes."""
    u = np.zeros(len(xy))
    for m in range(1, 80, 2):
        for n in range(1, 80, 2):
            coefficient = 16.0 / (np.pi**4 * m * n * (m * m + n * n))
            u += coefficient * np.sin(m * np.pi * xy[:, 0]) * np.sin(n * np.pi * xy[:, 1])
    return u


#: The layered actuator stack in y (meters): yoke iron, coil, air gap, armature iron; reluctivity and current density.
STACK = (
    ('yoke', 0.0, 2e-3, NU0 / 1000.0, 0.0),
    ('coil', 2e-3, 5e-3, NU0, 2e6),
    ('gap', 5e-3, 6e-3, NU0, 0.0),
    ('armature', 6e-3, 10e-3, NU0 / 1000.0, 0.0),
)


def actuator() -> FieldProblem:
    regions = tuple(Region.box(n, (lo,), (hi,), coefficient=nu, source=j) for n, lo, hi, nu, j in STACK)
    return FieldProblem(regions, _dirichlet_box_1d(STACK[-1][2]))


def actuator_truth(y: np.ndarray) -> np.ndarray:
    """``-(nu A')' = J`` with ``A = 0`` at both ends: the flux ``H = nu A' = C - int J`` is piecewise linear, ``A`` its
    integral over ``nu``; ``C`` is the one constant that closes ``A(top) = 0`` (``A`` is affine in ``C``).
    """

    def a(c: float, at: np.ndarray) -> np.ndarray:
        out, base, charge = np.zeros_like(at), 0.0, 0.0
        for _, lo, hi, nu, j in STACK:
            inside = (at >= lo) & (at <= hi)
            s = at[inside] - lo
            out[inside] = base + ((c - charge) * s - j * s * s / 2.0) / nu
            w = hi - lo
            base += ((c - charge) * w - j * w * w / 2.0) / nu
            charge += j * w
        return out

    top = np.array([STACK[-1][2]])
    a0, a1 = a(0.0, top)[0], a(1.0, top)[0]
    return a(-a0 / (a1 - a0), y[:, 0])


# -- the declaration --------------------------------------------------------------------------------------------------


def test_the_interfaces_are_derived_from_shared_region_edges():
    left = Region.box('left', (0.0, 0.0), (0.5, 1.0), coefficient=1.0, source=0.0)
    right = Region.box('right', (0.5, 0.25), (1.0, 0.75), coefficient=2.0, source=0.0)
    problem = FieldProblem((left, right), ())
    ((a, b, segment),) = problem.interfaces
    assert (a, b) == ('left', 'right')
    assert sorted(segment) == [(0.5, 0.25), (0.5, 0.75)]
    assert [s for *_, s in actuator().interfaces] == [((2e-3,),), ((5e-3,),), ((6e-3,),)]


def test_the_declaration_refuses_what_it_cannot_mean():
    with pytest.raises(Refused, match='coefficient'):
        Region.box('bad', (0.0,), (1.0,), coefficient=0.0, source=1.0)
    with pytest.raises(Refused, match='dirichlet'):
        Trace('robin', ((0.0,),), 0.0)
    with pytest.raises(Refused, match='method'):
        FieldTrainer(method='galerkin')
    with pytest.raises(Refused, match='ansatz'):
        FieldTrainer(ansatz='exact')
    with pytest.raises(Refused, match='rar'):
        FieldTrainer(method='collocation', points=Points(resample='redraw', every=10))
    with pytest.raises(Refused, match='per_region'):
        FieldTrainer(method='collocation', columns='single').provider(actuator())
    with pytest.raises(Refused, match='region'):
        FieldProblem(
            (Region.box('rod', (0.0,), (1.0,), coefficient=1.0, source=1.0),), (Trace('dirichlet', ((2.0,),), 0.0),)
        )


def test_the_hard_ansatz_holds_the_dirichlet_traces_and_interface_continuity_whatever_the_net():
    left = Region.box('left', (0.0, 0.0), (0.5, 1.0), coefficient=1.0, source=0.0)
    right = Region.box('right', (0.5, 0.0), (1.0, 1.0), coefficient=4.0, source=0.0)
    traces = (Trace('dirichlet', ((0.0, 0.0), (0.0, 1.0)), 1.0), Trace('dirichlet', ((1.0, 0.0), (1.0, 1.0)), -2.0))
    provider = FieldTrainer(ansatz='hard').provider(FieldProblem((left, right), traces))
    raw = torch.randn(4, provider.latent, dtype=torch.float64)
    edge = CPU.tensor(np.array([[0.0, 0.3], [0.0, 0.8], [1.0, 0.2], [1.0, 0.9]]))
    u = provider.ansatz(edge, raw)
    assert np.allclose(u[:2, 0].numpy(), 1.0) and np.allclose(u[2:, 1].numpy(), -2.0)
    at = CPU.tensor(np.array([[0.5, 0.1], [0.5, 0.6]]))
    both = provider.ansatz(at, raw[:2])
    assert float((both[:, 0] - both[:, 1]).abs().max()) < 1e-12
    off = provider.ansatz(at + CPU.tensor(np.array([0.1, 0.0])), raw[:2])
    assert float((off[:, 0] - off[:, 1]).abs().max()) > 1e-6  # control: away from the interface they differ


def test_the_ritz_first_variation_equals_the_weak_residual():
    """``dE[u + eps v]/deps`` at 0 equals ``int k grad u . grad v - f v dV - int h v ds`` on the same quadrature."""
    left = Region.box('left', (0.0, 0.0), (0.5, 1.0), coefficient=1.0, source=3.0)
    right = Region.box('right', (0.5, 0.0), (1.0, 1.0), coefficient=4.0, source=-1.0)
    traces = (Trace('dirichlet', ((0.0, 0.0), (0.0, 1.0)), 0.0), Trace('neumann', ((1.0, 0.0), (1.0, 1.0)), 2.5))
    problem = FieldProblem((left, right), traces)
    provider = FieldTrainer(method='ritz', ansatz='soft', columns='single', points=GAUSS).provider(problem)
    points = {k: p.detach().requires_grad_(True) for k, p in provider.collocation(CPU).items()}

    def u(x):
        return torch.sin(1.3 * x[:, :1]) * torch.cos(0.7 * x[:, 1:]) + x[:, :1] ** 2

    def v(x):
        return x[:, :1] * torch.exp(x[:, 1:])

    eps = torch.zeros((), dtype=torch.float64, requires_grad=True)
    parts = provider.energy(lambda x: u(x) + eps * v(x), points, {})
    energy = sum(p.loss() * p.scale for p in parts.values() if isinstance(p, Energy))
    first_variation = float(torch.autograd.grad(energy, eps)[0])

    weak = 0.0
    for region in problem.regions:
        x = points[f'pde:{region.name}']
        w = points[f'weight:{region.name}']
        gu = torch.autograd.grad(u(x).sum(), x)[0]
        gv = torch.autograd.grad(v(x).sum(), x)[0]
        integrand = region.coefficient * (gu * gv).sum(1) - region.source * v(x)[:, 0]
        weak += float((w.detach() * integrand.detach()).sum())
    xs, ws = points['neumann:1'], points['weight:neumann:1']
    weak -= float((ws.detach() * 2.5 * v(xs)[:, 0].detach()).sum())
    assert first_variation == pytest.approx(weak, rel=1e-10, abs=1e-12)
    # control: the weak residual is not trivially zero for this pair
    assert abs(weak) > 1e-2


# -- the analytic acceptance ------------------------------------------------------------------------------------------

#: The schedules each case is judged under (float64, CPU, seed 0); the measured p95 fractions are quoted per bar.
SCHEDULE_1D = Schedule(adam_steps=2000, learning_rate=1e-3, lbfgs_steps=300)
SCHEDULE_2D = Schedule(adam_steps=2000, learning_rate=1e-3, lbfgs_steps=300)
COLLOCATION_POINTS = Points(interior=256, boundary=32, interface=1)


def _judge(problem, method, truth, grid, schedule, points, hidden, ansatz='hard', penalty=100.0):
    start = time.perf_counter()
    solved = fit(
        problem,
        method,
        ansatz=ansatz,
        penalty=penalty,
        schedule=schedule,
        points=points,
        seed=0,
        hidden=hidden,
        runtime=CPU,
    )
    seconds = time.perf_counter() - start
    p95 = _p95(solved.predict(grid), truth(grid))
    print(f'{method} {ansatz}: p95 {p95:.3e} of peak in {seconds:.1f} s')  # noqa: T201 -- the measured record
    return solved, p95


@pytest.mark.parametrize(
    ('method', 'points', 'bar'), [('collocation', COLLOCATION_POINTS, 1e-2), ('ritz', GAUSS, 1e-2)]
)
def test_the_1d_poisson_meets_its_closed_form(method, points, bar):
    grid = np.linspace(0.0, 1.0, 401)[:, None]
    _, p95 = _judge(poisson_1d(), method, poisson_1d_truth, grid, SCHEDULE_1D, points, (24, 24))
    assert p95 <= bar


@pytest.mark.parametrize(
    ('method', 'points', 'bar'), [('collocation', COLLOCATION_POINTS, 2e-2), ('ritz', GAUSS, 2e-2)]
)
def test_the_2d_poisson_meets_its_series(method, points, bar):
    g = np.linspace(0.0, 1.0, 51)
    grid = np.stack([a.ravel() for a in np.meshgrid(g, g, indexing='ij')], axis=1)
    _, p95 = _judge(poisson_2d(), method, poisson_2d_truth, grid, SCHEDULE_2D, points, (32, 32))
    assert p95 <= bar


@pytest.mark.parametrize(
    ('method', 'points', 'ansatz', 'penalty'),
    [('collocation', COLLOCATION_POINTS, 'soft', 1e3), ('ritz', GAUSS, 'hard', 100.0)],
)
def test_the_layered_actuator_meets_its_closed_form(method, points, ansatz, penalty):
    """Soft collocation at penalty 100 measured p95 5.7e-2 (the soft traces under-held); at 1e3 it meets the bar."""
    grid = np.linspace(0.0, STACK[-1][2], 1001)[:, None]
    _, p95 = _judge(actuator(), method, actuator_truth, grid, SCHEDULE_1D, points, (24, 24), ansatz, penalty)
    assert p95 <= 0.05


def test_a_query_inside_the_box_but_outside_every_region_is_refused():
    left = Region.box('left', (0.0, 0.0), (0.5, 1.0), coefficient=1.0, source=1.0)
    notch = Region.box('notch', (0.5, 0.25), (1.0, 0.75), coefficient=2.0, source=0.0)
    problem = FieldProblem((left, notch), (Trace('dirichlet', ((0.0, 0.0), (0.0, 1.0)), 0.0),))
    trainer = FieldTrainer(schedule=Schedule(adam_steps=1), points=GAUSS, hidden=(4,), runtime=CPU)
    solved = trainer.fit(problem)
    assert solved.predict(np.array([[0.9, 0.5]])).shape == (1,)  # control: inside the notch is answered
    with pytest.raises(Refused, match='no region'):
        solved.predict(np.array([[0.9, 0.1]]))


# -- the time-harmonic (eddy-current) problem: -div(nu grad A) + j omega sigma A = J, A = Re + j Im ----------------------

OMEGA = 2 * np.pi * 50.0
SIGMA = 5.8e7  # copper, S/m
DELTA = float(np.sqrt(2.0 / (OMEGA * SIGMA / NU0)))  # the skin depth, m (~9.3 mm)
SLAB = 4.0 * DELTA
A0 = (1.0 + 0.5j) * 1e-3  # the surface potential, Wb/m
K = (1.0 + 1.0j) / DELTA


def eddy_slab_truth(x: np.ndarray) -> np.ndarray:
    """The 1-D eddy slab, ``A(0) = A(d) = A0``: ``A = A0 cosh(k (x - d/2)) / cosh(k d/2)``, ``k = (1 + j)/delta``."""
    return A0 * np.cosh(K * (x[:, 0] - SLAB / 2)) / np.cosh(K * SLAB / 2)


def eddy_slab() -> FieldProblem:
    """Two copper halves (an interface on both parts), Dirichlet ``A0`` at ``x = 0``, the closed form's complex
    Neumann flux ``nu dA/dx`` at ``x = d``.
    """
    flux = NU0 * A0 * K * np.sinh(K * SLAB / 2) / np.cosh(K * SLAB / 2)
    return FieldProblem(
        (
            Region.box('left', (0.0,), (SLAB / 2,), coefficient=NU0, conductivity=SIGMA),
            Region.box('right', (SLAB / 2,), (SLAB,), coefficient=NU0, conductivity=SIGMA),
        ),
        (Trace('dirichlet', ((0.0,),), A0), Trace('neumann', ((SLAB,),), flux)),
        angular_frequency=OMEGA,
    )


def test_the_closed_form_zeroes_every_harmonic_residual():
    """The provider's coupled real system vanishes at the closed form: each term is O(roundoff) in its own scale."""
    trainer = FieldTrainer(method='collocation', ansatz='soft', points=COLLOCATION_POINTS, runtime=CPU)
    provider = trainer.provider(eddy_slab())
    assert provider.outputs == 4  # (Re, Im) per region column
    k = torch.tensor(K, dtype=torch.complex128)

    def field(x: torch.Tensor) -> torch.Tensor:
        a = A0 * torch.cosh(k * (x[:, 0] - SLAB / 2)) / torch.cosh(k * SLAB / 2)
        return torch.stack([a.real, a.real, a.imag, a.imag], dim=1)

    points = {n: p.requires_grad_(True) for n, p in provider.collocation(CPU).items()}
    for name, term in provider.residuals(field, points, {}).items():
        assert float(term.loss().detach()) < 1e-12, name


def test_a_harmonic_problem_refuses_ritz_and_an_undeclared_frequency():
    with pytest.raises(Refused, match='saddle'):
        FieldTrainer(method='ritz', runtime=CPU).provider(eddy_slab())
    with pytest.raises(Refused, match='angular_frequency'):
        FieldProblem((Region.box('a', (0.0,), (1.0,), coefficient=1.0, conductivity=1.0),))
    with pytest.raises(Refused, match='angular_frequency'):
        FieldProblem((Region.box('a', (0.0,), (1.0,), coefficient=1.0, source=1j),))


def test_the_eddy_slab_meets_its_closed_form_by_collocation():
    grid = np.linspace(0.0, SLAB, 801)[:, None]
    start = time.perf_counter()
    solved = fit(
        eddy_slab(),
        'collocation',
        schedule=SCHEDULE_1D,
        points=COLLOCATION_POINTS,
        seed=0,
        hidden=(24, 24),
        runtime=CPU,
    )
    seconds = time.perf_counter() - start
    predicted, truth = solved.predict(grid), eddy_slab_truth(grid)
    assert np.iscomplexobj(predicted)
    p95 = _p95(predicted, truth)
    print(f'eddy slab collocation hard: p95 {p95:.3e} of peak in {seconds:.1f} s')  # noqa: T201 -- the measured record
    assert p95 <= 0.05
