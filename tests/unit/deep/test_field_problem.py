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

from learn_lab import artifact
from learn_lab.deep import physics
from learn_lab.deep.field_problem import FieldProblem, FieldTrainer, Points, Region, Trace, fit
from learn_lab.deep.fit import Schedule
from learn_lab.deep.networks import MLP
from learn_lab.deep.physics import Energy
from learn_lab.deep.runtime import Runtime, numpy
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
    with pytest.raises(Refused, match='flux_offset'):
        Region.box('bad', (0.0, 0.0), (1.0, 1.0), coefficient=1.0, flux_offset=(1.0,))
    with pytest.raises(Refused, match='reaction'):
        Region.box('bad', (0.0,), (1.0,), coefficient=1.0, reaction=float('nan'))
    with pytest.raises(Refused, match='indefinite'):
        FieldTrainer(method='ritz').provider(
            FieldProblem((Region.box('duct', (0.0,), (1.0,), coefficient=1.0, reaction=-2.0),), _dirichlet_box_1d(1.0))
        )
    with pytest.raises(Refused, match='angular_frequency'):
        FieldProblem((Region.box('rod', (0.0,), (1.0,), coefficient=1.0, source=lambda x: 1j * x[:, 0]),))
    bad_callable = Region.box('rod', (0.0,), (1.0,), coefficient=1.0, source=lambda _x: np.array([1.0, 2.0]))
    with pytest.raises(Refused, match='callable source'):
        bad_callable.source_at(np.array([[0.1], [0.5], [0.9]]))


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


def test_the_ritz_first_variation_includes_flux_offset_reaction_and_callable_source():
    """``dE[u + eps v]/deps`` at 0 matches ``int (k grad u + q_0) . grad v + r u v - f(x) v dV - int h v ds``."""
    left = Region.box(
        'left',
        (0.0, 0.0),
        (0.5, 1.0),
        coefficient=1.5,
        source=lambda xy: 2.0 * xy[:, 0] - 0.5 * xy[:, 1],
        flux_offset=(0.8, -0.3),
        reaction=2.2,
    )
    right = Region.box(
        'right',
        (0.5, 0.0),
        (1.0, 1.0),
        coefficient=3.5,
        source=lambda xy: np.cos(xy[:, 0] + xy[:, 1]),
        flux_offset=(-0.4, 0.6),
        reaction=0.7,
    )
    traces = (Trace('dirichlet', ((0.0, 0.0), (0.0, 1.0)), 0.0), Trace('neumann', ((1.0, 0.0), (1.0, 1.0)), -1.2))
    problem = FieldProblem((left, right), traces)
    provider = FieldTrainer(method='ritz', ansatz='soft', columns='single', points=GAUSS).provider(problem)
    points = {k: p.detach().requires_grad_(True) for k, p in provider.collocation(CPU).items()}

    def u(x):
        return torch.sin(1.1 * x[:, :1]) * torch.cos(0.9 * x[:, 1:]) + 0.5 * x[:, :1] ** 2

    def v(x):
        return (x[:, :1] + 0.2) * torch.exp(0.4 * x[:, 1:])

    eps = torch.zeros((), dtype=torch.float64, requires_grad=True)
    parts = provider.energy(lambda x: u(x) + eps * v(x), points, {})
    energy = sum(p.loss() * p.scale for p in parts.values() if isinstance(p, Energy))
    first_variation = float(torch.autograd.grad(energy, eps)[0])

    weak = 0.0
    for region in problem.regions:
        x = points[f'pde:{region.name}']
        w = points[f'weight:{region.name}']
        u_val, v_val = u(x)[:, 0], v(x)[:, 0]
        gu = torch.autograd.grad(u_val.sum(), x)[0]
        gv = torch.autograd.grad(v_val.sum(), x)[0]
        q0 = torch.as_tensor(region.flux_offset, dtype=torch.float64)
        f_val = torch.as_tensor(region.source_at(numpy(x)).real, dtype=torch.float64)
        integrand = ((region.coefficient * gu + q0) * gv).sum(1) + region.reaction * u_val * v_val - f_val * v_val
        weak += float((w.detach() * integrand.detach()).sum())
    xs, ws = points['neumann:1'], points['weight:neumann:1']
    weak -= float((ws.detach() * (-1.2) * v(xs)[:, 0].detach()).sum())
    assert first_variation == pytest.approx(weak, rel=1e-10, abs=1e-12)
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
    # Real at both corners x = 0 and x = 1, complex in the interior: caught by interior probing at construction.
    with pytest.raises(Refused, match='angular_frequency'):
        FieldProblem((Region.box('a', (0.0,), (1.0,), coefficient=1.0, source=lambda x: np.exp(1j * np.pi * x[:, 0])),))
    # Exact zero at every initial probe point (0, 0.25, 0.5, 0.75, 1), complex on quadrature/collocation points:
    # refused at evaluation rather than silently dropping the imaginary part.
    evasive = FieldProblem(
        (
            Region.box(
                'a',
                (0.0,),
                (1.0,),
                coefficient=1.0,
                source=lambda x: 1j * x[:, 0] * (x[:, 0] - 0.25) * (x[:, 0] - 0.5) * (x[:, 0] - 0.75) * (x[:, 0] - 1.0),
            ),
        ),
        _dirichlet_box_1d(1.0),
    )
    for method in ('collocation', 'ritz'):
        with pytest.raises(Refused, match='angular_frequency'):
            fit(
                evasive,
                method,
                schedule=Schedule(adam_steps=1, lbfgs_steps=0),
                points=GAUSS if method == 'ritz' else COLLOCATION_POINTS,
                hidden=(4,),
                runtime=CPU,
            )


def test_derived_natural_boundaries_are_named_on_problem_solution_and_collocation_residuals():
    problem = FieldProblem(
        (Region.box('duct', (0.0, 0.0), (1.0, 0.5), coefficient=1.0, reaction=1.0),),
        (Trace('dirichlet', ((0.0, 0.0), (0.0, 0.5)), 1.0),),
    )
    assert len(problem.derived_natural_boundaries) == 3
    assert all(name == 'duct' for name, _ in problem.derived_natural_boundaries)
    trainer = FieldTrainer(
        method='collocation',
        ansatz='soft',
        hidden=(4,),
        schedule=Schedule(adam_steps=1, lbfgs_steps=0),
        points=Points(rule='gauss', order=2, cells=1),
        runtime=CPU,
    )
    provider = trainer.provider(problem)
    pts = {n: p.requires_grad_(True) for n, p in provider.collocation(CPU).items()}
    terms = provider.residuals(lambda x: (x**2).sum(dim=1, keepdim=True), pts, {})
    assert {k for k in terms if k.startswith('natural:')} == {'natural:duct:0', 'natural:duct:1', 'natural:duct:2'}
    solved = trainer.fit(problem)
    assert solved.derived_natural_boundaries == problem.derived_natural_boundaries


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


# -- 2-D permanent-magnet + coil stack, Helmholtz negative reaction, chained callable source, artifact round-trip ------

PM_STACK_2D = (
    ('iron_left', 0.0, 6e-3, NU0 / 1000.0, 0.0, 0.0),
    ('magnet', 6e-3, 10e-3, NU0 / 1.05, 0.0, 1.05),
    ('air_gap', 10e-3, 12e-3, NU0, 0.0, 0.0),
    ('coil', 12e-3, 16e-3, NU0, 2.0e6, 0.0),
    ('iron_right', 16e-3, 22e-3, NU0 / 1000.0, 0.0, 0.0),
)
PM_SPAN = 22e-3


def magnetized_actuator_2d() -> FieldProblem:
    regions = tuple(
        Region.box(name, (lo, 0.0), (hi, PM_SPAN), coefficient=nu, source=j, flux_offset=(nu * br, 0.0))
        for name, lo, hi, nu, j, br in PM_STACK_2D
    )
    traces = (
        Trace('dirichlet', ((0.0, 0.0), (0.0, PM_SPAN)), 0.0),
        Trace('dirichlet', ((PM_SPAN, 0.0), (PM_SPAN, PM_SPAN)), 0.0),
    )
    return FieldProblem(regions, traces)


def magnetized_actuator_2d_truth(xy: np.ndarray) -> np.ndarray:
    """Exact 1-D closed form along ``x`` for ``-div(nu grad A + (nu B_ry, 0)) = J`` with natural ``y`` walls."""
    thick = np.array([hi - lo for _, lo, hi, *_ in PM_STACK_2D])
    starts = np.array([lo for _, lo, *_ in PM_STACK_2D])
    nu_arr = np.array([nu for _, _, _, nu, *_ in PM_STACK_2D])
    j_arr = np.array([j for _, _, _, _, j, _ in PM_STACK_2D])
    br_arr = np.array([br for *_, br in PM_STACK_2D])
    enc = np.concatenate(([0.0], np.cumsum(j_arr * thick)[:-1]))
    g0 = float(np.sum((enc * thick + 0.5 * j_arr * thick**2) / nu_arr) + np.sum(br_arr * thick)) / float(
        np.sum(thick / nu_arr)
    )

    def rise(loc, idx):
        return ((g0 - enc[idx]) * loc - 0.5 * j_arr[idx] * loc**2) / nu_arr[idx] - br_arr[idx] * loc

    v0 = np.concatenate(([0.0], np.cumsum(rise(thick, slice(None)))[:-1]))
    xs = xy[:, 0]
    lay = np.clip(np.searchsorted(starts, xs, side='right') - 1, 0, len(thick) - 1)
    return v0[lay] + rise(xs - starts[lay], lay)


@pytest.mark.parametrize(
    ('method', 'ansatz', 'schedule', 'hidden'),
    [
        ('collocation', 'soft', Schedule(adam_steps=500, learning_rate=1e-3, lbfgs_steps=200), (16, 16)),
        ('ritz', 'hard', Schedule(adam_steps=1000, learning_rate=1e-3, lbfgs_steps=200), (24, 24)),
    ],
)
def test_the_2d_magnetized_layered_actuator_meets_its_closed_form(method, ansatz, schedule, hidden):
    problem = magnetized_actuator_2d()
    assert len(problem.natural_boundaries) == 10  # 5 top + 5 bottom adiabatic/natural edges
    xs = np.linspace(0.0, PM_SPAN, 221)
    ys = np.linspace(0.0, PM_SPAN, 21)
    grid = np.stack([a.ravel() for a in np.meshgrid(xs, ys, indexing='ij')], axis=1)
    points = Points(rule='gauss', order=6, cells=3, boundary=50, interface=50)
    _, p95 = _judge(problem, method, magnetized_actuator_2d_truth, grid, schedule, points, hidden, ansatz, 100.0)
    assert p95 <= 0.05


def test_a_helmholtz_duct_with_negative_reaction_meets_its_closed_form():
    """2-D rigid acoustic duct ``-div((1/rho) grad p) - (omega^2 / (rho c^2)) p = 0`` driven ``p(0, y) = 1``."""
    rho, wave_number, length, height = 1.2, 1.2, 1.0, 0.5
    inv_rho = 1.0 / rho
    reaction = -inv_rho * wave_number**2
    problem = FieldProblem(
        (Region.box('air', (0.0, 0.0), (length, height), coefficient=inv_rho, reaction=reaction),),
        (Trace('dirichlet', ((0.0, 0.0), (0.0, height)), 1.0),),
    )
    assert len(problem.natural_boundaries) == 3

    def truth(xy: np.ndarray) -> np.ndarray:
        return np.cos(wave_number * (length - xy[:, 0])) / np.cos(wave_number * length)

    xs = np.linspace(0.0, length, 81)
    ys = np.linspace(0.0, height, 21)
    grid = np.stack([a.ravel() for a in np.meshgrid(xs, ys, indexing='ij')], axis=1)
    points = Points(rule='gauss', order=8, cells=3, boundary=32, interface=32)
    _, p95 = _judge(problem, 'collocation', truth, grid, SCHEDULE_1D, points, (24, 24), 'soft', 100.0)
    assert p95 <= 0.02


def test_a_chained_eddy_current_joule_source_heats_a_slab_to_its_closed_form():
    """Chained harmonic eddy-current fit -> callable Joule heat source ``0.5 sigma omega^2 |A(x)|^2`` conduction."""
    eddy_solved = fit(
        eddy_slab(),
        'collocation',
        schedule=SCHEDULE_1D,
        points=COLLOCATION_POINTS,
        seed=0,
        hidden=(24, 24),
        runtime=CPU,
    )
    kappa, t_wall = 400.0, 0.0

    def joule_heat(x: np.ndarray) -> np.ndarray:
        a_val = eddy_solved.predict(x)
        return 0.5 * SIGMA * OMEGA**2 * (np.abs(a_val) ** 2)

    thermal = FieldProblem(
        (Region.box('slab', (0.0,), (SLAB,), coefficient=kappa, source=joule_heat),),
        (Trace('dirichlet', ((0.0,),), t_wall), Trace('dirichlet', ((SLAB,),), t_wall)),
    )

    def thermal_truth(x: np.ndarray) -> np.ndarray:
        s = x[:, 0] - SLAB / 2.0
        c = 0.25 * SIGMA * OMEGA**2 * (abs(A0) ** 2) / (abs(np.cosh(K * SLAB / 2.0)) ** 2)
        return t_wall + (c * DELTA**2 / (4.0 * kappa)) * (
            (np.cosh(SLAB / DELTA) - np.cosh(2.0 * s / DELTA)) + (np.cos(2.0 * s / DELTA) - np.cos(SLAB / DELTA))
        )

    grid = np.linspace(0.0, SLAB, 401)[:, None]
    _, p95 = _judge(thermal, 'collocation', thermal_truth, grid, SCHEDULE_1D, GAUSS, (24, 24), 'hard', 100.0)
    assert p95 <= 0.02


def test_artifact_round_trips_flux_offset_and_reaction_and_refuses_callable_source(tmp_path):
    problem = FieldProblem(
        (
            Region.box('left', (0.0,), (0.5,), coefficient=1.0, flux_offset=(0.5,), reaction=0.3),
            Region.box('right', (0.5,), (1.0,), coefficient=4.0, source=1.0),
        ),
        _dirichlet_box_1d(1.0),
    )
    trainer = FieldTrainer(
        method='collocation',
        ansatz='soft',
        hidden=(8,),
        schedule=Schedule(adam_steps=3, lbfgs_steps=1),
        points=Points(rule='gauss', order=4, cells=1),
        runtime=CPU,
    )
    solved = trainer.fit(problem)
    saved = artifact.save(solved, tmp_path / 'magnetized', declaration=trainer, data_identity='sha256:test')
    reloaded = artifact.load(saved)
    probe = np.linspace(0.0, 1.0, 11)[:, None]
    assert np.array_equal(solved.predict(probe), reloaded.predict(probe))

    callable_problem = FieldProblem(
        (Region.box('rod', (0.0,), (1.0,), coefficient=1.0, source=lambda x: x[:, 0]),),
        _dirichlet_box_1d(1.0),
    )
    callable_solved = trainer.fit(callable_problem)
    with pytest.raises(Refused):
        artifact.save(callable_solved, tmp_path / 'callable', declaration=trainer, data_identity='sha256:test')


# -- the output layer solved exactly ------------------------------------------------------------------------------------

FE, CU, HEIGHT, CURRENT = NU0 / 1000.0, NU0, 8e-3, 1e6


def iron_backed_conductor() -> FieldProblem:
    """A conductor between two iron layers (1:1000), its two side walls undeclared."""
    layers = [('lower', FE, 0.0), ('conductor', CU, CURRENT), ('upper', FE, 0.0)]
    width = 3 * HEIGHT
    return FieldProblem(
        tuple(
            Region.box(name, (0.0, i * HEIGHT), (width, (i + 1) * HEIGHT), coefficient=k, source=f)
            for i, (name, k, f) in enumerate(layers)
        ),
        tuple(Trace('dirichlet', ((0.0, y), (width, y)), 0.0) for y in (0.0, width)),
    )


def iron_backed_conductor_truth(y: np.ndarray) -> np.ndarray:
    face = CURRENT * HEIGHT / 2 / FE * HEIGHT
    inside = face + CURRENT / (2 * CU) * (y - HEIGHT) * (2 * HEIGHT - y)
    return np.where(y < HEIGHT, face * y / HEIGHT, np.where(y > 2 * HEIGHT, face * (3 * HEIGHT - y) / HEIGHT, inside))


@pytest.mark.parametrize('method', ['collocation', 'ritz'])
def test_the_output_layer_solved_exactly_meets_a_strong_coefficient_jump_in_seconds(method):
    # By descent alone the Ritz fit was 1 percent off after 5000 L-BFGS steps (22 minutes, measured 2026-12-23).
    solved = fit(
        iron_backed_conductor(),
        method,
        ansatz='soft',
        penalty=1e6,
        schedule=Schedule(adam_steps=50),
        points=Points(rule='gauss', order=8, cells=2),
        output_layer='direct',
        hidden=(64, 64),
        runtime=CPU,
    )
    y = np.linspace(0.0, 3 * HEIGHT, 49)
    truth = iron_backed_conductor_truth(y)
    predicted = solved.predict(np.column_stack([np.full_like(y, 1.5 * HEIGHT), y]))
    assert np.max(np.abs(predicted - truth)) < 1e-3 * np.max(truth)
    assert len(solved.history) == 51, 'one loss per step, then the solve'
    assert solved.history[-1] <= solved.history[-2]


def test_the_output_layer_is_fitted_by_descent_unless_asked_and_an_undeclared_way_is_refused():
    assert FieldTrainer().output_layer == 'descent'
    with pytest.raises(Refused, match='an output layer is fitted by one of'):
        fit(poisson_1d(), 'ritz', output_layer='exact', points=GAUSS, runtime=CPU)


@pytest.mark.parametrize('seed', range(8))
def test_a_loss_that_is_not_quadratic_in_the_output_layer_is_refused_with_its_door(seed):
    # Where the starting field lies between 0 and 0.7 this loss curves down everywhere: no step, and once no refusal.
    torch.manual_seed(seed)
    net = MLP([1, 4, 1]).to(torch.float64)
    x = torch.linspace(-1.0, 1.0, 9, dtype=torch.float64)[:, None]
    with pytest.raises(Refused, match="output_layer='descent' for a nonlinear problem"):
        physics._solve_output_layer(net, lambda _index: ((net(x) ** 3 - 1.0) ** 2).mean())


def test_a_loss_without_a_minimum_in_the_output_layer_is_refused_and_leaves_the_net_as_it_was():
    net = MLP([1, 4, 1]).to(torch.float64)
    before = [p.detach().clone() for p in net.parameters()]
    x = torch.linspace(-1.0, 1.0, 9, dtype=torch.float64)[:, None]
    with pytest.raises(Refused, match='has a minimum in the output layer'):
        physics._solve_output_layer(net, lambda _index: -(net(x) ** 2).mean())
    assert all(torch.equal(p, b) for p, b in zip(net.parameters(), before, strict=True))
