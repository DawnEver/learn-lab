"""A DECLARED stationary scalar field problem, fitted by collocation (PINN) or energy minimization (deep Ritz).

``fit(problem, method, *, ansatz, schedule, points, seed) -> SolvedField`` is the one entry. The problem is data: a
:class:`FieldProblem` of :class:`Region` s (an interval in 1-D, a simple polygon in 2-D, SI meters) each carrying a
constant ``coefficient`` ``k`` (a reluctivity, a conductivity) and ``source`` ``f`` (a current density, a heat
source), and :class:`Trace` s on boundary segments -- ``dirichlet`` (``u = value``) or ``neumann``
(``k du/dn = value``, ``n`` outward) -- for ``-div(k grad u) = f`` in every region. Interfaces are DERIVED: wherever
two regions share an edge (a shared end in 1-D), one interface carries continuity of ``u`` and of the normal flux.

The problem compiles to a :class:`~learn_lab.deep.physics.ResidualProvider` (:meth:`FieldTrainer.provider`) and
trains in :meth:`PhysicsInformedField.fit <learn_lab.deep.physics.PhysicsInformedField.fit>` -- the ONE training
loop; this module owns only the declaration and its physics. Its options, each kept selectable:

- ``method``: ``'collocation'`` squares the strong-form residual per region, the interface flux jump, the Neumann
  residual and (soft) the Dirichlet and continuity mismatches; ``'ritz'`` minimizes
  ``sum_r int (k/2 |grad u|^2 - f u) - int_N h u`` -- interface flux and Neumann conditions are its stationarity and
  never stated (:func:`test_the_ritz_first_variation_equals_the_weak_residual` checks the first variation);
- ``ansatz``: ``'soft'`` penalizes the essential conditions with the declared ``penalty`` (a dimensionless weight);
  ``'hard'`` builds them in: ``u_r = g + d (N_0 + psi N_r)`` -- ``d`` the product of the Dirichlet segments'
  approximate distances (Sukumar & Srivastava 2022), ``g`` their transfinite lift, ``psi_r`` the product of the
  signed line distances to region ``r``'s own interfaces over its span, so the shared trace ``N_0`` makes continuity exact;
- ``columns``: ``'per_region'`` gives every region its own output column (the field's kink at a coefficient jump
  lies between columns, not inside a smooth network: measured, the layered actuator); ``'single'`` is one smooth
  column -- a Ritz fit then carries the jump weakly; a collocation fit cannot (its strong form has no flux
  condition a smooth column could meet), so it is refused there when any coefficient jumps;
- :class:`Points`: per-region counts, ``'random'`` draws or a ``'gauss'`` rule (numerics-lab's Gauss-Legendre on an
  interval, its ear-clipped simplex rule on a polygon -- every interface a cell boundary, so a Ritz energy is exact
  to the rule's order and an L-BFGS polish is sound), and the resampling policy (``'redraw'`` the Ritz Monte Carlo
  draw, ``'rar'`` residual-based refinement of the collocation interiors).

Every term is dimensionless in its own unit: with ``L`` the domain's largest span and ``U`` the field scale (the
largest of ``|g|``, ``|f| L^2 / k_ref`` and ``|h| L / k_ref``, ``k_ref`` the measure-weighted harmonic mean of the
coefficients -- the series coefficient of a stack: a field is as large as its most resistive path makes it; with
``k_max`` the layered actuator's field was 40 U and collocation stalled at p95 0.999), a region's residual scale is
``min(k_r, k_ref) U / L^2`` (``k_r U / L^2`` alone made a high-k region's source invisible: measured, the coil's
whole current density was 1/600 of its scale), a flux's ``k_ref U / L``, a trace's or continuity's ``U``, the energy's ``k_ref U^2 L^(dim - 2)``;
the network's raw
columns are in units of ``U``.

KNOWN LIMIT: collocation under the HARD ansatz does not converge on the layered actuator (four layers, reluctivity
1:1000): it stalls at loss 3e-2 on a near-zero field, p95 ~1.0 of peak (2000 Adam + 300 L-BFGS, 49 s), while the soft
ansatz meets the closed form and Ritz meets it under the hard one. Use ``ansatz='soft'`` for collocation across
strong coefficient jumps.

A :class:`SolvedField` holds the network and the declaration, so it is an artifact (:mod:`learn_lab.artifact`)
even under a hard ansatz: the ansatz is rebuilt from the problem, never stored as code.

The module is ``field_problem``, not ``field``: :mod:`learn_lab.deep.field` is the grid-to-grid U-Net, and the subject
here is the declared problem both methods solve.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
from numerics_lab import quadrature
from numerics_lab.quadrature import ear_clip, gauss_legendre_box

from learn_lab.deep.fit import Schedule
from learn_lab.deep.physics import Energy, FittedField, PhysicsInformedField, Resample, Ritz, Term, derivative
from learn_lab.deep.runtime import Runtime, numpy
from learn_lab.errors import refuse
from learn_lab.validity import BoxEnvelope

__all__ = ['FieldProblem', 'FieldTrainer', 'Points', 'Region', 'SolvedField', 'Trace', 'fit']

METHODS = ('collocation', 'ritz')
ANSATZES = ('soft', 'hard')
COLUMNS = ('per_region', 'single')
RULES = ('random', 'gauss')
RESAMPLES = ('none', 'redraw', 'rar')
KINDS = ('dirichlet', 'neumann')
#: The default schedule: Adam, then an L-BFGS polish (sound on a gauss rule or collocation points).
SCHEDULE = Schedule(adam_steps=2000, learning_rate=1e-3, lbfgs_steps=300)
_TOL = 1e-9  # a geometric tolerance, as a fraction of the domain's largest span


def _vertices(points: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(c) for c in p) for p in points)


@dataclass(frozen=True, slots=True)
class Region:
    """One material region: ``vertices`` -- an interval ``((a,), (b,))`` in 1-D, a simple polygon in 2-D, meters --
    its constant ``coefficient`` ``k > 0`` and ``source`` ``f``, each in the problem's own units.
    """

    name: str
    vertices: tuple[tuple[float, ...], ...]
    coefficient: float
    source: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, 'vertices', _vertices(self.vertices))
        object.__setattr__(self, 'coefficient', float(self.coefficient))
        object.__setattr__(self, 'source', float(self.source))
        if not (np.isfinite(self.coefficient) and self.coefficient > 0):
            refuse(f'region {self.name!r}: a coefficient is finite and > 0, got {self.coefficient}')
        if not np.isfinite(self.source):
            refuse(f'region {self.name!r}: a source is finite, got {self.source}')
        dims = {len(p) for p in self.vertices}
        if len(dims) != 1 or dims.pop() not in (1, 2):
            refuse(f'region {self.name!r}: vertices are all 1-D or all 2-D points, got {self.vertices}')
        if self.dim == 1 and not (len(self.vertices) == 2 and self.vertices[0][0] < self.vertices[1][0]):
            refuse(f'region {self.name!r}: a 1-D region is an interval ((a,), (b,)) with a < b, got {self.vertices}')
        if self.dim == 2 and (len(self.vertices) < 3 or not abs(_area(np.array(self.vertices))) > 0):
            refuse(f'region {self.name!r}: a 2-D region is a simple polygon of >= 3 vertices with an area')

    @classmethod
    def box(cls, name: str, lower: Sequence[float], upper: Sequence[float], *, coefficient: float, source: float = 0.0):
        """The axis-aligned box ``lower <= x <= upper`` (1-D or 2-D) as a region."""
        if len(lower) == 1:
            return cls(name, ((lower[0],), (upper[0],)), coefficient, source)
        (x0, y0), (x1, y1) = lower, upper
        return cls(name, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)), coefficient, source)

    @property
    def dim(self) -> int:
        return len(self.vertices[0])

    @property
    def measure(self) -> float:
        """Its length (1-D) or area (2-D) in m^dim."""
        v = np.array(self.vertices)
        return float(v[1, 0] - v[0, 0]) if self.dim == 1 else abs(_area(v))

    def edges(self) -> list[np.ndarray]:
        """Its boundary as segments: the two ends ``(1, 1)`` in 1-D, the polygon's edges ``(2, 2)`` in 2-D."""
        v = np.array(self.vertices)
        if self.dim == 1:
            return [v[:1], v[1:]]
        return [np.stack([v[i], v[(i + 1) % len(v)]]) for i in range(len(v))]


@dataclass(frozen=True, slots=True)
class Trace:
    """A boundary condition on one ``segment`` -- a point ``((x,),)`` in 1-D, ``((x0, y0), (x1, y1))`` in 2-D:
    ``dirichlet`` (``u = value``) or ``neumann`` (``k du/dn = value``, ``n`` the outward normal).
    """

    kind: str
    segment: tuple[tuple[float, ...], ...]
    value: float

    def __post_init__(self) -> None:
        object.__setattr__(self, 'segment', _vertices(self.segment))
        object.__setattr__(self, 'value', float(self.value))
        if self.kind not in KINDS:
            refuse(f'a trace is one of {KINDS}, got {self.kind!r}')
        dim = len(self.segment[0])
        if len(self.segment) != dim or any(len(p) != dim for p in self.segment) or dim not in (1, 2):
            refuse(f'a trace segment is one point in 1-D or two in 2-D, got {self.segment}')
        if not np.isfinite(self.value):
            refuse(f'a trace value is finite, got {self.value}')


def _area(v: np.ndarray) -> float:
    """The signed shoelace area of polygon *v* ``(k, 2)``."""
    return 0.5 * float(np.sum(v[:, 0] * np.roll(v[:, 1], -1) - np.roll(v[:, 0], -1) * v[:, 1]))


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


@dataclass(frozen=True, slots=True)
class FieldProblem:
    """``-div(k grad u) = f`` per region, the traces on the boundary, the interfaces derived from shared edges."""

    regions: tuple[Region, ...]
    traces: tuple[Trace, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, 'regions', tuple(self.regions))
        object.__setattr__(self, 'traces', tuple(self.traces))
        if not self.regions:
            refuse('a field problem declares at least one region')
        names = [r.name for r in self.regions]
        if len(set(names)) != len(names):
            refuse(f'region names are unique, got {names}')
        if any(not n or ':' in n or '|' in n for n in names):
            refuse(f"a region name is non-empty without ':' or '|' (it keys the condition names), got {names}")
        if len({r.dim for r in self.regions}) != 1:
            refuse('every region of a problem has the same dimension')
        for i, trace in enumerate(self.traces):
            if len(trace.segment[0]) != self.dim:
                refuse(f'trace {i} is {len(trace.segment[0])}-D in a {self.dim}-D problem')
            if (self.locate(np.array(trace.segment)) < 0).any():
                refuse(f'trace {i} ({trace.segment}) lies on no region; a trace sits on a region boundary')

    @property
    def dim(self) -> int:
        return self.regions[0].dim

    @property
    def domain(self) -> BoxEnvelope:
        return BoxEnvelope.of(np.array([p for r in self.regions for p in r.vertices]))

    @property
    def length(self) -> float:
        """The domain's largest span, meters."""
        d = self.domain
        return float(np.max(d.upper - d.lower))

    @property
    def interfaces(self) -> tuple[tuple[str, str, tuple[tuple[float, ...], ...]], ...]:
        """``(region a, region b, shared segment)`` for every pair of regions sharing an edge (an end in 1-D)."""
        tol = _TOL * self.length
        found = []
        for i, a in enumerate(self.regions):
            for b in self.regions[i + 1 :]:
                for ea in a.edges():
                    for eb in b.edges():
                        shared = _overlap(ea, eb, tol)
                        if shared is not None:
                            found.append((a.name, b.name, _vertices(shared)))
        return tuple(found)

    def locate(self, x: np.ndarray) -> np.ndarray:
        """The index of the first region holding each row of *x* (its boundary included), ``-1`` where none does."""
        x = np.atleast_2d(np.asarray(x, float))
        tol = _TOL * self.length
        out = np.full(len(x), -1)
        for index in range(len(self.regions) - 1, -1, -1):
            out[_inside(self.regions[index], x, tol)] = index
        return out


def _overlap(ea: np.ndarray, eb: np.ndarray, tol: float) -> np.ndarray | None:
    """The common part of two edges (1-D: equal ends; 2-D: collinear segments overlapping by more than *tol*)."""
    if ea.shape[1] == 1:
        return ea if abs(ea[0, 0] - eb[0, 0]) <= tol else None
    d = ea[1] - ea[0]
    length = float(np.hypot(*d))
    if abs(_cross(d, eb[0] - ea[0])) / length > tol or abs(_cross(d, eb[1] - ea[0])) / length > tol:
        return None
    t = sorted(float(np.dot(p - ea[0], d)) / length**2 for p in eb)
    lo, hi = max(0.0, t[0]), min(1.0, t[1])
    if (hi - lo) * length <= tol:
        return None
    return np.stack([ea[0] + lo * d, ea[0] + hi * d])


def _inside(region: Region, x: np.ndarray, tol: float) -> np.ndarray:
    """Whether each row of *x* lies in *region* or within *tol* of its boundary."""
    v = np.array(region.vertices)
    if region.dim == 1:
        return (x[:, 0] >= v[0, 0] - tol) & (x[:, 0] <= v[1, 0] + tol)
    a, b = v, np.roll(v, -1, axis=0)
    px, py = x[:, None, 0], x[:, None, 1]
    crosses = ((a[:, 1] > py) != (b[:, 1] > py)) & (
        px < (b[:, 0] - a[:, 0]) * (py - a[:, 1]) / np.where(b[:, 1] == a[:, 1], 1.0, b[:, 1] - a[:, 1]) + a[:, 0]
    )
    d = b - a
    t = np.clip(((px - a[:, 0]) * d[:, 0] + (py - a[:, 1]) * d[:, 1]) / (d**2).sum(1), 0.0, 1.0)
    near = np.hypot(px - (a[:, 0] + t * d[:, 0]), py - (a[:, 1] + t * d[:, 1])).min(axis=1) <= tol
    return (crosses.sum(axis=1) % 2 == 1) | near


@dataclass(frozen=True, slots=True)
class Points:
    """Where the conditions are evaluated. ``rule='random'``: ``interior`` draws per region (``per_region`` overrides
    by name), ``boundary`` per 2-D trace, ``interface`` per 2-D interface. ``rule='gauss'``: per region the
    Gauss-Legendre (1-D) or simplex (2-D) rule of ``order`` on ``cells`` cells per side, and the same rule along each
    2-D segment. ``resample``: ``'none'``; ``'redraw'`` -- a Ritz fit redraws its random quadrature every ``every``
    Adam steps; ``'rar'`` -- a collocation fit adds ``add`` worst fresh interior points every ``every`` steps.
    """

    interior: int = 256
    per_region: Mapping[str, int] = field(default_factory=dict)
    boundary: int = 64
    interface: int = 64
    rule: str = 'random'
    order: int = 8
    cells: int = 2
    resample: str = 'none'
    every: int = 0
    add: int = 100

    def __post_init__(self) -> None:
        if self.rule not in RULES:
            refuse(f'a point rule is one of {RULES}, got {self.rule!r}')
        if self.resample not in RESAMPLES:
            refuse(f'a resampling policy is one of {RESAMPLES}, got {self.resample!r}')
        counts = [
            self.interior,
            self.boundary,
            self.interface,
            self.order,
            self.cells,
            self.add,
            *self.per_region.values(),
        ]
        if any(not isinstance(c, int) or c < 1 for c in counts):
            refuse(f'point counts, order and cells are integers >= 1, got {counts}')
        if (self.resample == 'none') != (self.every == 0):
            refuse(f'a resampling policy other than none takes every >= 1 (and none takes 0), got {self.every}')
        if self.resample == 'redraw' and self.rule == 'gauss':
            refuse('a gauss rule is deterministic: redrawing it changes nothing; redraw a random rule')

    def count(self, region: str) -> int:
        return self.per_region.get(region, self.interior)


class _Geometry:
    """The problem's scales and the torch functions the hard ansatz is made of."""

    def __init__(self, problem: FieldProblem) -> None:
        self.problem = problem
        self.length = problem.length
        # the measure-weighted harmonic mean: the series coefficient of the regions, exact for a 1-D stack
        k_ref = sum(r.measure for r in problem.regions) / sum(r.measure / r.coefficient for r in problem.regions)
        self.k_ref = k_ref
        candidates = [abs(t.value) for t in problem.traces if t.kind == 'dirichlet']
        candidates += [abs(r.source) * self.length**2 / k_ref for r in problem.regions]
        candidates += [abs(t.value) * self.length / k_ref for t in problem.traces if t.kind == 'neumann']
        self.scale = max([c for c in candidates if c > 0], default=1.0)

    def distance(self, segment: tuple[tuple[float, ...], ...], x: torch.Tensor) -> torch.Tensor:
        """The approximate distance to *segment* over the length scale, smooth off its ends; ``(n, 1)``."""
        s = torch.as_tensor(np.array(segment), dtype=x.dtype, device=x.device)
        if s.shape[1] == 1:
            return (x - s[0]).abs() / self.length
        a, b = s[0], s[1]
        span = torch.linalg.norm(b - a)
        f = ((x[:, :1] - a[0]) * (b[1] - a[1]) - (x[:, 1:] - a[1]) * (b[0] - a[0])) / span
        center = (a + b) / 2
        t = ((span / 2) ** 2 - ((x - center) ** 2).sum(1, keepdim=True)) / span
        q = (torch.sqrt(t**2 + f**4) - t) / 2
        return torch.sqrt(f**2 + q**2) / self.length

    @staticmethod
    def signed(segment: tuple[tuple[float, ...], ...], x: torch.Tensor, length: float) -> torch.Tensor:
        """The signed distance to *segment*'s line over *length*, smooth everywhere; ``(n, 1)``."""
        s = torch.as_tensor(np.array(segment), dtype=x.dtype, device=x.device)
        if s.shape[1] == 1:
            return (x - s[0]) / length
        a, b = s[0], s[1]
        span = torch.linalg.norm(b - a)
        return ((x[:, :1] - a[0]) * (b[1] - a[1]) - (x[:, 1:] - a[1]) * (b[0] - a[0])) / (span * length)


class _Ansatz:
    """``(x, raw) -> (n, columns)``: soft ``U raw``; hard ``g + d U (N_0 + psi N_r)`` (see the module docstring)."""

    def __init__(self, problem: FieldProblem, ansatz: str, columns: str) -> None:
        self.geometry = _Geometry(problem)
        self.hard = ansatz == 'hard'
        self.columns = len(problem.regions) if columns == 'per_region' else 1
        self.dirichlet = [t for t in problem.traces if t.kind == 'dirichlet']
        # per column: the interfaces of its own region and that region's span -- psi_r vanishes on every interface
        # region r touches, so u_a = u_b = g + d N_0 on each, and is O(1) inside r (a product over ALL interfaces was
        # ~1e-3 across a four-layer stack and stalled the hard collocation fit at p95 1.0)
        self.adjacent = (
            [([s for a, b, s in problem.interfaces if r.name in (a, b)], _span(r)) for r in problem.regions]
            if columns == 'per_region'
            else []
        )
        if not self.hard:
            self.latent = self.columns
        else:
            self.latent = 1 + self.columns if columns == 'per_region' else 1

    def __call__(self, x: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
        u_scale = self.geometry.scale
        if not self.hard:
            return u_scale * raw
        phis = [self.geometry.distance(t.segment, x) for t in self.dirichlet]
        d = torch.ones_like(x[:, :1])
        for phi in phis:
            d = d * phi
        values = {t.value for t in self.dirichlet}
        if len(values) <= 1:
            g = torch.full_like(d, values.pop() if values else 0.0)
        else:
            num, den = torch.zeros_like(d), torch.zeros_like(d)
            for i, t in enumerate(self.dirichlet):
                rest = torch.ones_like(d)
                for j, phi in enumerate(phis):
                    if j != i:
                        rest = rest * phi
                num, den = num + t.value * rest, den + rest
            g = num / den
        shared = raw[:, :1]
        if self.latent == 1:
            return g + d * u_scale * shared
        psi = []
        for segments, span in self.adjacent:
            column = torch.ones_like(d)
            for segment in segments:
                column = column * self.geometry.signed(segment, x, span)
            psi.append(column)
        psi = torch.cat(psi, dim=1)
        return g + d * u_scale * (shared + psi * raw[:, 1:])


def _span(region: Region) -> float:
    v = np.array(region.vertices)
    return float(np.max(v.max(axis=0) - v.min(axis=0)))


def _normal(problem: FieldProblem, segment: np.ndarray, owner: int) -> np.ndarray:
    """The unit normal of *segment* pointing out of region *owner*."""
    if problem.dim == 1:
        lo, hi = problem.regions[owner].vertices
        return np.array([1.0 if abs(segment[0, 0] - hi[0]) < abs(segment[0, 0] - lo[0]) else -1.0])
    d = segment[1] - segment[0]
    n = np.array([d[1], -d[0]]) / np.hypot(*d)
    probe = segment.mean(axis=0) + 1e-6 * problem.length * n
    return -n if _inside(problem.regions[owner], probe[None, :], 0.0)[0] else n


class _Provider:
    """The :class:`~learn_lab.deep.physics.ResidualProvider` of one :class:`FieldProblem` under a trainer's options."""

    def __init__(self, problem: FieldProblem, trainer: FieldTrainer) -> None:
        if not any(t.kind == 'dirichlet' for t in problem.traces):
            refuse(
                'a stationary field problem needs at least one dirichlet trace: without one u is fixed only up '
                'to a constant'
            )
        jumps = [(a, b) for a, b, _ in problem.interfaces if _coefficient(problem, a) != _coefficient(problem, b)]
        if trainer.method == 'collocation' and trainer.columns == 'single' and jumps:
            refuse(
                f'a single smooth column cannot carry the flux jump at the interfaces {jumps}: use '
                "columns='per_region' or method='ritz'"
            )
        self.problem, self.trainer = problem, trainer
        self.form = _Ansatz(problem, trainer.ansatz, trainer.columns)
        self.geometry = self.form.geometry
        self.latent = self.form.latent
        self.outputs = self.form.columns
        self.domain = problem.domain
        self.parameters: dict[str, float] = {}
        self.observables = {'u': self.outputs}
        self.index = {r.name: i for i, r in enumerate(problem.regions)}

    def ansatz(self, x: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
        return self.form(x, raw)

    def column(self, region: int) -> int:
        return region if self.outputs > 1 else 0

    def observe(self, name: str, field: Callable, points: torch.Tensor) -> torch.Tensor:
        return field(points)

    def owns(self, name: str, points: np.ndarray) -> np.ndarray:
        owner = self.problem.locate(points)
        if self.outputs == 1:
            return np.ones((len(points), 1), bool)
        return owner[:, None] == np.arange(self.outputs)[None, :]

    # -- the points --------------------------------------------------------------------------------------------------

    def collocation(self, runtime: Runtime) -> dict[str, torch.Tensor]:
        p, problem = self.trainer.points, self.problem
        rng = np.random.default_rng(runtime.seed)
        out: dict[str, np.ndarray] = {}
        for region in problem.regions:
            x, w = self._interior(region, p, rng)
            out[f'pde:{region.name}'], out[f'weight:{region.name}'] = x, w
        for i, trace in enumerate(problem.traces):
            x, w = self._segment(np.array(trace.segment), p.boundary, p, rng)
            out[f'{trace.kind}:{i}'], out[f'weight:{trace.kind}:{i}'] = x, w
        for a, b, segment in problem.interfaces:
            x, _ = self._segment(np.array(segment), p.interface, p, rng)
            out[f'interface:{a}|{b}'] = x
        return {name: runtime.tensor(array) for name, array in out.items()}

    def _interior(self, region: Region, p: Points, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        v = np.array(region.vertices)
        if p.rule == 'gauss':
            if region.dim == 1:
                return gauss_legendre_box(v[0], v[1], p.order, cells=p.cells)
            return quadrature.simplex_rule(v, p.order, cells=p.cells)
        n = p.count(region.name)
        if region.dim == 1:
            x = v[0, 0] + (v[1, 0] - v[0, 0]) * rng.random((n, 1))
        else:
            triangles = v[ear_clip(v)]
            areas = np.abs(_cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])) / 2
            pick = rng.choice(len(triangles), size=n, p=areas / areas.sum())
            r = rng.random((n, 2))
            flip = r.sum(1) > 1
            r[flip] = 1 - r[flip]
            t = triangles[pick]
            x = t[:, 0] + r[:, :1] * (t[:, 1] - t[:, 0]) + r[:, 1:] * (t[:, 2] - t[:, 0])
        return x, np.full(n, region.measure / n)

    @staticmethod
    def _segment(segment: np.ndarray, n: int, p: Points, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Points along *segment* and their length weights (a 1-D point: itself, weight 1)."""
        if segment.shape[1] == 1:
            return segment.copy(), np.ones(1)
        length = float(np.hypot(*(segment[1] - segment[0])))
        if p.rule == 'gauss':
            t, w = gauss_legendre_box([0.0], [1.0], p.order, cells=p.cells)
            t, w = t[:, 0], w * length
        else:
            t, w = rng.random(n), np.full(n, length / n)
        return segment[0] + t[:, None] * (segment[1] - segment[0]), w

    # -- the physics --------------------------------------------------------------------------------------------------

    def _owned(self, field: Callable, x: torch.Tensor) -> torch.Tensor:
        """The field at *x* in the column of the region each point lies in, ``(n,)``."""
        u = field(x)
        if self.outputs == 1:
            return u[:, 0]
        owner = torch.as_tensor(self.problem.locate(numpy(x)), device=x.device)
        return u.gather(1, owner[:, None])[:, 0]

    def _essential(self, field: Callable, points: Mapping[str, torch.Tensor], scale_down: float) -> dict[str, Term]:
        """The soft Dirichlet and continuity mismatches, scaled by ``U / scale_down``; none under a hard ansatz."""
        if self.trainer.ansatz == 'hard':
            return {}
        u = self.geometry.scale
        terms = {}
        for i, trace in enumerate(self.problem.traces):
            if trace.kind == 'dirichlet':
                terms[f'dirichlet:{i}'] = Term(
                    self._owned(field, points[f'dirichlet:{i}']) - trace.value, u / scale_down
                )
        if self.outputs > 1:
            for a, b, _ in self.problem.interfaces:
                values = field(points[f'interface:{a}|{b}'])
                jump = values[:, self.index[a]] - values[:, self.index[b]]
                terms[f'continuity:{a}|{b}'] = Term(jump, u / scale_down)
        return terms

    def residuals(self, field: Callable, points: Mapping[str, torch.Tensor], parameters: Mapping) -> dict[str, Term]:
        g, problem = self.geometry, self.problem
        terms: dict[str, Term] = {}
        for i, region in enumerate(problem.regions):
            x = points[f'pde:{region.name}']
            u = field(x)[:, self.column(i)]
            flux = region.coefficient * derivative(u, x)
            div = sum(derivative(flux[:, j], x)[:, j] for j in range(problem.dim))
            terms[f'pde:{region.name}'] = Term(
                -div - region.source, min(region.coefficient, g.k_ref) * g.scale / g.length**2
            )
        flux_scale = g.k_ref * g.scale / g.length
        if self.outputs > 1:
            for a, b, segment in problem.interfaces:
                x = points[f'interface:{a}|{b}']
                n = torch.as_tensor(_normal(problem, np.array(segment), self.index[a]), dtype=x.dtype, device=x.device)
                values = field(x)
                jump = 0.0
                for name, sign in ((a, 1.0), (b, -1.0)):
                    k = problem.regions[self.index[name]].coefficient
                    jump = jump + sign * k * (derivative(values[:, self.index[name]], x) * n).sum(1)
                terms[f'flux:{a}|{b}'] = Term(jump, flux_scale)
        for i, trace in enumerate(problem.traces):
            if trace.kind == 'neumann':
                x = points[f'neumann:{i}']
                owner = int(problem.locate(np.array(trace.segment).mean(axis=0, keepdims=True))[0])
                n = torch.as_tensor(_normal(problem, np.array(trace.segment), owner), dtype=x.dtype, device=x.device)
                k = problem.regions[owner].coefficient
                normal = (derivative(field(x)[:, self.column(owner)], x) * n).sum(1)
                terms[f'neumann:{i}'] = Term(k * normal - trace.value, flux_scale)
        terms.update(self._essential(field, points, np.sqrt(self.trainer.penalty)))
        return terms

    def energy(
        self, field: Callable, points: Mapping[str, torch.Tensor], parameters: Mapping
    ) -> dict[str, Energy | Term]:
        g, problem = self.geometry, self.problem
        scale = g.k_ref * g.scale**2 * g.length ** (problem.dim - 2)
        gauss = self.trainer.points.rule == 'gauss'
        parts: dict[str, Energy | Term] = {}

        def integral(density: torch.Tensor, weights: torch.Tensor, measure: float) -> Energy:
            if gauss:
                return Energy(density, scale, weights=weights.detach())
            return Energy(density, scale, measure=measure)

        for i, region in enumerate(problem.regions):
            x = points[f'pde:{region.name}']
            u = field(x)[:, self.column(i)]
            density = 0.5 * region.coefficient * (derivative(u, x) ** 2).sum(1) - region.source * u
            parts[f'energy:{region.name}'] = integral(density, points[f'weight:{region.name}'], region.measure)
        for i, trace in enumerate(problem.traces):
            if trace.kind == 'neumann':
                x, w = points[f'neumann:{i}'], points[f'weight:neumann:{i}']
                density = -trace.value * self._owned(field, x)
                parts[f'neumann:{i}'] = Energy(density, scale, weights=w.detach())  # its rule's own length weights
        parts.update(self._essential(field, points, 1.0))  # the Ritz penalty weighs them
        return parts


def _coefficient(problem: FieldProblem, name: str) -> float:
    return next(r.coefficient for r in problem.regions if r.name == name)


@dataclass(frozen=True, slots=True)
class FieldTrainer:
    """How a :class:`FieldProblem` is fitted: ``method``, ``ansatz`` (``penalty`` weighs a soft one's essential
    conditions), ``columns``, the network's ``hidden`` widths, the :class:`~learn_lab.deep.fit.Schedule`, the
    :class:`Points` and the :class:`~learn_lab.deep.runtime.Runtime` (its seed is the fit's).
    """

    method: str = 'ritz'
    ansatz: str = 'hard'
    penalty: float = 100.0
    columns: str = 'per_region'
    hidden: tuple[int, ...] = (32, 32, 32)
    schedule: Schedule = field(default_factory=lambda: SCHEDULE)
    points: Points = field(default_factory=Points)
    runtime: Runtime = field(default_factory=Runtime)

    def __post_init__(self) -> None:
        object.__setattr__(self, 'hidden', tuple(int(h) for h in self.hidden))
        if self.method not in METHODS:
            refuse(f'a field method is one of {METHODS}, got {self.method!r}')
        if self.ansatz not in ANSATZES:
            refuse(f'a field ansatz is one of {ANSATZES}, got {self.ansatz!r}')
        if self.columns not in COLUMNS:
            refuse(f'field columns are one of {COLUMNS}, got {self.columns!r}')
        if not self.penalty > 0:
            refuse(f'a penalty is a dimensionless weight > 0, got {self.penalty}')
        if self.method == 'collocation' and self.points.resample == 'redraw':
            refuse("a collocation fit refines its points by residual: resample='rar', not 'redraw'")
        if self.method == 'ritz' and self.points.resample == 'rar':
            refuse("a Ritz fit has no residual to refine by: resample='redraw' (a random rule), not 'rar'")

    def provider(self, problem: FieldProblem) -> _Provider:
        """The residual provider *problem* compiles to under these options."""
        return _Provider(problem, self)

    def fit(self, problem: FieldProblem) -> SolvedField:
        provider = self.provider(problem)
        p = self.points
        resample = None
        if p.resample == 'rar':
            resample = Resample(tuple(f'pde:{r.name}' for r in problem.regions), every=p.every, add=p.add)
        ritz = None
        if self.method == 'ritz':
            ritz = Ritz(penalty=self.penalty, every=p.every if p.resample == 'redraw' else 0)
        trainer = PhysicsInformedField(
            hidden=self.hidden, schedule=self.schedule, runtime=self.runtime, resample=resample, ritz=ritz, ansatz=True
        )
        fitted = trainer.fit(provider)
        return SolvedField(
            net=fitted.net,
            runtime=self.runtime,
            problem=problem,
            ansatz=self.ansatz,
            columns=self.columns,
            history=fitted.history,
        )


@dataclass(frozen=True, slots=True, eq=False)
class SolvedField:
    """The fitted field of one :class:`FieldProblem`: the network, and the declaration its ansatz is rebuilt from."""

    net: torch.nn.Module
    runtime: Runtime
    problem: FieldProblem
    ansatz: str
    columns: str
    history: list[float]

    def _field(self) -> FittedField:
        form = _Ansatz(self.problem, self.ansatz, self.columns)
        return FittedField(self.net, self.runtime, self.problem.domain, {}, self.history, {}, [], ansatz=form)

    def predict(self, points: np.ndarray, *, gradient: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """The field at ``(n, dim)`` points, ``(n,)``, from the column of the region each lies in; with *gradient*
        also ``du/dx`` ``(n, dim)``.
        """
        x = self.problem.domain.require(points, 'a field query')
        owner = self.problem.locate(x)
        if (owner < 0).any():
            refuse(f'the field query {x[np.argmax(owner < 0)]} lies in no region of the problem')
        column = owner if self.columns == 'per_region' else np.zeros_like(owner)
        rt, inner = self.runtime, self._field()
        xt = rt.tensor(x, grad=gradient)
        index = torch.as_tensor(column, device=xt.device)[:, None]
        if not gradient:
            with torch.no_grad():
                return numpy(inner.field_at(xt).gather(1, index)[:, 0])
        values = inner.field_at(xt).gather(1, index)[:, 0]
        (grads,) = torch.autograd.grad(values.sum(), xt)
        return numpy(values), numpy(grads)


def fit(
    problem: FieldProblem,
    method: str,
    *,
    ansatz: str = 'hard',
    schedule: Schedule | None = None,
    points: Points | None = None,
    seed: int = 0,
    penalty: float = 100.0,
    columns: str = 'per_region',
    hidden: Sequence[int] = (32, 32, 32),
    runtime: Runtime | None = None,
) -> SolvedField:
    """Fit *problem* by *method* (``'collocation'`` | ``'ritz'``): :class:`FieldTrainer` with these options, its
    runtime seeded with *seed*.
    """
    base = runtime or Runtime()
    trainer = FieldTrainer(
        method=method,
        ansatz=ansatz,
        penalty=penalty,
        columns=columns,
        hidden=tuple(hidden),
        schedule=schedule or SCHEDULE,
        points=points or Points(),
        runtime=Runtime(device=base.device, dtype=base.dtype, seed=seed),
    )
    return trainer.fit(problem)
