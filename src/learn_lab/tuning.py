"""How a setting of a model family scores: an :class:`Objective` to MINIMIZE, for an optimizer to search.

learn-lab states WHAT is tuned -- every family's default :class:`~learn_lab.space.Space`, beside its
constructor in :mod:`learn_lab.registry` -- and how one point of it scores; the search is optimi-lab's.

:func:`objective` fixes the data, the folds and the envelope once, so every call differs only in its
settings. A call builds the family at *fixed* plus the given settings (unnamed ones keep the constructor's
default), takes the *k*-fold out-of-fold predictions of :func:`~learn_lab.validation.cross_validate` and
scores them by one of :data:`~learn_lab.validation.SCORES`: an error score as it stands, ``r2`` negated. A
setting outside the family's space is refused before any fit; a fit that fails numerically (refused, a
singular solve, a non-finite loss) scores ``inf`` and its reason is kept. Every call is recorded in
:attr:`Objective.evaluations`.

A deep family (``[torch]``) takes sample-indexed arrays -- ``x (n, ...)``, ``y (n, ...)`` -- folded along
the first axis, and may take a :class:`~learn_lab.deep.fit.Checkpoint`: each setting checkpoints under its
own subdirectory (named by a digest of the settings, so a rerun resumes whatever order it searches in), each
fold under ``member-<fold>``.

A declared :class:`Fidelity` makes the objective multi-fidelity, for a search that promotes settings through
cheap levels (``objective(settings, level)``): its levels name their costs, cheapest first, the last the full
fidelity, and :meth:`Fidelity.costs` is the mapping such a search takes. What a level scales is one of
:data:`FIDELITY_SCALES` -- ``rows`` fits each fold on the level's fraction of its training rows, the held-out
rows unchanged so scores compare across levels (``cross_validate(rows=...)``); ``steps`` scales a deep
family's Adam step budget (its ``steps`` setting, the :class:`~learn_lab.deep.fit.Schedule`'s ``adam_steps``)
by the level's cost over the last one's. The full level, or no level, is the single-fidelity score exactly.
"""

from __future__ import annotations

import hashlib
import inspect
import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np

from learn_lab.errors import Refused, refuse
from learn_lab.protocol import training_data
from learn_lab.registry import family
from learn_lab.space import Choice, Family, Integer, Real, Space
from learn_lab.validation import SCORES, cross_validate, kfold, score
from learn_lab.validity import BoxEnvelope

__all__ = ['FIDELITY_SCALES', 'Choice', 'Evaluation', 'Fidelity', 'Integer', 'Objective', 'Real', 'Space', 'objective']

#: What a numerically failing fit raises; anything else is a defect and propagates.
_NUMERICAL: tuple[type[Exception], ...] = (Refused, np.linalg.LinAlgError, FloatingPointError, ArithmeticError)


#: What a fidelity level scales: the training rows of every fold, or a deep family's Adam step budget.
FIDELITY_SCALES: tuple[str, ...] = ('rows', 'steps')


@dataclass(frozen=True, slots=True)
class Fidelity:
    """The levels an objective scores at: *levels* maps each name to its cost, cheapest first, the last the full
    fidelity; *scales* (one of :data:`FIDELITY_SCALES`) is what a level scales by its cost over the last one's.

    A ``rows`` cost IS the training-row fraction, so its last cost is 1.0.
    """

    scales: str
    levels: Mapping[str, float]

    def __post_init__(self) -> None:
        if self.scales not in FIDELITY_SCALES:
            refuse(f'a fidelity scales one of {FIDELITY_SCALES}, got {self.scales!r}')
        levels = dict(self.levels)
        if not levels:
            refuse('a fidelity names at least one level')
        costs = list(levels.values())
        for name, cost in levels.items():
            if not isinstance(name, str) or isinstance(cost, bool) or not isinstance(cost, (int, float)):
                refuse(f'a fidelity level is a name and a numeric cost, got {name!r}: {cost!r}')
            if not 0 < cost < math.inf:
                refuse(f'a fidelity cost is finite and > 0, got {name!r}: {cost}')
        if any(b <= a for a, b in itertools.pairwise(costs)):
            refuse(f'fidelity levels run cheapest first with strictly increasing cost, got {levels}')
        if self.scales == 'rows' and costs[-1] != 1.0:
            refuse(
                f'a rows fidelity cost is the training-row fraction, so the last (full) level costs 1.0, got {levels}'
            )
        object.__setattr__(self, 'levels', MappingProxyType({n: float(c) for n, c in levels.items()}))

    @property
    def full(self) -> str:
        """The last level's name: the full fidelity."""
        return next(reversed(self.levels))

    def costs(self) -> Mapping[str, float]:
        """Each level's cost, cheapest first: what a multi-fidelity search takes as its levels."""
        return self.levels

    def fraction(self, level: str) -> float:
        """The share of the full fidelity *level* runs at: its cost over the last level's."""
        if level not in self.levels:
            refuse(f'a fidelity level is one of {list(self.levels)}, got {level!r}')
        return self.levels[level] / self.levels[self.full]


def scaled_steps(steps: int, fraction: float) -> int:
    """A step budget of *steps* at *fraction* of the full fidelity: rounded, at least one step."""
    return steps if fraction == 1.0 else max(1, round(steps * fraction))


@dataclass(frozen=True, slots=True)
class Evaluation:
    """One call: its *settings*, the *level* it ran at (None: full), the *value* returned, and why the fit
    failed when it is ``inf``.
    """

    settings: Mapping[str, object]
    value: float
    failure: str | None = None
    level: str | None = None


class Objective:
    """``objective(settings) -> float`` to minimize, for family *name* on fixed data and folds."""

    def __init__(
        self,
        name: str,
        row: Family,
        data: tuple[np.ndarray, np.ndarray, BoxEnvelope, tuple[tuple[int, ...], tuple[int, ...]]],
        *,
        metric: str,
        k: int,
        seed: int | None,
        fixed: Mapping[str, object],
        checkpoint: object | None,
        fidelity: Fidelity | None = None,
        groups: object | None = None,
    ) -> None:
        self.name, self.metric, self.k, self.seed, self.fidelity = name, metric, k, seed, fidelity
        self.fixed = MappingProxyType(dict(fixed))
        self._row, self._data, self._checkpoint = row, data, checkpoint
        self._evaluations: list[Evaluation] = []
        self._groups = None if groups is None else np.array(groups, dtype=object, copy=True)
        if self._groups is not None:
            kfold(len(data[0]), k, seed=seed, groups=self._groups)

    @property
    def space(self) -> Space:
        """The settings this objective tunes: the family's declared space."""
        return self._row.space

    @property
    def evaluations(self) -> tuple[Evaluation, ...]:
        """Every call evaluated so far, in order."""
        return tuple(self._evaluations)

    def build(self, settings: Mapping[str, object], level: str | None = None) -> object:
        """The declaration a call with *settings* at *level* fits (refused outside the space)."""
        problems = self.space.problems(settings)
        if problems:
            refuse(f'{self.name} is tuned within its declared space: ' + '; '.join(problems))
        fraction = self._fraction(level)
        if not self._row.shaped:
            return self._row.build(**self.fixed, **settings)
        declared = {**self.fixed, **settings}
        if self.fidelity is not None and self.fidelity.scales == 'steps' and fraction < 1.0:
            declared['steps'] = scaled_steps(declared.get('steps', _default_steps(self._row)), fraction)
        checkpoint = self._checkpoint
        if checkpoint is not None:
            keyed = settings if fraction == 1.0 else {**settings, 'steps': declared['steps'], 'level': level}
            digest = hashlib.sha256(repr(sorted(keyed.items())).encode()).hexdigest()[:16]
            checkpoint = replace(checkpoint, directory=checkpoint.directory / digest)
        return self._row.build(shapes=self._data[3], checkpoint=checkpoint, **declared)

    def _fraction(self, level: str | None) -> float:
        if level is None:
            return 1.0
        if self.fidelity is None:
            refuse(
                f'{self.name} scores at one fidelity; declare objective(fidelity=Fidelity(...)) to call it at {level!r}'
            )
        return self.fidelity.fraction(level)

    def __call__(self, settings: Mapping[str, object], level: str | None = None) -> float:
        settings = dict(settings)
        declaration = self.build(settings, level)
        fraction = self._fraction(level)
        rows = fraction if self.fidelity is not None and self.fidelity.scales == 'rows' else 1.0
        x, y, envelope, _ = self._data
        failure = None
        try:
            with np.errstate(all='raise'):
                predicted = cross_validate(
                    declaration, x, y, k=self.k, seed=self.seed, domain=envelope, rows=rows, groups=self._groups
                ).mean
            value = score(self.metric, y, predicted)
            value = -value if self.metric == 'r2' else value
            if not math.isfinite(value):
                failure, value = f'the {self.metric} is {value}', math.inf
        except _NUMERICAL as exc:
            failure, value = f'{type(exc).__name__}: {exc}', math.inf
        self._evaluations.append(Evaluation(MappingProxyType(settings), value, failure, level))
        return value


def _default_steps(row: Family) -> int:
    """The step budget *row*'s constructor takes when ``steps`` is neither tuned nor fixed."""
    return inspect.signature(row.build).parameters['steps'].default


def objective(
    name: str,
    x: object,
    y: object,
    *,
    metric: str = 'r2',
    k: int = 5,
    seed: int | None = None,
    domain: BoxEnvelope | None = None,
    fixed: Mapping[str, object] | None = None,
    checkpoint: object | None = None,
    fidelity: Fidelity | None = None,
    groups: object | None = None,
) -> Objective:
    """The :class:`Objective` of family *name* on ``(x, y)``: *k* folds split by *seed*, scored by *metric*,
    at the levels of *fidelity* when one is declared.

    With *groups*, all observations sharing an identifier stay in the same fold for every candidate.
    The objective takes a snapshot of the identifiers and refuses an invalid partition before searching.
    """
    if metric not in SCORES:
        refuse(f'a score is one of {list(SCORES)}, got {metric!r}')
    row = family(name)
    fixed = dict(fixed or {})
    tuned = sorted(set(fixed) & set(row.space))
    if tuned:
        refuse(f'{tuned} are tuned settings of {name}; a fixed setting is held, not tuned')
    if checkpoint is not None and not row.shaped:
        refuse(f'{name} is not a deep family; only a deep fit takes a checkpoint')
    if fidelity is not None and not isinstance(fidelity, Fidelity):
        refuse(f'a fidelity is a Fidelity, got {type(fidelity).__name__}')
    if fidelity is not None and fidelity.scales == 'steps':
        parameter = inspect.signature(row.build).parameters.get('steps') if row.shaped else None
        if parameter is None:
            refuse(f'{name} has no training-step budget to scale; a steps fidelity takes a deep family, use rows')
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim == 0 or y.ndim == 0:
        refuse(f'an objective takes one sample per row of x and y, got {x.shape} and {y.shape}')
    shapes = (x.shape[1:], y.shape[1:])
    if row.shaped:
        x, y = x.reshape(len(x), -1), y.reshape(len(y), -1)
    x, y, envelope = training_data(x, y, domain)
    return Objective(
        name,
        row,
        (x, y, envelope, shapes),
        metric=metric,
        k=k,
        seed=seed,
        fixed=fixed,
        checkpoint=checkpoint,
        fidelity=fidelity,
        groups=groups,
    )
