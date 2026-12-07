"""D57 -- cross-validation, regression scores and predictive calibration.

* :func:`folds` -- k test folds partitioning ``0..n-1``: contiguous (the first ``n % k`` one point
  larger) without a seed, a seeded permutation of the same sizes with one.
* :func:`kfold` -- the ``(train, test)`` splits over rows or whole declared groups; :func:`region` -- the split
  holding out exactly the rows inside a declared box of the input domain (a design region the fit never sees).
* :func:`split_scores` -- per split, the model fitted on its train rows and scored on its test rows (held out)
  and on its train rows (in sample): an overfit model shows the gap.
* :func:`cross_validate` -- every point predicted by the model fitted on the other folds.
* :func:`score` -- one of :data:`SCORES` against the MEASURED values (first argument), averaged
  uniformly over the output columns: ``r2``, ``mse``, ``rmse`` (the column RMSEs averaged),
  ``mae``, ``median_absolute_error``.
* :func:`calibration` -- how far a predicted Gaussian ``N(mean, variance)`` is borne out: the
  observed coverage of each central interval, the variance of the standardized residuals (1 when
  calibrated, above when over-confident) and the mean negative log predictive density.
* :func:`scored_fit` -- a model fitted on all rows beside every one of :data:`SCORES` of its
  out-of-fold predictions; :func:`box_predictions` -- such a fit's predictions at uniform points of
  the rows' bounding box, and its ``r2``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral
from typing import Final

import numpy as np
from scipy.special import ndtri

from learn_lab.errors import refuse, require_finite
from learn_lab.protocol import Fitted, Prediction, Surrogate, _observation_pair, training_data
from learn_lab.validity import BoxEnvelope

__all__ = [
    'COVERAGE_LEVELS',
    'SCORES',
    'Calibration',
    'FoldScore',
    'ScoredFit',
    'box_predictions',
    'calibration',
    'cross_validate',
    'folds',
    'kfold',
    'region',
    'score',
    'scored_fit',
    'split_scores',
]

#: ``(train, test)`` row indices.
Split = tuple[np.ndarray, np.ndarray]


def _r2(measured: np.ndarray, predicted: np.ndarray) -> float:
    varying = np.any(measured != measured[:1], axis=0)
    per = np.all(measured == predicted, axis=0).astype(float)
    if varying.any():
        m, p = measured[:, varying], predicted[:, varying]
        # A shared power of two per output cancels from the ratio without rounding the input significands.
        _, exponents = np.frexp(np.maximum(np.abs(m).max(axis=0), np.abs(p).max(axis=0)))
        with np.errstate(under='ignore', divide='raise'):
            m, p = np.ldexp(m, -exponents), np.ldexp(p, -exponents)
            residual = np.sum((m - p) ** 2, axis=0)
            spread = np.sum((m - m.mean(axis=0)) ** 2, axis=0)
            per[varying] = 1 - residual / spread
    return float(np.sum(per / per.size))


_SCORERS: Final[dict[str, Callable[[np.ndarray, np.ndarray], float]]] = {
    'r2': _r2,
    'mse': lambda m, p: float(np.mean((m - p) ** 2)),
    'rmse': lambda m, p: float(np.mean(np.sqrt(np.mean((m - p) ** 2, axis=0)))),
    'mae': lambda m, p: float(np.mean(np.abs(m - p))),
    'median_absolute_error': lambda m, p: float(np.mean(np.median(np.abs(m - p), axis=0))),
}

#: The declared scores.
SCORES: Final = tuple(_SCORERS)

#: The central-interval levels :func:`calibration` reports.
COVERAGE_LEVELS: Final = (0.5, 0.9, 0.95)


def _matrix(values: object) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return array[:, None] if array.ndim == 1 else array


def score(metric: str, measured: object, predicted: object) -> float:
    """*metric* of *predicted* against *measured* (in that order), averaged over the output columns."""
    if metric not in _SCORERS:
        refuse(f'a score is one of {list(SCORES)}, got {metric!r}')
    m, p = _observation_pair(measured, predicted)
    door = f'{metric} is outside the supported numeric range; rescale measured and predicted values together'
    try:
        with np.errstate(over='raise', invalid='raise'):
            value = _SCORERS[metric](m, p)
    except FloatingPointError:
        refuse(door)
    if not np.isfinite(value):
        refuse(door)
    return value


def folds(n: int, k: int, *, seed: int | None = None) -> tuple[np.ndarray, ...]:
    """*k* test folds partitioning ``0..n-1`` (contiguous without *seed*; a seeded permutation with one)."""
    return _folds(n, k, seed=seed, grouped=False)


def _folds(n: int, k: int, *, seed: int | None, grouped: bool) -> tuple[np.ndarray, ...]:
    if isinstance(k, bool) or not isinstance(k, Integral):
        refuse(f'cross-validation fold count must be an integer, got {k!r}')
    k = int(k)
    if not 2 <= k <= n:
        if grouped:
            refuse(f'grouped validation cannot make {k} folds from {n} distinct groups; choose 2 to that count')
        refuse(f'cross-validation needs 2 <= k <= n folds, got k={k} for n={n}')
    order = np.arange(n) if seed is None else np.random.default_rng(seed).permutation(n)
    sizes = np.full(k, n // k)
    sizes[: n % k] += 1
    edges = np.concatenate([[0], np.cumsum(sizes)])
    return tuple(order[edges[i] : edges[i + 1]] for i in range(k))


def kfold(n: int, k: int, *, seed: int | None = None, groups: object | None = None) -> tuple[Split, ...]:
    """Partition ``0..n-1`` into ``(train, test)`` splits, keeping all rows of each group together.

    Without *groups*, split rows as in :func:`folds`. Otherwise supply one nonempty string or one
    integer identifier per row, all of the same type category. Folds balance the count of distinct
    groups, not their row sizes. The seed permutes the sorted group identifiers, not the snapshots.
    """
    return _kfold(n, k, seed=seed, groups=groups)


def _kfold(n: int, k: int | None, *, seed: int | None, groups: object | None) -> tuple[Split, ...]:
    """Build splits, defaulting a scored fit to at most five independent folds."""
    if groups is None:
        tests = folds(n, min(5, n) if k is None else k, seed=seed)
    else:
        labels = np.asarray(groups, dtype=object)
        if labels.shape != (n,):
            refuse(f'grouped validation needs one group identifier per row ({n}), got {labels.shape}')
        strings = integers = False
        for label in labels:
            if isinstance(label, str):
                if not label.strip():
                    refuse('group identifiers must be nonempty strings')
                strings = True
            elif isinstance(label, (int, np.integer)) and not isinstance(label, (bool, np.bool_)):
                integers = True
            else:
                refuse('group identifiers must be strings or integers')
        if strings and integers:
            refuse('group identifiers must be all strings or all integers, not a mixture')
        unique, inverse = np.unique(labels, return_inverse=True)
        if k is None:
            k = min(5, len(unique))
        tests = tuple(np.flatnonzero(np.isin(inverse, ids)) for ids in _folds(len(unique), k, seed=seed, grouped=True))
    everything = np.arange(n)
    return tuple((np.setdiff1d(everything, test), test) for test in tests)


def region(x: object, lower: object, upper: object) -> Split:
    """Hold out the closed box ``[lower, upper]``; broadcast scalar bounds and permit unbounded axes."""
    x = _matrix(x)
    lo = _region_bound(lower, x.shape[1:], 'lower')
    hi = _region_bound(upper, x.shape[1:], 'upper')
    if np.any(lo > hi):
        refuse(f'a held-out region runs lower <= upper per input, got {lo} .. {hi}')
    inside = np.all((x >= lo) & (x <= hi), axis=1)
    if inside.all() or not inside.any():
        refuse(f'a held-out region must hold some rows and leave some: it holds {int(inside.sum())} of {len(x)}')
    return np.flatnonzero(~inside), np.flatnonzero(inside)


def _region_bound(value: object, shape: tuple[int, ...], name: str) -> np.ndarray:
    door = 'provide a scalar or one bound per input, without NaN'
    try:
        bound = np.broadcast_to(np.asarray(value, float), shape)
    except TypeError, ValueError, OverflowError:
        refuse(f'held-out region {name} bound cannot match the input axes; {door}')
    if np.isnan(bound).any():
        refuse(f'held-out region {name} bound contains NaN; {door}')
    return bound


@dataclass(frozen=True, slots=True)
class FoldScore:
    """One split: its rows, the score on its held-out rows and on the rows it was fitted on."""

    train: np.ndarray
    test: np.ndarray
    held_out: float
    in_sample: float


def _split_indices(rows: np.ndarray, count: int, where: str) -> np.ndarray:
    indices = np.asarray(rows)
    if indices.ndim != 1 or not indices.size or not np.issubdtype(indices.dtype, np.integer):
        refuse(f'{where} needs a nonempty one-dimensional array of integer row indices')
    if np.any(indices < 0) or np.any(indices >= count):
        refuse(f'{where} contains a row outside 0..{count - 1}')
    if np.unique(indices).size != indices.size:
        refuse(f'{where} repeats a row; each row must occur at most once')
    return indices


def split_scores(
    surrogate: Surrogate,
    x: object,
    y: object,
    splits: tuple[Split, ...] | list[Split],
    *,
    metric: str = 'rmse',
    domain: BoxEnvelope | None = None,
) -> tuple[FoldScore, ...]:
    """Per split, *surrogate* fitted on its train rows and scored by *metric* held out and in sample.

    Every split is fitted in ONE envelope -- *domain*, else the box all rows span -- so a held-out region at the
    edge of the data is scored, never refused as out of its fold's domain.
    """
    if metric not in _SCORERS:
        refuse(f'a score is one of {list(SCORES)}, got {metric!r}')
    x, y, envelope = training_data(x, y, domain)
    checked = []
    for index, (train, test) in enumerate(splits, start=1):
        train = _split_indices(train, len(x), f'split {index} training set')
        test = _split_indices(test, len(x), f'split {index} held-out set')
        if np.intersect1d(train, test).size:
            refuse(f'split {index} needs disjoint training and held-out row sets')
        checked.append((train, test))
    scores = []
    for train, test in checked:
        fitted = surrogate.fit(x[train], y[train], domain=envelope)
        held_out = score(metric, y[test], fitted.predict(x[test]).mean)
        in_sample = score(metric, y[train], fitted.predict(x[train]).mean)
        scores.append(FoldScore(train, test, held_out, in_sample))
    return tuple(scores)


def cross_validate(
    surrogate: Surrogate,
    x: object,
    y: object,
    *,
    k: int = 5,
    seed: int | None = None,
    domain: BoxEnvelope | None = None,
    rows: float = 1.0,
    groups: object | None = None,
) -> Prediction:
    """Each point's prediction by *surrogate* fitted on the other folds (with the variance when it gives one).

    Every fold is fitted in ONE envelope -- *domain*, else the box all rows span -- so a held-out row is
    never out of its fold's domain merely because it was the extreme one. With *groups*, every prediction
    is from a fit that saw no row of its group (see :func:`kfold`).

    *rows* in ``(0, 1]`` fits each fold on that fraction of its training rows (at least one), the held-out
    rows unchanged so scores at different fractions compare: the first ``ceil(rows n)`` of one permutation
    per fold drawn by *seed*, so a smaller fraction's rows are a subset of a larger one's.
    """
    if isinstance(rows, bool) or not (isinstance(rows, (int, float)) and 0 < rows <= 1):
        refuse(f'a training-row fraction is in (0, 1], got {rows!r}')
    x, y, envelope = training_data(x, y, domain)
    splits = kfold(len(x), k, seed=seed, groups=groups)
    return _fold_predictions(surrogate, x, y, envelope, splits, rows=rows, seed=seed)


def _fold_predictions(
    surrogate: Surrogate,
    x: np.ndarray,
    y: np.ndarray,
    envelope: BoxEnvelope,
    splits: tuple[Split, ...],
    *,
    rows: float = 1.0,
    seed: int | None = None,
) -> Prediction:
    """Predict each test row in its original position, with variance when offered; *rows* as in :func:`cross_validate`."""
    want = 'variance' in surrogate.gives
    mean = np.empty_like(y)
    var = np.empty_like(y) if want else None
    for fold, (train, test) in enumerate(splits):
        if rows < 1:
            order = np.random.default_rng(None if seed is None else (seed, fold)).permutation(train)
            train = np.sort(order[: max(1, math.ceil(rows * len(train)))])
        p = surrogate.fit(x[train], y[train], domain=envelope).predict(x[test], variance=want)
        mean[test] = p.mean
        if want:
            var[test] = p.variance
    return Prediction(mean, var)


@dataclass(frozen=True, slots=True)
class Calibration:
    """Observed coverage per nominal central level, standardized-residual variance, mean NLPD."""

    coverage: dict[float, float]
    standardized_variance: float
    negative_log_density: float


def calibration(measured: object, prediction: Prediction) -> Calibration:
    """How well *prediction*'s ``N(mean, variance)`` describes *measured* (see the module docstring)."""
    if prediction.variance is None:
        refuse('calibration reads a predicted variance; this prediction carries none')
    m, mean = _observation_pair(measured, prediction.mean)
    variance = require_finite(prediction.variance, 'predicted variance')
    if np.any(variance <= 0):
        refuse('calibration needs a variance > 0 at every point')
    try:
        with np.errstate(over='raise', invalid='raise'):
            z = (m - mean) / np.sqrt(variance)
            squared = z**2
            standardized_variance = float(np.mean(squared))
            # Sum the logarithms: 2*pi*variance can overflow before the logarithm.
            density = 0.5 * (np.log(2 * np.pi) + np.log(variance)) + 0.5 * squared
            negative_log_density = float(np.mean(density))
    except FloatingPointError:
        refuse('calibration is outside the supported numeric range; check the residual and variance scale')
    coverage = {level: float(np.mean(np.abs(z) <= ndtri(0.5 + level / 2))) for level in COVERAGE_LEVELS}
    return Calibration(coverage, standardized_variance, negative_log_density)


@dataclass(frozen=True, slots=True)
class ScoredFit:
    """A model fitted on every row, and each of :data:`SCORES` of its out-of-fold predictions."""

    scores: dict[str, float]
    fitted: Fitted


def scored_fit(
    surrogate: Surrogate,
    x: object,
    y: object,
    *,
    seed: int = 3,
    domain: BoxEnvelope | None = None,
    groups: object | None = None,
) -> ScoredFit:
    """Fit on all rows in *domain*, with scores from at most five seeded folds of rows or whole groups."""
    x, y, envelope = training_data(x, y, domain)
    splits = _kfold(len(x), None, seed=seed, groups=groups)
    predicted = _fold_predictions(surrogate, x, y, envelope, splits).mean
    return ScoredFit({metric: score(metric, y, predicted) for metric in SCORES}, surrogate.fit(x, y, domain=envelope))


def box_predictions(
    surrogate: Surrogate, x: object, y: object, *, samples: int, seed: int, groups: object | None = None
) -> tuple[np.ndarray, float]:
    """Predicted means at *samples* uniform points of the rows' box (``default_rng(seed).uniform``), and the
    fit's cross-validated ``r2`` (holding out whole groups when *groups* is supplied).
    """
    fit = scored_fit(surrogate, x, y, groups=groups)
    x = np.asarray(x, dtype=float)
    sample = np.random.default_rng(seed).uniform(x.min(axis=0), x.max(axis=0), (samples, x.shape[1]))
    return fit.fitted.predict(sample).mean, float(fit.scores['r2'])
