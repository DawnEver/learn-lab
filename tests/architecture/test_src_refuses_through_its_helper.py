"""A refusal goes through ``learn_lab.errors.refuse`` and randomness through an explicit seed (toolchain D158, P4).

(a) No module under ``src/learn_lab`` raises a bare ``ValueError``/``TypeError`` or uses ``assert``: a refusal is a
``Refused`` naming what the model can answer, and ``assert`` vanishes under ``python -O``. A site that must is
named in :data:`_RAISE_ALLOWED` with its reason.
(b) No ``seed`` parameter or field defaults to ``None`` where ``None`` draws OS entropy: an unseeded run is not
evidence. A ``seed=None`` default is allowed only where ``None`` selects a DETERMINISTIC path (contiguous
folds), named in :data:`_NONE_SEED_ALLOWED`; ``default_rng()`` with no argument is refused everywhere.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Final

_PACKAGE: Final = Path(__file__).resolve().parents[2] / 'src' / 'learn_lab'

#: ``module:kind@line`` sites allowed to raise bare or assert; none today.
_RAISE_ALLOWED: Final[frozenset[str]] = frozenset()

#: ``module:function`` whose ``seed=None`` means contiguous (unshuffled) folds, never an entropy draw.
_NONE_SEED_ALLOWED: Final = frozenset({
    'validation.py:folds',
    'validation.py:kfold',
    'validation.py:cross_validate',
    'validation.py:_fold_predictions',
    'tuning.py:objective',
    'models/response/ensemble.py:Ensemble',  # handed to cross_validate: the same contiguous folds
})  # fmt: skip


def raw_raises(source: str) -> set[str]:
    """``raise X`` / ``assert`` sites (``X`` in ValueError, TypeError) of *source*, as ``kind@line``."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assert):
            found.add(f'assert@{node.lineno}')
        elif isinstance(node, ast.Raise) and node.exc is not None:
            target = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            if isinstance(target, ast.Name) and target.id in {'ValueError', 'TypeError'}:
                found.add(f'{target.id}@{node.lineno}')
    return found


def _none_default(default: ast.expr | None) -> bool:
    return isinstance(default, ast.Constant) and default.value is None


def none_seeds(source: str) -> set[str]:
    """The functions/classes of *source* with a ``seed`` defaulting to ``None``, and bare ``default_rng()`` calls."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            a = node.args
            positional = [*a.posonlyargs, *a.args]
            pairs = list(zip(positional[len(positional) - len(a.defaults) :], a.defaults, strict=True))
            pairs += [(k, d) for k, d in zip(a.kwonlyargs, a.kw_defaults, strict=True) if d is not None]
            if any(arg.arg == 'seed' and _none_default(d) for arg, d in pairs):
                found.add(node.name)
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if (
                    isinstance(item, ast.AnnAssign)
                    and isinstance(item.target, ast.Name)
                    and item.target.id == 'seed'
                    and _none_default(item.value)
                ):
                    found.add(node.name)
        elif isinstance(node, ast.Call) and not node.args and not node.keywords:
            func = node.func
            if (isinstance(func, ast.Attribute) and func.attr == 'default_rng') or (
                isinstance(func, ast.Name) and func.id == 'default_rng'
            ):
                found.add(f'default_rng()@{node.lineno}')
    return found


def _modules() -> list[Path]:
    files = sorted(_PACKAGE.rglob('*.py'))
    assert len(files) >= 20, f'the scan reached only {len(files)} modules'
    return files


def test_the_scans_see_planted_offenses() -> None:
    planted = 'def f(x):\n    assert x\n    raise ValueError("no")\n\ndef g():\n    raise TypeError\n'
    assert raw_raises(planted) == {'assert@2', 'ValueError@3', 'TypeError@6'}
    assert raw_raises('from learn_lab.errors import refuse\nrefuse("named")\nraise KeyError(1)\n') == set()
    seeds = (
        'class C:\n    seed: int | None = None\n\ndef f(*, seed=None): ...\n\ndef g(seed=0): ...\nrng.default_rng()\n'
    )
    assert none_seeds(seeds) == {'C', 'f', 'default_rng()@7'}


def test_no_module_raises_a_bare_value_or_type_error_or_asserts() -> None:
    found = {
        f'{path.relative_to(_PACKAGE).as_posix()}:{site}'
        for path in _modules()
        for site in raw_raises(path.read_text(encoding='utf-8'))
    }
    assert found - _RAISE_ALLOWED == set(), f'refuse through learn_lab.errors.refuse instead: {sorted(found)}'


def test_no_seed_defaults_to_os_entropy() -> None:
    found = {
        f'{path.relative_to(_PACKAGE).as_posix()}:{site}'
        for path in _modules()
        for site in none_seeds(path.read_text(encoding='utf-8'))
    }
    assert found - _NONE_SEED_ALLOWED == set(), f'give these a seed default (an int), not None: {sorted(found)}'
    assert not _NONE_SEED_ALLOWED - found, f'drop the stale allow-list rows: {sorted(_NONE_SEED_ALLOWED - found)}'
