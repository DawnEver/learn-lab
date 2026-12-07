"""The registry blames a missing deep family on the torch extra only when torch itself is missing."""

import importlib

import pytest

from learn_lab import registry
from learn_lab.errors import Refused


def _failing_import(missing: str):
    real = importlib.import_module

    def fake(name, *args, **kwargs):
        if name == registry._DEEP:
            msg = f'No module named {missing!r}'
            raise ModuleNotFoundError(msg, name=missing)
        return real(name, *args, **kwargs)

    return fake


@pytest.mark.parametrize('missing', ['torch', 'torch.nn'])
def test_a_missing_torch_is_refused_naming_the_torch_extra(monkeypatch, missing):
    monkeypatch.setattr(registry.importlib, 'import_module', _failing_import(missing))
    with pytest.raises(Refused, match='torch extra'):
        registry.family('no_such_family')


def test_another_missing_module_is_not_blamed_on_torch(monkeypatch):
    monkeypatch.setattr(registry.importlib, 'import_module', _failing_import('some_other_dependency'))
    with pytest.raises(ModuleNotFoundError, match='some_other_dependency'):
        registry.family('no_such_family')
