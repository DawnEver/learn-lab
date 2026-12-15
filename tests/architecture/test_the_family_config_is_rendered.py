"""Every family config artifact is the live base plus learn-lab's declared delta -- a hand edit reds."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest
from dev_lab.dev.famtests import configrender, famfiles
from tests.architecture._famconfig import DELTAS, REPO

_ROOT: Final = Path(__file__).resolve().parents[2]
_HINT: Final = 're-render: <venv python> -m dev_lab.dev.famfiles --deltas tests/architecture/_famconfig.py'

#: The project-level files whose content is learn-lab's own, each with its reason.
_OWNED_HERE: Final[dict[str, str]] = {
    'Cargo.toml': 'the Rust workspace for pure-Rust surrogate and ONNX operator inference',
    'Cargo.lock': 'the Rust resolution, committed for reproducible operator builds',
}


def test_every_family_base_is_declared() -> None:
    configrender.assert_every_base_is_accounted_for(deltas=DELTAS, repo=REPO)


@pytest.mark.parametrize('artifact', sorted(DELTAS))
def test_the_artifact_on_disk_is_the_base_plus_our_delta(artifact: str) -> None:
    configrender.assert_artifact_is_rendered(
        root=_ROOT, artifact=artifact, deltas=DELTAS, repo=REPO, rerender_hint=_HINT
    )


@pytest.mark.parametrize('artifact', sorted(DELTAS))
def test_our_delta_is_not_a_fork(artifact: str) -> None:
    configrender.assert_delta_is_not_a_fork(artifact=artifact, deltas=DELTAS, repo=REPO)


def test_every_project_file_has_one_source() -> None:
    famfiles.assert_every_project_file_is_accounted_for(root=_ROOT, owned_here=_OWNED_HERE)
