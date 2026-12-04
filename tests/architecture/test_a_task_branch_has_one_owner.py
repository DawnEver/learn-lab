"""The pinned task door refuses a second owner before opening another PR."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from dev_lab.dev import taskclaim
from lab_commons.launch import run


def _git(root: Path, *args: str) -> str:
    git = shutil.which('git')
    assert git is not None
    return run([git, *args], cwd=root, capture_output=True, text=True, check=True, timeout=30).stdout.strip()


def test_a_second_session_cannot_claim_an_existing_task_branch(tmp_path: Path) -> None:
    origin = tmp_path / 'origin.git'
    checkout = tmp_path / 'checkout'
    base = 'integrate/main'
    branch = 'pr/replay/held-out'
    _git(tmp_path, 'init', '--bare', str(origin))
    _git(tmp_path, 'init', '-b', base, str(checkout))
    _git(checkout, 'config', 'user.name', 'Fixture')
    _git(checkout, 'config', 'user.email', 'fixture@example.test')
    _git(checkout, 'remote', 'add', 'origin', str(origin))
    _git(checkout, 'commit', '--allow-empty', '-m', 'Fixture claim', '-m', 'Lab-Session: codex:fixture-owner')
    _git(checkout, 'push', 'origin', f'HEAD:refs/heads/{branch}')
    original = _git(origin, 'rev-parse', branch)

    def unexpected_opener(head: str, base: str, title: str) -> str:
        pytest.fail(f'refused claim invoked the draft opener: {head} -> {base}: {title}')

    with pytest.raises(taskclaim.TaskRefused, match=r'held by codex:fixture-owner since'):
        taskclaim.start(checkout, 'replay', 'held-out', base=base, opener=unexpected_opener)

    assert _git(origin, 'rev-parse', branch) == original
