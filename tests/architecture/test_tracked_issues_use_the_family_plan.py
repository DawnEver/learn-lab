"""Tracked issues use the installed forge's plan and verified-close gates."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from dev_lab.dev.forgework import Issue
from dev_lab.dev.issuetracked import TRACKED, TrackedRefused, close, tracking
from dev_lab.dev.lanepolicy import load_policy
from lab_commons.launch import run

_ROOT = Path(__file__).resolve().parents[2]

_PLAN = (
    'Goal: reproduce a held-out trajectory',
    'Rulings: use the declared split',
    'Decisions: retain the recorded cases',
    'Acceptance: run the independent witness',
    'Owner: numerics',
)


@dataclass
class _IssueReader:
    body: str
    calls: list[tuple[str, int, str]] = field(default_factory=list)

    def issue_view(self, number: int, /) -> Issue:
        return Issue(number, 'Verification plan', 'open', self.body, '', '', (TRACKED,))

    def issue_comment(self, number: int, body: str, /) -> None:
        self.calls.append(('comment', number, body))

    def issue_close(self, number: int, /) -> Issue:
        self.calls.append(('close', number, ''))
        return Issue(number, 'Verification plan', 'closed', self.body, '', '', (TRACKED,))


def test_a_complete_plan_with_a_single_owner_can_be_tracked() -> None:
    tracking(_IssueReader('\n'.join(_PLAN)), 1)


@pytest.mark.parametrize('missing', _PLAN)
def test_tracking_refuses_a_plan_without_a_required_field(missing: str) -> None:
    body = '\n'.join(row for row in _PLAN if row != missing)
    with pytest.raises(TrackedRefused, match=rf'it lacks {missing.partition(":")[0]}'):
        tracking(_IssueReader(body), 1)


def test_tracking_refuses_to_split_ownership() -> None:
    body = '\n'.join((*_PLAN, 'Owner: another-seat'))
    with pytest.raises(TrackedRefused, match=rf'{TRACKED}.*not exactly one'):
        tracking(_IssueReader(body), 1)


def test_tracked_issue_closes_only_with_evidence_on_origin_integration() -> None:
    integration = load_policy(_ROOT).integration
    git = shutil.which('git')
    assert git is not None
    sha = run(
        [git, 'rev-parse', '--verify', f'refs/remotes/origin/{integration}'],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    ).stdout.strip()
    client = _IssueReader('\n'.join(_PLAN))
    line = f'Verified: {sha} on origin/{integration}; acceptance: independent witness passed'
    with pytest.raises(TrackedRefused, match='carries no verification line'):
        close(client, _ROOT, 1, None, integration)
    with pytest.raises(TrackedRefused, match='is not on origin'):
        close(client, _ROOT, 1, line.replace(sha, '0' * 40), integration)
    assert client.calls == []
    assert close(client, _ROOT, 1, line, integration).state == 'closed'
    assert client.calls == [('comment', 1, line), ('close', 1, '')]
