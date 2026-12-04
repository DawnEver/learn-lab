"""Tracked issues use the installed forge's plan gate, not a parallel project parser."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from dev_lab.dev.forgework import Issue
from dev_lab.dev.issuetracked import TRACKED, TrackedRefused, tracking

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

    def issue_view(self, number: int, /) -> Issue:
        return Issue(number, 'Verification plan', 'open', self.body, '', '', ())

    def issue_comment(self, number: int, body: str, /) -> object:
        raise AssertionError((number, body))

    def issue_close(self, number: int, /) -> Issue:
        raise AssertionError(number)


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
