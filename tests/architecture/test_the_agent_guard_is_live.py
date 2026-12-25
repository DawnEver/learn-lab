"""AGENT-GUARD: learn-lab's agent guard is live, ships the declared rules, and refuses each shape BY ITS rule.

The declaration is `scripts/deny_rules.py`; the bodies are `dev_lab.dev.famtests.agentguard`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Final

import pytest
from dev_lab.dev.famtests import agentguard, injectedtext, worktreeplace
from dev_lab.dev.hooks import DENY_RULES

_ROOT: Final = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / 'scripts'))
from deny_rules import ADOPTION  # noqa: E402

#: THE FLOOR, BY NAME: the rules learn-lab ships (adopted at founding, 2026-11-07).
_SHIPPED: Final = frozenset({
    'ARCHIVE-IS-NO-STORE',  # gained 2026-11-24 with dev-lab cbecf58a (relock-family-1124)
    'BACKGROUND-SHELL-IS-BOUNDED',  # gained 2026-11-18 with the {python} relock
    'BARE-INTERPRETER',
    'BARE-PYTHON',
    'BARE-TEST-INVOCATION',
    'BOXED-CARGO',  # gained with the 865e22da relock
    'CI-CRON-NEEDS-CONSENT',  # gained 2026-11-18 with the {python} relock
    'COMMIT-HOOKS-RUN',  # shipped with the bc556 kit; actual guard behavior is planted below.
    'CONSENT-CODE-FROM-THE-USER',  # gained 2026-11-07 with dev-lab 83c4f29
    'ENVIRONMENT-THROUGH-DEP',  # gained with the 865e22da relock
    'FAMILY-REPO-IS-CHECKED-OUT',  # gained 2026-11-22 with the dev-lab e8646709 relock
    'FORGE-WRITE-VIA-CLI',
    'FORGE-WRITE-VIA-GH-API',
    'FORGE-WRITE-VIA-HTTP',
    'GIT-COMMIT-AMEND',
    'GIT-RESET',
    'GIT-STAGE-EVERYTHING',
    'GIT-STASH',
    'HARNESS-OUTPUT-IS-NO-RECORD',  # gained 2026-12-25 with the dev-lab 5f673cbe relock
    'HEAVY-IS-THE-MAIN-SESSIONS',  # gained 2026-11-18 with the {python} relock
    'HOOKS-ARE-WIRED',  # gained with the 865e22da relock
    'HPC-THROUGH-THE-DOOR',  # gained 2026-11-07 with dev-lab 83c4f29
    'LEDGER-WRITES-THROUGH-ITS-DOOR',  # gained 2026-11-26 with the adopt-dev-lab-learn relock
    'MACHINE-FILE-IS-RENDERED',  # gained 2026-11-22 with the dev-lab e8646709 relock
    'MAIN-CHECKOUT-STAYS-ON-INTEGRATION',  # gained 2026-12-19 with the dev-lab e3ff99b0 relock
    'MAIN-ONLY-DOOR',  # gained 2026-11-22 with the dev-lab 48085510 relock
    'NO-BACKUP-COPIES',  # gained 2026-11-26 with the adopt-dev-lab-learn relock
    'OUTPUT-HOLDS-NO-CODE',  # gained 2026-11-22 with the dev-lab e8646709 relock
    'PUSH-FORCE',
    'PUSH-NO-VERIFY',
    'PUSH-REMOTE-DELETE',
    'PYTHON-STDIN',  # gained 2026-12-25 with the dev-lab 5f673cbe relock
    'RECURSIVE-DELETE',  # gained 2026-10-29 with dev-lab e8b8991
    'RECORDS-NEVER-LAND-IN-SCRATCH',  # gained 2026-12-07 with the toolchain relock
    'RECURSIVE-GREP',
    'REMOTE-WRITE-THROUGH-A-DOOR',  # gained 2026-11-08 with the dev-lab relock
    'REPORTS-LIVE-IN-MEMORY',
    'SESSION-WORKTREE-CAP',  # gained 2026-12-19 with the dev-lab e3ff99b0 relock
    'SLEEP-POLL',  # gained with the 865e22da relock
    'STATUS-VIA-DOORS',
    'SUBAGENT-NO-PUSH',
    'TASK-AUTHORITY-FROM-THE-HARNESS',  # gained 2026-12-07 with the toolchain relock
    'TRACKED-CITES-NO-EPHEMERAL',  # gained 2026-11-18 with the {python} relock
    'TREE-HAS-A-LIVE-RUN',
    'USER-FROZEN-FILES',  # gained 2026-11-26 with the adopt-dev-lab-learn relock
    'WRITES-STAY-IN-THE-TREE',  # gained 2026-11-07 with dev-lab 83c4f29
    'WORKTREE-BASE-IS-EXPLICIT',
    'WORKTREE-NAMES-ITS-TASK',  # gained 2026-11-22 with the dev-lab 48085510 relock
    'WORKTREES-STAY-INSIDE',
})

_PROSE_ABOUT_A_DENIED_SHAPE: Final = "cat > notes.md <<'MD'\npytest is denied here; use the verdict entry point.\nMD"


def test_the_guard_is_live() -> None:
    agentguard.assert_the_guard_is_live(root=_ROOT)


def test_no_linked_worktree_is_nested() -> None:
    worktreeplace.assert_no_worktree_nests(root=_ROOT)


def test_the_committed_rules_are_the_rendered_rules() -> None:
    agentguard.assert_committed_rules_are_rendered(root=_ROOT, adoption=ADOPTION)


def test_every_rule_is_accounted_for_and_every_remedy_exists() -> None:
    agentguard.assert_every_rule_is_accounted_for(root=_ROOT, adoption=ADOPTION)


def test_every_refusal_fits_the_progressive_budget() -> None:
    injectedtext.assert_refusals_fit(DENY_RULES, ADOPTION.remedies)


def test_the_refusal_budget_still_convicts() -> None:
    injectedtext.assert_the_budget_still_convicts()


def test_the_shipped_set_is_pinned_by_name() -> None:
    agentguard.assert_the_shipped_set_is_pinned(root=_ROOT, declared=_SHIPPED)


@pytest.mark.parametrize(
    ('command', 'rule'),
    [
        ('pytest tests', 'BARE-TEST-INVOCATION'),
        ('python -m pytest -q', 'BARE-TEST-INVOCATION'),
        ('git stash', 'GIT-STASH'),
        ('git commit --no-verify -m measured-work', 'COMMIT-HOOKS-RUN'),
        ('git reset --hard HEAD', 'GIT-RESET'),
        ('git add .', 'GIT-STAGE-EVERYTHING'),
        ('git push origin main --force-with-lease', 'PUSH-FORCE'),
        ('git push --no-verify', 'PUSH-NO-VERIFY'),
        ('gh issue create --title x --body y', 'FORGE-WRITE-VIA-CLI'),
        ('gh api -X PATCH repos/o/r/issues/7 -f state=closed', 'FORGE-WRITE-VIA-GH-API'),
        ('curl -X POST https://f.example/api/v1/repos/o/r/issues -d @i.json', 'FORGE-WRITE-VIA-HTTP'),
    ],
)
def test_a_forbidden_shape_is_refused_by_the_rule_that_owns_it(command: str, rule: str) -> None:
    agentguard.assert_refused_by(root=_ROOT, command=command, rule=rule)


@pytest.mark.parametrize(
    'command',
    [
        './.venv/Scripts/python.exe -m dev_lab.dev.verify',
        'git push origin main',
        'git commit -m measured-work',
        'git worktree add --detach .claude/worktrees/review-fold 1a2b3c4',
        './.venv/Scripts/python.exe -m dev_lab.dev.forge issue create --title x --body y',
        'gh issue list --state open',
        'git add -- src/learn_lab/__init__.py',
        _PROSE_ABOUT_A_DENIED_SHAPE,
    ],
)
def test_a_sanctioned_shape_is_allowed(command: str) -> None:
    """The other side of the ratchet: a guard that refuses everything passes every arm above."""
    agentguard.assert_sanctioned(root=_ROOT, command=command)
