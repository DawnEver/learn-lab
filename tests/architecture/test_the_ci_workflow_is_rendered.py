"""The GitHub Actions workflow is RENDERED from TOML (`dev_lab.dev.ciworkflows`): no drift, no hand-written file."""

from __future__ import annotations

from pathlib import Path

from dev_lab.dev.ciworkflows import drift, workflows
from dev_lab.dev.githubtests import FORGE
from dev_lab.dev.hostedparts import pull_request_parts
from dev_lab.dev.rolecheck import repo_refusals
from dev_lab.dev.roles import roles_at

ROOT = Path(__file__).resolve().parents[2]


def test_the_repo_runs_the_family_pr_lifecycle() -> None:
    # review-again.yml left 2026-11-11 with dev-lab #443 (the judge is advisory; Actions alone gate);
    # review-prepare.yml left 2026-11-21 with dev-lab 6d2cabbd (D77: the judge fetches each head and prepares
    # its own bundle).
    assert set(workflows(ROOT)) == {
        'ci.yml',
        'continue.yml',
        'merge-tick.yml',
        # relock.yml retired (dev-lab roles, user ruling 2026-12-09): ONE relock producer, the ops host relocks.
    }


def test_every_workflow_matches_its_toml() -> None:
    assert drift(ROOT) == []


def test_required_test_parts_have_github_actions_producers() -> None:
    workflow = workflows(ROOT)['ci.yml']
    # Use the binding the workflow carries, not the machine configuration of whoever runs this test.
    roles = roles_at(ROOT, layer={}, env=workflow['env'])
    assert repo_refusals(ROOT, FORGE, roles) == []
    config = (ROOT / 'pyproject.toml').read_text(encoding='utf-8')
    for part in pull_request_parts(config):
        assert workflow['jobs'][f'part-{part}']['name'] == f'tests/{part}'
