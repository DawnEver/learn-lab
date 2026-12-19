"""learn-lab ADOPTS the family rules registry: every rule is enforced here by a named mechanism, or absent.

``dev_lab.dev.rules`` holds the one canonical statement of each rule; ``assert_adopted`` resolves every
rule claimed here against a TRACKED mechanism in this tree and refuses a rule neither claimed nor declared
absent. It proves the accounting, not that the mechanisms pass -- that is the suite's business.

learn-lab is a LIBRARY on the family branch flow: lanes merge into ``integrate/main``, and ``main`` moves
by ``integrate promote`` on a full forge PASS.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from dev_lab.dev.profile import RepoProfile
from dev_lab.dev.rules import Adoption, LintRule, TestPath, assert_adopted

_ROOT: Final = Path(__file__).resolve().parents[2]

_PROFILE: Final = RepoProfile(
    app_name='learn_lab', package='learn_lab', root=_ROOT, lint_config=_ROOT / 'pyproject.toml'
)

_BRANCHES: Final = TestPath('tests/architecture/test_the_branches_are_the_declared_set.py')
_HOOKS: Final = TestPath('tests/architecture/test_the_hooks_are_the_family_base.py')
_TRACKED_ISSUES: Final = TestPath('tests/architecture/test_tracked_issues_use_the_family_plan.py')

_MECHANISMS: Final = {
    'EVIDENCE-OUTLIVES-OUTPUT': (TestPath('tests/architecture/test_evidence_outlives_output.py'),),
    'ONE-BRANCH-ONE-OWNER': (TestPath('tests/architecture/test_a_task_branch_has_one_owner.py'),),
    'CLOSE-ON-VERIFIED-ORIGIN': (_TRACKED_ISSUES,),
    'INTEGRATOR-PLANS-AND-DECIDES': (_TRACKED_ISSUES,),
    'ONE-TASK-ONE-OWNER-FAN-OUT': (_TRACKED_ISSUES,),
    'PRIOR-DECISIONS-FIRST': (_TRACKED_ISSUES,),
    'PROJECT-FILES-HAVE-ONE-SOURCE': (TestPath('tests/architecture/test_the_family_config_is_rendered.py'),),
    'RETIRED-NAMES-REGISTERED': (TestPath('tests/architecture/test_retired_names_stay_retired.py'),),
    'NO-LAZY-IMPORT': (LintRule(code='PLC0415'),),
    'ONE-BRANCH-PER-SESSION': (_BRANCHES,),
    'MERGE-OR-DELETE': (_BRANCHES,),
    'MERGE-DEVIATIONS-NAMED': (_HOOKS,),
    'MERGE-RESOLUTION-DECLARED': (_HOOKS,),
    'PUBLISH-IS-THE-LOCAL-REF': (_HOOKS,),
    'SESSION-HISTORY-ONLY-GROWS': (_HOOKS,),
    'INTEGRATION-IS-MERGES-ONLY': (_HOOKS,),
    'ORIGIN-HOLDS-ONLY-DECLARED-BRANCHES': (_HOOKS,),  # the same `session-branch` pre-push row
    'PUSHED-HEAD-CARRIES-ITS-TASK': (_HOOKS,),  # the same `session-branch` pre-push row (adopted 2026-11-18)
    'LATEST-DEPENDENCIES': (_HOOKS,),
    'BASE-HOLDS-THE-MILESTONE': (_HOOKS,),
    'VERSION-TAG-NEEDS-APPROVAL': (_HOOKS,),
    # Adopted 2026-11-24 with dev-lab cbecf58a: the same milestonebase pre-push row refuses a non-version tag.
    'ONLY-VERSION-TAGS': (_HOOKS,),
    'WALLS-ARE-RECORDED': (TestPath('tests/architecture/test_the_family_config_is_rendered.py'),),
    # Both are the forge's server-side steps
    # (dev_lab.dev.forgemerge, dev_lab.dev.forgereview) over a repo whose integrator table declares
    # `pr_merges_since`; learn-lab declares it, so its PRs merge and are reviewed by the kit alone.
    'INTEGRATION-TAKES-ONLY-FORGE-MERGES': (
        TestPath('pyproject.toml'),
        TestPath('tests/architecture/test_this_repo_declares_the_one_pr_flow.py'),
    ),
    'PR-REVIEW-IS-ONE-SHOT-ADVICE': (TestPath('pyproject.toml'),),
    # The base pre-push row `pr-current` this pyproject's hooks table runs.
    'PR-HEAD-IS-CURRENT': (TestPath('pyproject.toml'),),
    # The PR-flow rows are the forge's own admission and carry
    # steps (dev_lab.dev.pradmit, dev_lab.dev.forgecarry) over the same declared integrator table.
    'NO-STACKED-PRS': (TestPath('pyproject.toml'),),
    # Adopted 2026-12-07 (toolchain D154, user ruling), as optimi-lab and ai-lab did: STACKED-ON-DECLARED is
    # `forge pr create`'s admission (dev_lab.dev.pradmit) over the same declared integrator table, as for
    # NO-STACKED-PRS; PUSH-WAITS-FOR-ITS-LAND is the base pre-push `land-wait` row this pyproject's hooks table
    # installs.
    'STACKED-ON-DECLARED': (TestPath('pyproject.toml'),),
    'PUSH-WAITS-FOR-ITS-LAND': (TestPath('pyproject.toml'), _HOOKS),
    # Adopted 2026-12-19 with the dev-lab e3ff99b0 relock: the integration tip tracks this Cargo workspace, so the
    # forge's merge decision (dev_lab.dev.forgetipred), run by the rendered merge tick, holds every PR while its
    # `tests/cargo` is not PASS.
    'TIP-RED-STOPS-MERGES': (TestPath('Cargo.toml'), TestPath('.github/workflows/merge-tick.yml')),
    # HOOKS-LIVE-OR-LOUD is the rendered deny engine and launcher saying so themselves behind the tracked
    # `.claude/settings.json`; the agent-guard test pins that wiring live.
    'HOOKS-LIVE-OR-LOUD': (
        TestPath('.claude/hooks/deny-commands.cjs'),
        TestPath('.claude/hooks/py.cjs'),
        TestPath('.claude/settings.json'),
        TestPath('tests/architecture/test_the_agent_guard_is_live.py'),
    ),
    'DOCS-ONLY-CARRIES': (TestPath('pyproject.toml'),),
    # Three more PR-flow rows of the forge's own admission over
    # the same declared integrator table (a PR opens as a draft, forge writes go through its doors, no push
    # lands on a merged PR).
    'DRAFT-UNTIL-READY': (TestPath('pyproject.toml'),),
    'FORGE-DOORS-ARE-CONSENT': (TestPath('pyproject.toml'),),
    'LANDED-BRANCH-CONTINUES': (TestPath('pyproject.toml'),),
    'NO-PUSH-ONTO-A-CLOSED-PR': (TestPath('pyproject.toml'),),
    # Adopted 2026-11-22 with the dev-lab e8646709 relock: `[tool.dev_lab.dep] extras` is the one declaration; the
    # rendered workflows sync only it (ciworkflows refuses an `--all-extras` at render) and the render test pins them.
    'ALL-EXTRAS-REFUSED': (
        TestPath('pyproject.toml'),
        TestPath('tests/architecture/test_the_ci_workflow_is_rendered.py'),
    ),
    # Verify reads layout.toml for the tree and its formats, and [tool.dev_lab.env] for environment reads.
    'DECLARED-LAYOUT': (TestPath('layout.toml'),),
    'ONE-FORMAT-PER-NEED': (TestPath('layout.toml'),),
    'GITHUB-TESTS-ON-ACTIONS': (TestPath('tests/architecture/test_the_ci_workflow_is_rendered.py'),),
    'ENV-IS-READ-ONCE': (TestPath('pyproject.toml'),),
    # The agent guard ships in every family repo; the rendered
    # `.claude/hooks/deny-rules.json` refuses these, each by its own rule, and the test pins it live.
    **dict.fromkeys(
        (
            'AGENT-GUARD',
            # The guard refuses a write outside the checkout.
            'WRITES-STAY-IN-THE-TREE',
            'SUBAGENT-NO-PUSH',
            'WORKTREES-STAY-INSIDE',
            'WORKTREES-DO-NOT-NEST',
            'REPORTS-LIVE-IN-MEMORY',
            'INJECTED-TEXT-IS-PROGRESSIVE',
            # The guard refuses a raw recursive delete, and its
            # wiring (pinned live by the same test) runs `dev_lab.dev.pushwatch` on PostToolUse.
            'RECURSIVE-DELETE',
            'PUSHED-HEAD-IS-WATCHED',
            # dev-lab #438: the agent guard's wiring delivers a task's forge news; the registry renamed
            # SESSION-HEARS-ITS-PRS to this (D79, D81), moved here 2026-11-22 with the dev-lab e8646709 relock.
            'TASK-HEARS-ITS-FORGE-EVENTS',
            # Adopted 2026-11-18 with the {python} relock: the guard now ships these rows (pinned in that
            # test's _SHIPPED), and its rendered wiring refuses a hook row over the five-second budget.
            'TRACKED-CITES-NO-EPHEMERAL',
            'HEAVY-IS-THE-MAIN-SESSIONS',
            'HOOK-UNDER-FIVE-SECONDS',
            # Adopted 2026-11-22 with the dev-lab e8646709 relock: a shipped deny row (pinned in _SHIPPED).
            'OUTPUT-HOLDS-NO-CODE',
            # Adopted 2026-11-22 with the dev-lab 48085510 relock: a shipped deny row refuses a hash-like worktree
            # name (pinned in _SHIPPED), and the same live wiring's Stop hook sends back a final message naming
            # an image by a relative path.
            'WORKTREE-NAMES-ITS-TASK',
            'IMAGES-BY-ABSOLUTE-PATH',
            # Adopted 2026-11-26 with the adopt-dev-lab-learn relock: the rendered deny rows refuse a ledger write
            # past its door and a backup copy under output/ or scratch/.
            'LEDGER-WRITES-THROUGH-ITS-DOOR',
            'NO-BACKUP-COPIES',
            # Adopted 2026-12-07 with the toolchain relock: a rendered deny row refuses a record written to scratch/.
            'RECORDS-NEVER-LAND-IN-SCRATCH',
        ),
        (TestPath('tests/architecture/test_the_agent_guard_is_live.py'),),
    ),
}

#: Rules with no mechanism in this tree today, BY NAME -- deriving it from ``RULES`` would silently absorb a
#: rule added upstream instead of making this repo decide. A rule leaves by gaining a mechanism above.
_ABSENT: Final = frozenset({
    # Enforced by the kit's own commands on this repo's declaration, with no test of this tree's: forge,
    # verdicts, integration and promotion.
    'VERDICT-BAR-IS-THE-INCREMENT', 'NETWORK-RETRY-THEN-REPORT', 'SHARED-CHECKOUT', 'FORGE-THROUGH-THE-DOOR',
    'VERDICT-AS-STATUS', 'ISSUE-IS-INTENT', 'AUTO-MODE-RUNS-THE-DOORS', 'VERDICTS-FROM-THE-FORGE',
    'MAIN-SESSION-PUBLISHES', 'ONE-BOX-ONE-LOCK',
    'DOWNSTREAM-SYNCS-INTEGRATION', 'PRS-TARGET-INTEGRATION', 'TRUNK-MOVES-BY-FAST-FORWARD',
    'ONE-WRITER-PER-SESSION-BRANCH',
    # The environment: shims are installed per box.
    'HOOKS-ARE-WIRED', 'INSTALL-DOOR-DELIVERS-THE-DECLARATION', 'ENV-MUTATION-THROUGH-THE-DOOR',
    # Domain and measurement rules with no subject in a domain-free learned-models library.
    'IMPLEMENT-EVERYTHING', 'BAR-IS-A-CONSTANT', 'UNITS-GO-THROUGH-PINT', 'TOLERANCE-CARRIES-A-UNIT',
    'REGISTRY-OWNS-THE-DECISION', 'PRODUCTION-ENTRY-POINT', 'UNSUPPORTED-RAISES', 'REFUSAL-NAMES-THE-REMEDY',
    # The rule HAS a subject since 2026-11-08 -- learn_lab.artifact, a persisted format -- but no case: version 1
    # is the only schema ever issued, so there is no older one to migrate, and a version this reader does not
    # know is refused (tests/unit/test_artifact.py). It gains its mechanism with the second schema: a one-time
    # migration of every stored artifact, and this repo's own test of it.
    'FORMATS-MIGRATE-ONCE',
    'NO-REFLECTION', 'PUBLIC-SURFACE-DECLARED', 'FIX-THE-CAUSE',
    # Docs and memory: no rules pages, injected docs or dated-memory guard in this repo yet.
    'DOCS-SPLIT', 'MEMORY-SHAPE', 'INJECTED-DOC-WIDTH-CEILING',
    # Code placement and scratch: one src/ and one tests/ tree, no scratch.
    'CODE-IN-CODE-ROOTS', 'SCRATCH-IS-NEVER-COMMITTED', 'STRAY-FILE-REFUSED', 'SPLIT-BY-CONCEPT',
    # Meta-rules about guards: carried by the family's shared bodies.
    'DECLARATION-LIES', 'PLANTED-CONTROL', 'FLOOR-ON-EVERY-SCAN', 'ESCAPE-HATCH-CEILING', 'RATCHET-TWO-SIDES',
    'NAMED-SETS-NOT-COUNTS', 'XFAIL-NOT-SKIP', 'MODULE-SIZE-ALARM',
    # Hosts (gained 2026-11-22 with the dev-lab e8646709 relock): learn-lab deploys no host role, so it runs no
    # scheduler to restrict and declares no ssh endpoint whose key it could check.
    'SCHEDULER-ONLY-FOR-SERVING', 'SSH-HOST-KEY-DECLARED',
    # Gained 2026-11-26 with the adopt-dev-lab-learn relock, none with a mechanism here yet. Opt-in declarations
    # this repo does not make ([tool.dev_lab.layers], [tool.dev_lab.native], dependencies.toml):
    'ZERO-CORE-CHANGE', 'NATIVE-FIRST', 'OWNER-DAG', 'NO-DETOUR',
    # Forge- and host-side (the merge refuses an unmeasured crate; red integration is the forge's policy; machines
    # meet through it): nothing in this tree carries them.
    'MEASURE-BEFORE-PORTING', 'RED-INTEGRATION-MERGES', 'MACHINES-MEET-ONLY-THROUGH-THE-FORGE',
    # No goldens rewritten with a quote, no config-key scan, secret-scan or prior-art hook wired here.
    'BASELINE-REWRITE-QUOTED', 'CONFIG-VALUES-CARRY-UNITS', 'NEVER-LOG-SECRETS', 'PRIOR-ART-FIRST',
    # 2026-12-04 placement-kit relock: this library deploys no HPC serving role and declares no shared folder.
    'ONE-LOGIN-POLLER', 'SHARE-FOLDER-HOLDS-DATA',
    # The forge owns these opt-in policies; learn-lab has no [tool.dev_lab.ready] declaration.
    'BREAK-GLASS-NEEDS-EVIDENCE', 'D323-REVIEWER', 'EVIDENCE-AT-HEAD', 'ONE-PR-PER-TASK',
    # 2026-12-07 toolchain relock: the task ledger and backlog (TASK.md, `task next`/`rulings`/`backlog`, the
    # taskbacklog Stop row) are seat-side; no tracked mechanism of this tree carries them yet.
    'ASSIGN-BY-MODULE', 'CHECK-RULINGS-BEFORE-ASKING', 'NEVER-STOP', 'PROPOSED-BEFORE-COMMIT', 'WORK-FROM-THE-QUEUE',
    # 2026-12-19 dev-lab e3ff99b0 relock, each with no subject in this tree: no session channel is declared here
    # (CHANNEL-IS-THE-USER is the session bridge's), no host file and no TASK.md allocate anything here
    # (CONFIG-IS-ACCESS-TASK-IS-ALLOCATION), and the build backend is setuptools, not maturin -- the crates build
    # no Python wheel (NATIVE-WHEELS-DECLARED).
    'CHANNEL-IS-THE-USER', 'CONFIG-IS-ACCESS-TASK-IS-ALLOCATION', 'NATIVE-WHEELS-DECLARED',
})  # fmt: skip

#: The size of the absent set at founding (2026-11-07); lowering it is the only legal edit.
#: 46 -> 57 on 2026-11-26 (user ruling): eleven rules the relock brought are declared absent with their reasons;
#: the hard ones are lowered in the full learn-lab review.
#: 57 -> 63 on 2026-12-04: the placement-kit relock added the six host and forge rules above (#80).
#: 63 -> 68 on 2026-12-07 (toolchain D154, user ruling): the toolchain relock brought eight rules; three are
#: adopted above (HOOKS-LIVE-OR-LOUD, PUSH-WAITS-FOR-ITS-LAND, STACKED-ON-DECLARED) and five stay absent.
#: 68 -> 71 on 2026-12-19: the dev-lab e3ff99b0 relock brought four rules; TIP-RED-STOPS-MERGES is adopted above
#: (this tip tracks a Cargo workspace) and three with no subject here stay absent with their reasons.
_ABSENT_CEILING: Final = 71


def test_every_rule_is_enforced_or_declared_absent() -> None:
    assert_adopted(_PROFILE, Adoption(app_name='learn_lab', mechanisms=_MECHANISMS, declared_absent=_ABSENT))


def test_the_absent_set_does_not_grow() -> None:
    assert len(_ABSENT) <= _ABSENT_CEILING, sorted(_ABSENT)


def test_no_rule_is_both_enforced_and_absent() -> None:
    assert not (_ABSENT & frozenset(_MECHANISMS))
