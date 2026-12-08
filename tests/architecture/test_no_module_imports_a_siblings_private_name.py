"""No learn-lab module imports another module's private name (toolchain D158, P6).

A leading underscore says "this module's own"; a sibling reaching for it couples to an internal the owner may
change freely. A table that needs a private class (the deep artifact's rebuildable modules) is filled by the
OWNER registering it, never by the table importing it. A static scan refuses ``from learn_lab.<x> import _<Name>``
in every module under ``src/learn_lab``.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Final

_PACKAGE: Final = Path(__file__).resolve().parents[2] / 'src' / 'learn_lab'


def private_imports(source: str) -> set[str]:
    """``module._name`` for every private name *source* imports from a learn-lab module."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or '').split('.')[0] == 'learn_lab':
            found |= {f'{node.module}.{a.name}' for a in node.names if a.name.startswith('_')}
        elif isinstance(node, ast.ImportFrom) and node.level > 0:
            found |= {f'{"." * node.level}{node.module or ""}.{a.name}' for a in node.names if a.name.startswith('_')}
    return found


def test_the_scan_sees_a_planted_private_import() -> None:
    planted = 'from learn_lab.deep.operator import MLP, _FNONet\nfrom .graph import _hidden\nimport learn_lab\n'
    assert private_imports(planted) == {'learn_lab.deep.operator._FNONet', '.graph._hidden'}
    assert private_imports('from __future__ import annotations\nfrom typing import _T\n') == set()


def test_no_module_imports_a_siblings_private_name() -> None:
    files = sorted(_PACKAGE.rglob('*.py'))
    assert len(files) >= 20, f'the scan reached only {len(files)} modules'
    found = {
        path.relative_to(_PACKAGE).as_posix(): bad
        for path in files
        if (bad := private_imports(path.read_text(encoding='utf-8')))
    }
    assert found == {}, f'register the private name from its owner instead of importing it: {found}'
