"""Every module the server and the CLI import must be listed in pyproject.toml, or a normal install cannot start."""
from __future__ import annotations

import ast
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _local_imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module.split(".")[0])
    return names


def test_every_imported_module_is_packaged():
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]
    needed: set[str] = set()
    todo = ["cli", "server"]
    while todo:
        name = todo.pop()
        if name in needed:
            continue
        if (ROOT / f"{name}.py").is_file():
            needed.add(name)
            todo.extend(_local_imports(ROOT / f"{name}.py"))
        elif (ROOT / name / "__init__.py").is_file():
            needed.add(name)
    assert needed - set(cfg["py-modules"]) - set(cfg["packages"]) == set()
