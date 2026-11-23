"""Import rules that keep the planner modules free of experiment setup."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# importing utils.config_manager loads and modifies the highway scenario; only entry-point scripts may do that
ALLOWED_CONFIG_MANAGER_IMPORTERS = {"test_scripts"}


def imported_modules(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module
            yield from (f"{node.module}.{alias.name}" for alias in node.names)


def test_only_entry_points_import_config_manager():
    offenders = []
    for path in ROOT.rglob("*.py"):
        relative = path.relative_to(ROOT)
        if relative.parts[0] in ALLOWED_CONFIG_MANAGER_IMPORTERS or relative == Path(
            "utils/config_manager.py"
        ):
            continue
        if any(
            name in ("utils.config_manager", "config_manager")
            for name in imported_modules(path)
        ):
            offenders.append(str(relative))
    assert (
        not offenders
    ), f"planner modules must receive scenario/settings as arguments: {offenders}"
