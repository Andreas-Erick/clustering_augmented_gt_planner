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


# planning modules may plot, but must import plotting code inside the plotting functions only
PLANNER_PACKAGES = ("clustering", "driving_game", "driving_environment", "utils")
PLOTTING_MODULES_ALLOWED = {
    Path("utils/visualization.py"),
    Path("clustering/ClusterPlotCreator.py"),  # optional observer, imported lazily
}
PLOTTING_PREFIXES = (
    "matplotlib",
    "seaborn",
    "commonroad.visualization",
    "commonroad_crime.utility.visualization",
    "utils.visualization",
    "clustering.ClusterPlotCreator",
)


def module_level_imports(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module


def test_planner_modules_do_not_import_plotting_at_module_level():
    offenders = []
    for package in PLANNER_PACKAGES:
        for path in (ROOT / package).rglob("*.py"):
            relative = path.relative_to(ROOT)
            if relative in PLOTTING_MODULES_ALLOWED:
                continue
            plotting = [
                name
                for name in module_level_imports(path)
                if name.startswith(PLOTTING_PREFIXES)
            ]
            if plotting:
                offenders.append(f"{relative}: {plotting}")
    assert (
        not offenders
    ), f"import plotting code inside the plotting function instead: {offenders}"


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
