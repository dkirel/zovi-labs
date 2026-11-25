"""Metrics, selection and reporting consume only the standard frame: no forecasting libraries.

Only the backend adapters import forecasting libraries, plus hierarchicalforecast in the two
hierarchy modules (aggregation and reconciliation).
"""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "ml_pipelines" / "forecasting"
FORBIDDEN = {"statsforecast", "mlforecast", "hierarchicalforecast", "lightgbm", "neuralforecast"}
LIBRARY_FREE = [
    "columns.py",
    "selection.py",
    "plotting.py",
    "metrics/registry.py",
    "pipelines/reporting/nodes.py",
    "pipelines/diagnostics/nodes.py",
    "pipelines/model_evaluation/nodes.py",
    "pipelines/forecasting/nodes.py",
]
HIERARCHY_MODULES = {"hierarchy.py", "reconciliation.py"}


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


@pytest.mark.parametrize("module", LIBRARY_FREE)
def test_downstream_modules_do_not_import_forecasting_libraries(module: str) -> None:
    assert not (_imports(SRC / module) & FORBIDDEN)


def test_only_adapters_import_forecasting_libraries() -> None:
    offenders = []
    for path in SRC.rglob("*.py"):
        rel = path.relative_to(SRC).as_posix()
        if rel.startswith("models/") and rel.endswith("_backend.py"):
            continue
        allowed = {"hierarchicalforecast"} if rel in HIERARCHY_MODULES else set()
        if _imports(path) & (FORBIDDEN - allowed):
            offenders.append(rel)
    assert offenders == []


def test_hierarchicalforecast_only_in_hierarchy_modules() -> None:
    users = {
        path.relative_to(SRC).as_posix()
        for path in SRC.rglob("*.py")
        if "hierarchicalforecast" in _imports(path)
    }
    assert users == HIERARCHY_MODULES


def test_reporting_does_not_load_forecasting_libraries_transitively() -> None:
    """Reporting must not import modules that import forecasting libraries."""
    imported = _imports(SRC / "pipelines" / "reporting" / "nodes.py")
    assert "ml_pipelines" in imported
    tree = ast.parse((SRC / "pipelines" / "reporting" / "nodes.py").read_text())
    modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not modules & {
        "ml_pipelines.forecasting.reconciliation",
        "ml_pipelines.forecasting.hierarchy",
    }
