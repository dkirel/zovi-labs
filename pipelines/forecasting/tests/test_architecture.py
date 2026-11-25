"""Metrics, selection and reporting consume only the standard frame: no forecasting libraries."""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "forecasting"
FORBIDDEN = {"statsforecast", "mlforecast", "hierarchicalforecast", "lightgbm", "neuralforecast"}
LIBRARY_FREE = [
    "columns.py",
    "selection.py",
    "plotting.py",
    "metrics/registry.py",
    "pipelines/reporting/nodes.py",
    "pipelines/diagnostics/nodes.py",
]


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
        if _imports(path) & FORBIDDEN:
            offenders.append(rel)
    assert offenders == []
