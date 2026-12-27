"""Rules between the packages in `agents/`. New agents are covered without a change here."""

from __future__ import annotations

import ast
from pathlib import Path

AGENTS = Path(__file__).parents[2]
# Each package by its import name, such as `prospector`.
PACKAGES = {
    path.parent.name: path.parent for path in AGENTS.glob("*/src/*/__init__.py") if path.is_file()
}
COMMON = "agents_common"
MODEL_LIBRARIES = {"anthropic", "langchain", "openai", "google"}
MODEL_MODULES = ("langchain_core.messages", "langchain_core.language_models")


def imports(folder: Path) -> dict[Path, set[str]]:
    """The modules that each file in a folder imports."""
    found: dict[Path, set[str]] = {}
    for path in folder.rglob("*.py"):
        names = found.setdefault(path, set())
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module)
    return found


def test_agents_import_only_the_common_package() -> None:
    wrong = [
        f"{path.relative_to(AGENTS)} imports {module}"
        for name, folder in PACKAGES.items()
        for path, modules in imports(folder).items()
        for module in modules
        if module.split(".")[0] in PACKAGES.keys() - {name, COMMON}
    ]
    assert COMMON in PACKAGES
    assert wrong == []


def test_only_the_provider_clients_import_a_model_library() -> None:
    """Every other call would miss the spending limits and the call log."""
    folders = {
        str(path.parent.relative_to(AGENTS))
        for folder in PACKAGES.values()
        for path, modules in imports(folder).items()
        for module in modules
        if module.split(".")[0] in MODEL_LIBRARIES or module.startswith(MODEL_MODULES)
    }
    assert folders == {"common/src/agents_common/llm/providers"}
