"""Rules between the packages in `agents/`. New agents are covered without a change here."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

AGENTS = Path(__file__).parents[2]
# Each package by its import name, such as `prospector`.
PACKAGES = {
    path.parent.name: path.parent for path in AGENTS.glob("*/src/*/__init__.py") if path.is_file()
}
COMMON = "agents_common"
MODEL_LIBRARIES = {"anthropic", "langchain", "openai", "google"}
MODEL_MODULES = ("langchain_core.messages", "langchain_core.language_models")


def imports(folder: Path) -> dict[Path, set[str]]:
    """What each file in a folder imports. `from a import b` counts as `a.b`."""
    found: dict[Path, set[str]] = {}
    for path in folder.rglob("*.py"):
        names = found.setdefault(path, set())
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                names |= {f"{node.module}.{alias.name}" for alias in node.names}
    return found


def is_model_library(module: str) -> bool:
    """LangChain has a package for each provider, such as `langchain_openai`."""
    package = module.split(".")[0]
    if package == "langchain_core":
        return module.startswith(MODEL_MODULES)
    return package in MODEL_LIBRARIES or package.startswith("langchain_")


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


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("import anthropic", True),
        ("from google import genai", True),
        ("from langchain.chat_models import init_chat_model", True),
        ("from langchain_google_genai import ChatGoogleGenerativeAI", True),
        ("from langchain_openai import ChatOpenAI", True),
        ("from langchain_core import messages", True),
        ("from langchain_core.language_models import BaseChatModel", True),
        ("from langchain_core.runnables import RunnableConfig", False),
        ("from langgraph.graph import StateGraph", False),
    ],
)
def test_model_libraries_are_recognised(line: str, expected: bool, tmp_path: Path) -> None:
    (tmp_path / "nodes.py").write_text(line, encoding="utf-8")
    [modules] = imports(tmp_path).values()
    assert any(map(is_model_library, modules)) is expected


def test_only_the_provider_clients_import_a_model_library() -> None:
    """Every other call would miss the spending limits and the call log."""
    folders = {
        path.parent.relative_to(AGENTS).as_posix()
        for folder in PACKAGES.values()
        for path, modules in imports(folder).items()
        for module in modules
        if is_model_library(module)
    }
    assert folders == {"common/src/agents_common/llm/providers"}
