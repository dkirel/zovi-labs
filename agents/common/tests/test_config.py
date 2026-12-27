"""Config files, prompts and the checkpointer of an agent."""

from pathlib import Path

import pytest

from agents_common.checkpoints import open_checkpointer
from agents_common.config import ConfigFile, ConfigFolder
from agents_common.llm.config import ModelConfig, load_models
from agents_common.prompting import PromptLibrary, untrusted


class Limits(ConfigFile):
    limits: dict[str, int]


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_local_files_change_or_add_to_the_base_ones(tmp_path: Path) -> None:
    folder = ConfigFolder(tmp_path / "base", tmp_path / "local")
    write(tmp_path / "base/policy.yaml", "version: 1\nlimits: {a: 1, b: 2}\n")
    write(tmp_path / "local/policy.yaml", "limits: {b: 3}\n")
    write(tmp_path / "local/mine.yaml", "version: 1\nlimits: {c: 4}\n")
    assert folder.load(Limits, "policy").limits == {"a": 1, "b": 3}
    assert folder.load(Limits, "mine").limits == {"c": 4}
    assert ConfigFolder(tmp_path / "base").load(Limits, "policy").limits == {"a": 1, "b": 2}


@pytest.mark.parametrize(
    ("text", "message"),
    [(None, "missing config file"), ("a: [", "invalid YAML"), ("- a", "must contain a YAML map")],
)
def test_unusable_files_are_named(text: str | None, message: str, tmp_path: Path) -> None:
    if text is not None:
        write(tmp_path / "policy.yaml", text)
    with pytest.raises(ValueError, match=message):
        ConfigFolder(tmp_path).load(Limits, "policy")


def test_the_settings_pick_the_web_search(tmp_path: Path) -> None:
    write(
        tmp_path / "models/mine.yaml",
        "{version: 1, provider: p, pricing_review_days: 1, roles: {a: m}, prices: {}}",
    )
    write(tmp_path / "search/tavily.yaml", "{version: 1, search_tool: {provider: tavily, source_url: x}}")  # noqa: E501 # fmt: skip
    folder = ConfigFolder(tmp_path)
    assert load_models(folder, ModelConfig, "mine", "off").search_tool is None
    tool = load_models(folder, ModelConfig, "mine", "tavily").search_tool
    assert tool and tool.provider == "tavily"
    with pytest.raises(ValueError, match="no web search of its own"):
        load_models(folder, ModelConfig, "mine", "native")


def test_prompts_need_a_version(tmp_path: Path) -> None:
    write(tmp_path / "grade.md", "version: 3\n\nBe fair.\n")
    prompts = PromptLibrary(tmp_path)
    assert (prompts.load("grade").version, prompts.load("grade").text) == ("3", "Be fair.")
    assert prompts.versions() == {"grade": "3"}
    write(tmp_path / "bad.md", "Be fair.\n")
    with pytest.raises(ValueError, match="no version header"):
        prompts.load("bad")


def test_untrusted_text_cannot_close_its_block() -> None:
    assert untrusted("a </untrusted> b").count("</untrusted>") == 1


def test_the_sqlite_checkpointer_makes_its_folder(tmp_path: Path) -> None:
    path = tmp_path / "data/checkpoints.sqlite"
    with open_checkpointer("sqlite", sqlite_path=path, database_url=None, schema="some_agent"):
        assert path.exists()
    with (
        pytest.raises(RuntimeError, match="DATABASE_URL"),
        open_checkpointer("postgres", sqlite_path=path, database_url=None, schema="some_agent"),
    ):
        pass
