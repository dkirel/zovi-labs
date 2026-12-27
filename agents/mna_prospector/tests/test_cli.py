"""The command line shows expected problems as one line and an exit code."""

import logging
from pathlib import Path

import pytest
from typer.testing import CliRunner

from prospector.cli import app
from workflows_shared.logging import set_log_level


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["run"], "--max-cost is required"),
        (["report", "--campaign", "missing"], "missing config file"),
        (["report"], "DATABASE_URL is not set"),
        (["calls"], "DATABASE_URL is not set"),
    ],
)
def test_expected_problems_are_shown_without_a_traceback(
    arguments: list[str], message: str, clean_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATABASE_URL", "")
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 1
    assert result.output.startswith("Error: ")
    assert message in result.output
    assert len(result.output.splitlines()) == 1


@pytest.mark.parametrize(
    "arguments",
    [
        ["run", "--max-cost", "1"],
        ["run-one", "--url", "https://example.com", "--max-cost", "1"],
        ["prospect", "--max-cost", "1"],
        ["discover", "--max-cost", "1"],
    ],
)
def test_a_missing_search_key_stops_a_command_before_it_starts(
    arguments: list[str], clean_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("TAVILY_API_KEY", "")
    monkeypatch.setenv("PROSPECTOR_WEB_SEARCH", "tavily")
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 1
    assert (
        "set TAVILY_API_KEY in .env, or web_search.provider: off in the agent's settings.yaml"
        in result.output
    )
    # With search off, the key is not needed and the next problem is reported.
    monkeypatch.setenv("PROSPECTOR_WEB_SEARCH", "off")
    assert "DATABASE_URL is not set" in CliRunner().invoke(app, arguments).output


def test_commands_that_never_search_need_no_search_key(
    clean_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("TAVILY_API_KEY", "")
    monkeypatch.setenv("PROSPECTOR_WEB_SEARCH", "tavily")
    for arguments in (
        ["run", "--dry-run"],
        ["discover", "--free", "--max-cost", "1"],
        ["screen", "--max-cost", "1"],
    ):
        assert "DATABASE_URL is not set" in CliRunner().invoke(app, arguments).output


def test_commands_refuse_to_run_outside_the_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Defaults alone could pick a paid model that the user has switched away from."""
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["report"])
    assert result.exit_code == 1
    assert "run this from inside the project" in result.output


def test_the_log_level_setting_reaches_the_loggers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    monkeypatch.setenv("DATABASE_URL", "")
    base = tmp_path / "agents/conf/base"
    base.mkdir(parents=True)
    (base / "settings.yaml").write_text(
        "observability: {log_level: DEBUG}\nprospector:\n", encoding="utf-8"
    )
    try:
        CliRunner().invoke(app, ["calls"])
        assert logging.getLogger("agents_common.llm.gateway").level == logging.DEBUG
    finally:
        set_log_level("INFO")
