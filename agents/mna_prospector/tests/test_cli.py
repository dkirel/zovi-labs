"""The command line shows expected problems as one line and an exit code."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from prospector.cli import app


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["run"], "--max-cost is required"),
        (["report", "--campaign", "missing"], "missing Prospector config file"),
        (["report"], "DATABASE_URL is not set"),
        (["calls"], "DATABASE_URL is not set"),
    ],
)
def test_expected_problems_are_shown_without_a_traceback(
    arguments: list[str], message: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_URL", "")
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 1
    assert result.output.startswith("Error: ")
    assert message in result.output
    assert len(result.output.splitlines()) == 1
