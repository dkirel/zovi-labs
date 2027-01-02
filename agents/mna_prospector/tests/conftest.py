"""Prospector test policy, including non-skippable CI database tests."""

import os
import shutil
import sys
from pathlib import Path

import pytest

from agents_common.config import ConfigFolder
from agents_common.testing import (  # noqa: F401  (the fixtures are used by name)
    fail_skipped_postgres_test,
    langfuse,
    require_test_database,
    sent_traces,
    session_id,
    traced,
)
from prospector.config import ModelProfile, config_folder, load_config
from prospector.settings import ProspectorSettings


def pytest_runtest_setup(item: pytest.Item) -> None:
    require_test_database(item)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[object]):
    outcome = yield
    fail_skipped_postgres_test(item, outcome.get_result())


# Offline tests must not depend on the developer's own choices, and some load config on import.
_CHOSEN = ProspectorSettings()
os.environ["PROSPECTOR_MODEL_PROFILE"] = "anthropic"
os.environ["PROSPECTOR_WEB_SEARCH"] = "native"


@pytest.fixture(autouse=True)
def no_local_config(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the developer's own `conf/local/` files out of offline tests."""
    if not request.node.get_closest_marker("live"):
        empty = tmp_path_factory.mktemp("no-local-config")
        monkeypatch.setattr(
            "prospector.config.config_folder", lambda: ConfigFolder(config_folder().base, empty)
        )


@pytest.fixture
def clean_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run in a project with the committed config, and without the developer's `.env`."""
    shutil.copytree(Path(__file__).parents[2] / "conf/base", tmp_path / "agents/conf/base")
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def chosen_models(monkeypatch: pytest.MonkeyPatch) -> ModelProfile:
    """The model profile and web search that the developer chose, for live tests."""
    monkeypatch.setenv("PROSPECTOR_MODEL_PROFILE", _CHOSEN.model_profile)
    monkeypatch.setenv("PROSPECTOR_WEB_SEARCH", _CHOSEN.web_search)
    return load_config("v1").models


# Test files are imported one by one, so shared helpers need their folder on the path.
sys.path.insert(0, str(Path(__file__).parent))
