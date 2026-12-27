"""Prospector test policy, including non-skippable CI database tests."""

import os
import sys
from pathlib import Path

import pytest

from agents_common.testing import (  # noqa: F401  (the fixtures are used by name)
    fail_skipped_postgres_test,
    langfuse,
    require_test_database,
    session_id,
    traced,
)
from prospector.config import ModelProfile, load_config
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
        monkeypatch.setattr("prospector.config.LOCAL_CONFIG_DIR", empty)


@pytest.fixture
def chosen_models(monkeypatch: pytest.MonkeyPatch) -> ModelProfile:
    """The model profile and web search that the developer chose, for live tests."""
    monkeypatch.setenv("PROSPECTOR_MODEL_PROFILE", _CHOSEN.model_profile)
    monkeypatch.setenv("PROSPECTOR_WEB_SEARCH", _CHOSEN.web_search)
    return load_config("v1").models


# Test files are imported one by one, so shared helpers need their folder on the path.
sys.path.insert(0, str(Path(__file__).parent))
