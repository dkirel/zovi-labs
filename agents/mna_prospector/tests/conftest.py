"""Prospector test policy, including non-skippable CI database tests."""

import os
import sys
from pathlib import Path

import pytest


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Fail rather than silently skip a marked Postgres test in CI."""
    if (
        item.get_closest_marker("postgres")
        and os.environ.get("CI", "").lower() == "true"
        and not os.environ.get("TEST_DATABASE_URL")
    ):
        pytest.fail("CI must provide TEST_DATABASE_URL for postgres-marked tests")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[object]):
    """Convert Postgres skips to failures in CI, including connection skips."""
    outcome = yield
    report = outcome.get_result()
    if (
        item.get_closest_marker("postgres")
        and os.environ.get("CI", "").lower() == "true"
        and report.skipped
    ):
        report.outcome = "failed"
        report.longrepr = (str(item.fspath), 0, "postgres-marked tests must not be skipped in CI")


# Test files are imported one by one, so shared helpers need their folder on the path.
sys.path.insert(0, str(Path(__file__).parent))
