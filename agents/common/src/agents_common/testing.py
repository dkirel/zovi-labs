"""Pytest helpers for agents. Import what a test module or `conftest.py` needs.

To trace live tests in Langfuse, import `langfuse`, `session_id` and `traced` in `conftest.py`, mark
the test module with `pytest.mark.usefixtures("traced")`, and pass every provider through `traced`.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from datetime import UTC, datetime

import pytest
from _pytest.capture import CaptureManager
from langfuse import Langfuse, propagate_attributes

from agents_common.llm.config import ModelConfig
from agents_common.llm.provider import Provider
from agents_common.llm.tracing import TracedProvider, TraceSummary, open_langfuse
from agents_common.settings import AgentSettings

Trace = Callable[[Provider, ModelConfig], Provider]


@pytest.fixture(scope="module")
def langfuse(request: pytest.FixtureRequest) -> Iterator[Langfuse | None]:
    try:
        client = open_langfuse(AgentSettings(), "live-tests")
    except RuntimeError as error:
        pytest.fail(str(error))
    if client is None:
        _tell(request, "Not traced: no Langfuse keys in .env")
    yield client
    if client:
        client.flush()


@pytest.fixture(scope="module")
def session_id() -> str:
    """Groups the traces of one `make test-live` in Langfuse."""
    return f"live-tests-{datetime.now(UTC):%Y%m%d-%H%M%S}"


@pytest.fixture
def traced(
    request: pytest.FixtureRequest, langfuse: Langfuse | None, session_id: str
) -> Iterator[Trace]:
    """Make each test one trace. Returns how to add a provider's calls to it."""
    if langfuse is None:
        yield lambda provider, models: provider
        return
    name = request.node.name
    failures = request.session.testsfailed
    with (
        propagate_attributes(session_id=session_id, trace_name=name),
        langfuse.start_as_current_observation(name=name) as test,
    ):
        summary = TraceSummary(test)
        yield lambda provider, models: summary.of(TracedProvider(provider, models, langfuse))
        # Pytest does not raise a test's failure here, but it has counted it by now.
        if request.session.testsfailed > failures:
            test.update(level="ERROR", status_message="the test failed")
        _tell(request, f"Trace: {langfuse.get_trace_url()}")


def _tell(request: pytest.FixtureRequest, line: str) -> None:
    """Print a line even when the test passes."""
    reporter = request.config.pluginmanager.getplugin("terminalreporter")
    capture = request.config.pluginmanager.getplugin("capturemanager")
    if isinstance(reporter, pytest.TerminalReporter) and isinstance(capture, CaptureManager):
        with capture.global_and_fixture_disabled():
            reporter.ensure_newline()
            reporter.write_line(line)


def _must_run(item: pytest.Item) -> bool:
    in_ci = os.environ.get("CI", "").lower() == "true"
    return in_ci and item.get_closest_marker("postgres") is not None


def require_test_database(item: pytest.Item) -> None:
    """Call from `pytest_runtest_setup`: CI fails without a database for `postgres` tests."""
    if _must_run(item) and not os.environ.get("TEST_DATABASE_URL"):
        pytest.fail("CI must provide TEST_DATABASE_URL for postgres-marked tests")


def fail_skipped_postgres_test(item: pytest.Item, report: pytest.TestReport) -> None:
    """Call from `pytest_runtest_makereport`: skips count as failures in CI."""
    if _must_run(item) and report.skipped:
        report.outcome = "failed"
        report.longrepr = (str(item.fspath), 0, "postgres-marked tests must not be skipped in CI")
