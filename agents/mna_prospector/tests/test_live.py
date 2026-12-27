"""Live checks of the model profile chosen in `settings.yaml`. Never part of `make test`.

They send real requests with `make test-live`, and prove that the provider works with this
project's schemas and tools. They do not judge the quality of the answers.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from _pytest.capture import CaptureManager
from langfuse import Langfuse, propagate_attributes
from langgraph.checkpoint.sqlite import SqliteSaver
from prospector_world import FIXTURE_CONFIG, GOOD, dining_world, make_services, make_sessions
from pydantic import BaseModel
from sqlalchemy import select

from prospector.config import ModelConfig, ResolvedConfig, load_config
from prospector.db.models import ModelCall
from prospector.graph import build_graph
from prospector.llm.costs import CostMeter
from prospector.llm.gateway import CallContext, ModelGateway
from prospector.llm.provider import Provider
from prospector.llm.providers import api_key, make_provider, make_search_provider
from prospector.llm.tracing import TracedProvider, open_langfuse
from prospector.runner import execute_run, queue_url, start_run
from prospector.services import Services
from prospector.settings import ProspectorSettings
from prospector.tools import tool_definitions

pytestmark = pytest.mark.live

MAX_COST_USD = 1.0

Trace = Callable[[Provider, ModelConfig], Provider]


class Verdict(BaseModel):
    supported: bool
    missing_detail: str | None


@pytest.fixture(scope="module")
def langfuse(request: pytest.FixtureRequest) -> Iterator[Langfuse | None]:
    try:
        client = open_langfuse(ProspectorSettings(), "live-tests")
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


@pytest.fixture(autouse=True)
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
        yield lambda provider, models: TracedProvider(provider, models, langfuse)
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


@pytest.fixture
def diners_config() -> ResolvedConfig:
    """Loaded before `chosen_models` changes the settings, which the fixture config cannot meet."""
    return load_config("diners", FIXTURE_CONFIG)


@pytest.fixture
def services(
    tmp_path: Path, diners_config: ResolvedConfig, chosen_models: ModelConfig, traced: Trace
) -> Services:
    """The fixture campaign and its made-up web pages, answered by the real models."""
    settings = ProspectorSettings()
    models = chosen_models
    if not api_key(models.provider, settings):
        pytest.fail(f"set the API key for {models.provider} in .env to run live tests")
    # Searching the real web for made-up businesses would find nothing.
    models.search_tool = None
    config = diners_config.model_copy(update={"models": models})
    sessions = make_sessions(tmp_path / "app.db")
    fake, web = dining_world()
    meter = CostMeter("command", MAX_COST_USD)
    return replace(
        make_services(sessions, fake, web, config=config),
        gateway=ModelGateway(
            traced(make_provider(models, settings), models), sessions, models, meter
        ),
    )


def test_a_web_search(tmp_path: Path, chosen_models: ModelConfig, traced: Trace) -> None:
    models = chosen_models
    settings = ProspectorSettings()
    if models.search_tool is None:
        pytest.skip("web search is off")
    searcher = models.search_tool.provider or models.provider
    if not api_key(searcher, settings):
        pytest.fail(f"set the API key for {searcher} in .env to run live tests")
    search_provider = make_search_provider(models, settings)
    gateway = ModelGateway(
        traced(make_provider(models, settings), models),
        make_sessions(tmp_path / "app.db"),
        models,
        CostMeter("command", MAX_COST_USD),
        traced(search_provider, models) if search_provider else None,
    )
    assert gateway.search("Overture Maps Foundation", "US", CallContext())


def test_a_structured_answer(services: Services) -> None:
    verdict = services.gateway.structured(
        "verify",
        "Source text: 'We opened in 2019.' Statement: 'It opened in 2019.' Is it supported? "
        "Set missing_detail to null if nothing is missing.",
        Verdict,
        CallContext(),
    )
    assert verdict.supported


def test_a_tool_round_trip(services: Services) -> None:
    tools = tool_definitions(web_search=False)
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": f"Fetch {GOOD} with fetch_page. Do nothing else yet."}
    ]
    first = services.gateway.turn("investigate", messages, tools, CallContext())
    assert "fetch_page" in [call["name"] for call in first.tool_calls()]
    results = [
        {"type": "tool_result", "tool_use_id": call["id"], "content": "The page is empty. Stop."}
        for call in first.tool_calls()
    ]
    messages += [
        {"role": "assistant", "content": first.content},
        {"role": "user", "content": results},
    ]
    second = services.gateway.turn("investigate", messages, tools, CallContext())
    assert second.stop_reason in ("end_turn", "tool_use")


def test_one_business_from_start_to_finish(services: Services, tmp_path: Path) -> None:
    with SqliteSaver.from_conn_string(str(tmp_path / "graph.db")) as saver:
        run_id = start_run(services, queue_url(services, GOOD, "Lunas Tacos"), force_brief=True)
        result = execute_run(services, build_graph(services, saver), run_id)
    with services.sessions() as session:
        calls = session.scalars(select(ModelCall)).all()
    # Which verdict it reaches is up to the model. That it reaches one is up to this code.
    assert result.status not in ("failed", "paused", "running")
    assert {"investigate", "grade"} <= {call.role for call in calls}
