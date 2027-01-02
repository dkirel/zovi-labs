"""What the commands send to Langfuse, with the real services around a scripted model and web."""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from prospector_world import (
    DELIVERY,
    FIXTURE_CONFIG,
    GOOD,
    OWNED,
    FakeProvider,
    Web,
    dining_world,
    make_reference,
    make_sessions,
)
from typer.testing import CliRunner

from agents_common.llm.errors import ProviderSetupError
from agents_common.llm.gateway import CallContext
from agents_common.llm.provider import ProviderRequest
from agents_common.llm.redaction import REDACTED
from agents_common.llm.tracing import open_trace_session
from agents_common.web.fetch import Fetcher
from prospector.cli import app
from prospector.config import load_config
from prospector.db.models import Brand, Candidate
from prospector.db.queries import save_campaign
from prospector.nodes import Nodes
from prospector.services import open_services
from prospector.settings import ProspectorSettings
from prospector.state import ProspectorState
from prospector.status import add_candidate

SCREEN = ["screen", "--campaign", "diners", "--max-cost", "50"]
RUN = ["run", "--campaign", "diners", "--max-cost", "50"]
DRY_RUN = ["run", "--campaign", "diners", "--dry-run"]
CHECK = ["check", "--campaign", "diners"]


@pytest.fixture
def provider(clean_project: Path, monkeypatch: pytest.MonkeyPatch) -> FakeProvider:
    """A database with three businesses to screen, and a scripted model and web."""
    fake, web = dining_world()
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{clean_project / 'app.db'}")
    monkeypatch.setenv("PROSPECTOR_CONFIG_DIR", str(FIXTURE_CONFIG))
    monkeypatch.setenv("PROSPECTOR_PRICING_REVIEW_DAYS", "100000")
    monkeypatch.setenv("PROSPECTOR_CHECKPOINTER", "sqlite")
    monkeypatch.setenv("PROSPECTOR_SQLITE_CHECKPOINT_PATH", str(clean_project / "graph.db"))
    monkeypatch.delenv("PROSPECTOR_TRACING", raising=False)
    _replace_outside_world(fake, web, monkeypatch)
    sessions = make_sessions(clean_project / "app.db")
    with sessions.begin() as session:
        campaign = save_campaign(session, load_config("diners", FIXTURE_CONFIG))
        for name, url in (
            ("Lunas Tacos", GOOD),
            ("Chain Owned Grill", OWNED),
            ("Ghost Plate", DELIVERY),
        ):
            brand = Brand(name=name, primary_domain=httpx.URL(url).host, website=url)
            session.add(brand)
            session.flush()
            candidate: Candidate = add_candidate(session, campaign.id, brand.id, ["manual"])
            candidate.status = "resolved"
    return fake


def _replace_outside_world(fake: FakeProvider, web: Web, monkeypatch: pytest.MonkeyPatch) -> None:
    offline = partial(
        Fetcher,
        transport=httpx.MockTransport(web),
        resolver=lambda host: ["93.184.216.34"],
        sleep=lambda seconds: None,
    )
    monkeypatch.setattr("prospector.services.make_provider", lambda models, settings: fake)
    monkeypatch.setattr("prospector.services.Fetcher", offline)
    monkeypatch.setattr(
        "prospector.services.load_reference", lambda sessions, config: make_reference(config)
    )


def command(arguments: Sequence[str], exit_code: int = 0) -> str:
    result = CliRunner().invoke(app, list(arguments))
    assert result.exit_code == exit_code, result.output
    return result.output


def by_trace(spans: Sequence[ReadableSpan]) -> dict[str, list[ReadableSpan]]:
    """The spans of each trace, by the name of its root."""
    roots = {span.context.trace_id: span.name for span in spans if span.context and not span.parent}
    traces: dict[str, list[ReadableSpan]] = {}
    for span in spans:
        assert span.context
        traces.setdefault(roots[span.context.trace_id], []).append(span)
    return traces


def attribute(spans: Sequence[ReadableSpan], name: str) -> set[object]:
    return {cast(object, (span.attributes or {}).get(name)) for span in spans}


def test_each_command_is_a_session_and_each_business_a_trace(
    provider: FakeProvider, sent_traces: InMemorySpanExporter
) -> None:
    output = command(SCREEN)
    screened = sent_traces.get_finished_spans()
    assert [span.name for span in screened] == ["screen"] * 3
    [session_id] = attribute(screened, "session.id")
    assert f"Langfuse session: {session_id}\n" in output
    assert attribute(screened, "langfuse.environment") == {"prospector"}

    sent_traces.clear()
    provider.requests.clear()
    output = command(RUN)
    spans = sent_traces.get_finished_spans()
    [session_id] = attribute(spans, "session.id")
    assert f"Langfuse session: {session_id}\n" in output
    traces = by_trace(spans)
    assert traces.keys() == {"Lunas Tacos", "Chain Owned Grill"}
    for name, found in traces.items():
        assert attribute(found, "langfuse.trace.name") == {name}
        assert {"investigate", "verify", "grade"} <= {span.name for span in found}
    # Every model call is in one of them, once.
    assert len(spans) == len(provider.requests) + len(traces)


def test_a_provider_that_stops_the_command_still_leaves_its_trace(
    provider: FakeProvider, sent_traces: InMemorySpanExporter
) -> None:
    command(SCREEN)
    sent_traces.clear()

    def refuse(request: ProviderRequest) -> None:
        raise ProviderSetupError("the daily quota is used up")

    provider.before_send = refuse
    assert "Error: the daily quota is used up" in command([*RUN, "--concurrency", "1"], 1)
    [found] = by_trace(sent_traces.get_finished_spans()).values()
    assert attribute(found, "langfuse.observation.level") == {"ERROR"}


def test_a_spent_budget_still_sends_the_traces(
    provider: FakeProvider, sent_traces: InMemorySpanExporter
) -> None:
    command(SCREEN)
    sent_traces.clear()
    output = command([*RUN[:-1], "0.2", "--concurrency", "1"])
    assert "Stopped early: command budget reached" in output
    assert "investigate" in {span.name for span in sent_traces.get_finished_spans()}


def test_a_failed_investigation_shows_as_an_error_with_its_reason(
    provider: FakeProvider, sent_traces: InMemorySpanExporter
) -> None:
    command(SCREEN)
    sent_traces.clear()

    def break_verification(request: ProviderRequest) -> None:
        if request.role == "verify":
            raise ValueError("no usable answer")

    provider.before_send = break_verification
    command([*RUN, "--concurrency", "1"])
    roots = [span for span in sent_traces.get_finished_spans() if not span.parent]
    assert attribute(roots, "langfuse.observation.level") == {"ERROR"}
    assert attribute(roots, "langfuse.observation.status_message") == {
        "ValueError: no usable answer"
    }
    for root in roots:
        result = str((root.attributes or {})["langfuse.observation.output"])
        assert "ValueError: no usable answer" in result


def test_a_failure_after_the_outcome_is_still_an_error(
    provider: FakeProvider, sent_traces: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    command(SCREEN)
    sent_traces.clear()
    finish = Nodes.finish

    def finish_and_fail(self: Nodes, state: ProspectorState) -> dict[str, Any]:
        finish(self, state)
        raise OSError("disk full")

    monkeypatch.setattr(Nodes, "finish", finish_and_fail)
    command([*RUN, "--limit", "1"])
    [root] = [span for span in sent_traces.get_finished_spans() if not span.parent]
    attributes = root.attributes or {}
    assert json.loads(str(attributes["langfuse.observation.output"]))["status"] != "failed"
    assert attributes["langfuse.observation.level"] == "ERROR"
    assert attributes["langfuse.observation.status_message"] == "OSError: disk full"


def test_a_stored_failure_never_sends_a_secret(
    provider: FakeProvider, sent_traces: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-google")
    password = "fake-proxy"
    proxy = f"http://user:{password}@proxy.invalid"
    monkeypatch.setenv("PROSPECTOR_FETCH_PROXY", proxy)
    command(SCREEN)
    sent_traces.clear()

    def leak(request: ProviderRequest) -> None:
        if request.role == "verify":
            raise ValueError(f"refused fake-google through {proxy}")

    provider.before_send = leak
    command([*RUN, "--limit", "1"])
    spans = sent_traces.get_finished_spans()
    [root] = [span for span in spans if not span.parent]
    reason = f"ValueError: refused {REDACTED} through http://user:{REDACTED}@proxy.invalid"
    assert (root.attributes or {})["langfuse.observation.status_message"] == reason
    assert reason in str((root.attributes or {})["langfuse.observation.output"])
    assert not [span.name for span in spans if "fake-" in span.to_json()]


def test_without_keys_a_command_works_and_says_it_is_not_traced(provider: FakeProvider) -> None:
    assert "Not traced: no Langfuse keys in .env" in command(SCREEN)
    assert provider.requests
    assert "Tracing: on, but nothing is traced: no Langfuse keys in .env" in command(CHECK)


@pytest.mark.parametrize(
    ("secret", "message"), [("", "set both"), ("sk-wrong", "could not sign in to Langfuse")]
)
@pytest.mark.parametrize("arguments", [SCREEN, RUN, CHECK])
def test_wrong_keys_stop_a_command_before_any_call(
    arguments: list[str],
    secret: str,
    message: str,
    provider: FakeProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-wrong")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", secret)
    # Nothing listens there.
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://127.0.0.1:1")
    last = command(arguments, 1).splitlines()[-1]
    assert last.startswith("Error: ")
    assert message in last
    assert not provider.requests


def test_when_off_nothing_connects_to_langfuse(
    provider: FakeProvider, sent_traces: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    _refuse_connections(monkeypatch)
    monkeypatch.setenv("PROSPECTOR_TRACING", "false")
    assert "Langfuse" not in command(SCREEN) + command(RUN)
    assert provider.requests
    assert "Tracing: off" in command(CHECK)


def test_commands_without_model_calls_do_not_connect(
    provider: FakeProvider, sent_traces: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    _refuse_connections(monkeypatch)
    for arguments in (DRY_RUN, ["calls"], ["report", "--campaign", "diners"]):
        assert "Langfuse" not in command(arguments)


def test_check_signs_in_and_sends_nothing(
    provider: FakeProvider, sent_traces: InMemorySpanExporter
) -> None:
    assert "Tracing: on, signed in to Langfuse at https://us.cloud.langfuse.com" in command(CHECK)
    assert not provider.requests
    assert not sent_traces.get_finished_spans()


def test_a_separate_search_provider_is_traced(
    provider: FakeProvider, sent_traces: InMemorySpanExporter, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The fixture config has no search profile, the committed one has.
    monkeypatch.delenv("PROSPECTOR_CONFIG_DIR")
    monkeypatch.setenv("PROSPECTOR_WEB_SEARCH", "tavily")
    searcher = FakeProvider({})
    monkeypatch.setattr(
        "prospector.services.make_search_provider", lambda models, settings: searcher
    )
    settings = ProspectorSettings()
    with open_trace_session(settings, "prospector", enabled=True, tell=print) as tracing:
        open_services("v1", 1, tracing).search("tacos", CallContext())
    [span] = sent_traces.get_finished_spans()
    assert (span.name, len(searcher.requests)) == ("search", 1)


def _refuse_connections(monkeypatch: pytest.MonkeyPatch) -> None:
    def connect(**options: object) -> None:
        raise AssertionError("connected to Langfuse")

    monkeypatch.setattr("agents_common.llm.tracing.Langfuse", connect)
