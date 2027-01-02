"""Langfuse tracing, with an exporter that keeps the spans in memory."""

from __future__ import annotations

import json
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, cast

import pytest
from langfuse import Langfuse
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agents_common.llm.config import ModelConfig
from agents_common.llm.costs import usage_cost
from agents_common.llm.errors import ProviderRejectedError
from agents_common.llm.provider import ORIGINAL_MESSAGE, ProviderReply, ProviderRequest, Usage
from agents_common.llm.tracing import (
    TracedProvider,
    TraceSession,
    TraceSummary,
    open_langfuse,
    open_trace_session,
)
from agents_common.settings import AgentSettings

USAGE = Usage(input_tokens=100, output_tokens=20, cache_read_tokens=5)
REPLY = ProviderReply(
    [{"type": "text", "text": "hello"}, {"type": ORIGINAL_MESSAGE, "message": {}}],
    "end_turn",
    USAGE,
)


class OneAnswer:
    def __init__(self, answer: ProviderReply | Exception) -> None:
        self.answer = answer

    def send(self, request: ProviderRequest) -> ProviderReply:
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def connect(name: str) -> tuple[Langfuse, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    # The SDK keeps one client for each public key, so every test needs its own.
    langfuse = Langfuse(
        public_key=f"pk-{name}",
        secret_key="sk",
        base_url="http://localhost:1",
        span_exporter=exporter,
        tracer_provider=TracerProvider(),
    )
    return langfuse, exporter


def grade(models: ModelConfig, content: str = "Grade this.") -> ProviderRequest:
    return ProviderRequest(
        role="grade",
        model=models.roles["grade"],
        prompt_version="3",
        system="Be fair.",
        messages=[{"role": "user", "content": content}],
        max_tokens=50,
    )


def send(
    answer: ProviderReply | Exception, models: ModelConfig, name: str
) -> tuple[ProviderReply | Exception, dict[str, Any]]:
    """Send one traced request, and return its result and what Langfuse would get."""
    langfuse, exporter = connect(name)
    result: ProviderReply | Exception
    try:
        result = TracedProvider(OneAnswer(answer), models, langfuse).send(grade(models))
    except Exception as error:
        result = error
    langfuse.flush()
    (span,) = exporter.get_finished_spans()
    return result, {"name": span.name, **(span.attributes or {})}


def test_a_call_is_recorded_with_its_tokens_and_cost(models: ModelConfig) -> None:
    result, sent = send(REPLY, models, "ok")

    assert result is REPLY
    assert (sent["name"], sent["langfuse.observation.type"]) == ("grade", "generation")
    assert sent["langfuse.observation.model.name"] == models.roles["grade"]
    assert json.loads(sent["langfuse.observation.input"]) == {
        "system": "Be fair.",
        "messages": [{"role": "user", "content": "Grade this."}],
    }
    assert json.loads(sent["langfuse.observation.output"]) == [{"type": "text", "text": "hello"}]
    usage = json.loads(sent["langfuse.observation.usage_details"])
    assert (usage["input"], usage["output"], usage["cache_read_input_tokens"]) == (100, 20, 5)
    cost = json.loads(sent["langfuse.observation.cost_details"])["total"]
    assert cost == pytest.approx(usage_cost(models, models.roles["grade"], USAGE))


def test_a_failed_call_is_recorded_and_still_raised(models: ModelConfig) -> None:
    error = ProviderRejectedError("too busy")
    result, sent = send(error, models, "failed")

    assert result is error
    assert sent["langfuse.observation.level"] == "ERROR"
    assert "too busy" in sent["langfuse.observation.status_message"]


LAST = ProviderReply([{"type": "text", "text": "bye"}], "end_turn", USAGE)
BUSY = ProviderRejectedError("too busy")
BUSY_OUTPUT = {"error": "ProviderRejectedError: too busy"}


@pytest.mark.parametrize(
    ("name", "answers", "output"),
    [
        ("replies", [REPLY, LAST], LAST.content),
        ("only-error", [BUSY], BUSY_OUTPUT),
        ("error-last", [REPLY, BUSY], BUSY_OUTPUT),
        ("error-first", [BUSY, LAST], LAST.content),
    ],
)
def test_a_trace_shows_its_first_request_and_last_result(
    name: str, answers: list[ProviderReply | Exception], output: Any, models: ModelConfig
) -> None:
    langfuse, exporter = connect(f"summary-{name}")
    with langfuse.start_as_current_observation(name="a_test") as root:
        summary = TraceSummary(root)
        for number, answer in enumerate(answers):
            provider = summary.of(TracedProvider(OneAnswer(answer), models, langfuse))
            request = grade(models, f"Request {number}")
            if isinstance(answer, Exception):
                with pytest.raises(ProviderRejectedError):
                    provider.send(request)
            else:
                assert provider.send(request) is answer
    langfuse.flush()

    spans = {span.name: span for span in exporter.get_finished_spans()}
    sent = {key: str(value) for key, value in (spans["a_test"].attributes or {}).items()}
    assert json.loads(sent["langfuse.observation.input"]) == [
        {"role": "user", "content": "Request 0"}
    ]
    assert json.loads(sent["langfuse.observation.output"]) == output
    assert spans["grade"].parent == spans["a_test"].context


@pytest.mark.parametrize(("public", "secret"), [("pk", ""), ("", "sk")])
def test_langfuse_needs_both_keys_or_neither(
    public: str, secret: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")
    assert open_langfuse(AgentSettings(), "test") is None

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", public)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", secret)
    with pytest.raises(RuntimeError, match="set both"):
        open_langfuse(AgentSettings(), "test")


def test_a_session_groups_calls_from_worker_threads(
    sent_traces: InMemorySpanExporter, models: ModelConfig
) -> None:
    told: list[str] = []

    def research(session: TraceSession, name: str) -> None:
        provider = session.wrap(OneAnswer(REPLY), models)
        with session.trace(name, {"business": name}) as store_result:
            provider.send(grade(models))
            provider.send(grade(models))
            store_result({"status": "done"})

    with (
        open_trace_session(AgentSettings(), "test", enabled=True, tell=told.append) as session,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        jobs: list[Future[Any]] = [
            pool.submit(research, session, name) for name in ("Café", "B" * 300)
        ]
        jobs.append(pool.submit(session.wrap(OneAnswer(REPLY), models).send, grade(models)))
        for job in jobs:
            job.result()

    spans = sent_traces.get_finished_spans()
    session_id = told[0].removeprefix("Langfuse session: ")
    assert session_id.startswith("test-")
    assert {cast(object, (span.attributes or {}).get("session.id")) for span in spans} == {
        session_id
    }
    assert {
        cast(object, (span.attributes or {}).get("langfuse.environment")) for span in spans
    } == {"test"}
    traces: dict[int, list[str]] = {}
    for span in spans:
        assert span.context
        traces.setdefault(span.context.trace_id, []).append(span.name)
    # The call outside a trace has its own.
    assert sorted(sorted(names) for names in traces.values()) == [
        sorted(["B" * 200, "grade", "grade"]),
        sorted(["Café", "grade", "grade"]),
        ["grade"],
    ]
    root = {span.name: span.attributes or {} for span in spans}["Café"]
    assert root["langfuse.trace.name"] == "Café"
    assert json.loads(str(root["langfuse.observation.input"])) == {"business": "Café"}
    assert json.loads(str(root["langfuse.observation.output"])) == {"status": "done"}


def test_a_session_is_sent_when_the_command_fails(
    sent_traces: InMemorySpanExporter, models: ModelConfig
) -> None:
    with (
        pytest.raises(ProviderRejectedError),
        open_trace_session(AgentSettings(), "test", enabled=True, tell=print) as session,
        session.trace("A business"),
    ):
        session.wrap(OneAnswer(BUSY), models).send(grade(models))
    spans = {span.name: span.attributes or {} for span in sent_traces.get_finished_spans()}
    assert spans.keys() == {"A business", "grade"}
    assert spans["A business"]["langfuse.observation.level"] == "ERROR"


@pytest.mark.parametrize(
    ("enabled", "told"), [(False, []), (True, ["Not traced: no Langfuse keys in .env"])]
)
def test_a_session_that_is_off_or_has_no_keys_changes_nothing(
    enabled: bool, told: list[str], models: ModelConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def connect(**options: Any) -> Langfuse:
        raise AssertionError("connected to Langfuse")

    monkeypatch.setattr("agents_common.llm.tracing.Langfuse", connect)
    if not enabled:
        monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    lines: list[str] = []
    provider = OneAnswer(REPLY)
    with open_trace_session(AgentSettings(), "test", enabled=enabled, tell=lines.append) as session:
        assert session.wrap(provider, models) is provider
        with session.trace("A business") as store_result:
            store_result("done")
    assert lines == told


def test_an_error_never_sends_a_secret(
    sent_traces: InMemorySpanExporter, models: ModelConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-anthropic")
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-google")
    monkeypatch.setenv("TAVILY_API_KEY", "fake-tavily")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "fake-langfuse")
    password = "fake%40db"
    monkeypatch.setenv("DATABASE_URL", f"postgresql://user:{password}@localhost/zovi")
    message = "fake-anthropic fake-google fake-tavily fake-langfuse fake%40db fake@db"
    with (
        pytest.raises(ProviderRejectedError),
        open_trace_session(AgentSettings(), "test", enabled=True, tell=print) as session,
        session.trace(message, {"business": message}) as store_result,
    ):
        store_result({"stop_reason": message}, error=message)
        session.wrap(OneAnswer(ProviderRejectedError(message)), models).send(grade(models, message))
    spans = sent_traces.get_finished_spans()
    assert len(spans) == 2
    for span in spans:
        assert span.events
        assert span.status.description
        assert "fake" not in span.to_json()
        assert "[secret]" in span.to_json()


def test_keys_that_do_not_work_are_reported_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The real sign-in, at an address on this machine where nothing listens."""
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-wrong")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-wrong")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://127.0.0.1:1")
    with pytest.raises(RuntimeError, match="could not sign in to Langfuse at http://127.0.0.1:1"):
        open_langfuse(AgentSettings(), "test")
    assert not [record for record in caplog.records if record.name.startswith("langfuse")]
