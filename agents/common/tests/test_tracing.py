"""Langfuse tracing, with an exporter that keeps the spans in memory."""

from __future__ import annotations

import json
from typing import Any

import pytest
from langfuse import Langfuse
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agents_common.llm.config import ModelConfig
from agents_common.llm.costs import usage_cost
from agents_common.llm.errors import ProviderRejectedError
from agents_common.llm.provider import ORIGINAL_MESSAGE, ProviderReply, ProviderRequest, Usage
from agents_common.llm.tracing import TracedProvider, TraceSummary, open_langfuse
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
