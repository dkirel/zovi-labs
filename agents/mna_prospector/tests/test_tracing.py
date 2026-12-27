"""Langfuse tracing, with an exporter that keeps the spans in memory."""

from __future__ import annotations

import json
from typing import Any

import pytest
from langfuse import Langfuse
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from prospector_world import FIXTURE_CONFIG

from prospector.config import ModelConfig, load_config
from prospector.llm.costs import usage_cost
from prospector.llm.errors import ProviderRejectedError
from prospector.llm.provider import ORIGINAL_MESSAGE, ProviderReply, ProviderRequest, Usage
from prospector.llm.tracing import TracedProvider, open_langfuse
from prospector.settings import ProspectorSettings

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


@pytest.fixture
def models() -> ModelConfig:
    return load_config("diners", FIXTURE_CONFIG).models


def send(
    answer: ProviderReply | Exception, models: ModelConfig, name: str
) -> tuple[ProviderReply | Exception, dict[str, Any]]:
    """Send one traced request, and return its result and what Langfuse would get."""
    exporter = InMemorySpanExporter()
    # The SDK keeps one client for each public key, so every test needs its own.
    langfuse = Langfuse(
        public_key=f"pk-{name}",
        secret_key="sk",
        base_url="http://localhost:1",
        span_exporter=exporter,
        tracer_provider=TracerProvider(),
    )
    request = ProviderRequest(
        role="grade",
        model=models.roles["grade"],
        prompt_version="3",
        system="Be fair.",
        messages=[{"role": "user", "content": "Grade this."}],
        max_tokens=50,
    )
    result: ProviderReply | Exception
    try:
        result = TracedProvider(OneAnswer(answer), models, langfuse).send(request)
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


@pytest.mark.parametrize(("public", "secret"), [("pk", ""), ("", "sk")])
def test_langfuse_needs_both_keys_or_neither(
    public: str, secret: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")
    assert open_langfuse(ProspectorSettings(), "test") is None

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", public)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", secret)
    with pytest.raises(RuntimeError, match="set both"):
        open_langfuse(ProspectorSettings(), "test")
