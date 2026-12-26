"""The LangChain adapter, driven through Gemini's real client against a local transport."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx2
import pytest
from prospector_world import FIXTURE_CONFIG, dining_world, make_services, make_sessions
from pydantic import BaseModel

import prospector.llm.providers.langchain as langchain_module
from prospector.config import load_config
from prospector.discovery.report import DiscoveryReport
from prospector.discovery.search import discover_leads
from prospector.llm.costs import check_pricing
from prospector.llm.errors import (
    ModelCallError,
    ProviderAmbiguousError,
    ProviderRejectedError,
    ProviderSetupError,
)
from prospector.llm.gateway import CallContext
from prospector.llm.provider import ProviderRequest, Usage
from prospector.llm.providers.gemini import GEMINI
from prospector.llm.providers.langchain import Integration, LangChainProvider
from prospector.tools import tool_definitions
from prospector.utils.clock import utc_now

CONFIG_DIR = Path(__file__).parents[1] / "config"
Handler = Callable[[httpx2.Request], httpx2.Response]


class Answer(BaseModel):
    value: int | None


def request(**changes: Any) -> ProviderRequest:
    values: dict[str, Any] = {
        "role": "grade",
        "model": "gemini-3.5-flash-lite",
        "prompt_version": "v1",
        "system": "system",
        "messages": [{"role": "user", "content": "question"}],
        "max_tokens": 50,
    }
    return ProviderRequest(**(values | changes))


def gemini(handler: Handler, monkeypatch: pytest.MonkeyPatch) -> LangChainProvider:
    monkeypatch.setattr(langchain_module.time, "sleep", lambda seconds: None)
    return LangChainProvider(
        GEMINI, "test-key", max_attempts=2, client_args={"transport": httpx2.MockTransport(handler)}
    )


def answer(*parts: dict[str, Any], reason: str = "STOP") -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": reason}],
            "usageMetadata": {
                "promptTokenCount": 10,
                "cachedContentTokenCount": 4,
                "candidatesTokenCount": 3,
                "thoughtsTokenCount": 2,
                "totalTokenCount": 15,
            },
        },
    )


def test_a_structured_reply_is_converted_with_its_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    bodies: list[dict[str, Any]] = []

    def handler(sent: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(sent.content))
        return answer({"text": '{"value": 1}'})

    reply = gemini(handler, monkeypatch).send(
        request(output_schema=Answer.model_json_schema(), effort="max")
    )
    assert (reply.text(), reply.stop_reason) == ('{"value": 1}', "end_turn")
    assert reply.usage == Usage(input_tokens=6, output_tokens=5, cache_read_tokens=4)
    config = bodies[0]["generationConfig"]
    assert config["responseJsonSchema"]["required"] == ["value"]
    assert config["maxOutputTokens"] == 50
    assert config["thinkingConfig"]["thinking_level"] == "HIGH"
    assert bodies[0]["systemInstruction"]["parts"] == [{"text": "system"}]


def test_a_cut_off_reply_is_not_taken_for_a_finished_one(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = gemini(lambda sent: answer({"text": "{"}, reason="MAX_TOKENS"), monkeypatch)
    assert provider.send(request()).stop_reason == "max_tokens"


def test_tool_calls_survive_storage_with_their_signature(monkeypatch: pytest.MonkeyPatch) -> None:
    bodies: list[dict[str, Any]] = []
    call = {"functionCall": {"name": "fetch_page", "args": {"url": "u"}}, "thoughtSignature": "c2ln"}  # noqa: E501 # fmt: skip

    def handler(sent: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(sent.content))
        return answer(call) if len(bodies) == 1 else answer({"text": "Done."})

    provider = gemini(handler, monkeypatch)
    tools = tool_definitions(web_search=False)
    first = provider.send(request(tools=tools))
    [tool_call] = first.tool_calls()
    assert (tool_call["name"], tool_call["input"]) == ("fetch_page", {"url": "u"})
    names = [item["name"] for item in bodies[0]["tools"][0]["functionDeclarations"]]
    assert "fetch_page" in names and "web_search" not in names

    # The call log and the checkpoints both store the reply as JSON.
    result = {"type": "tool_result", "tool_use_id": tool_call["id"], "content": "the page"}
    messages = [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": json.loads(json.dumps(first.content))},
        {"role": "user", "content": [result]},
    ]
    second = provider.send(request(tools=tools, messages=messages))
    assert second.text() == "Done."
    _, replayed, answered = bodies[1]["contents"]
    assert replayed["parts"] == [call]
    response = answered["parts"][0]["functionResponse"]
    assert (response["name"], response["response"]) == ("fetch_page", {"output": "the page"})


def test_a_run_begun_with_another_provider_can_continue(monkeypatch: pytest.MonkeyPatch) -> None:
    bodies: list[dict[str, Any]] = []

    def handler(sent: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(sent.content))
        return answer({"text": "Done."})

    messages = [
        {"role": "user", "content": "question"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "hm", "signature": "s"},
                {"type": "tool_use", "id": "t1", "name": "fetch_page", "input": {"url": "u"}},
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "page"}],
        },
    ]
    assert gemini(handler, monkeypatch).send(request(messages=messages)).text() == "Done."
    assert bodies[0]["contents"][1]["parts"][0]["functionCall"]["name"] == "fetch_page"


def error_body(status: int, message: str) -> dict[str, Any]:
    return {"error": {"code": status, "message": message, "status": "X"}}


@pytest.mark.parametrize(
    ("status", "message", "error", "sent"),
    [
        (400, "bad schema", ProviderRejectedError, 1),
        (400, "API key not valid", ProviderSetupError, 1),
        (402, "pay", ProviderSetupError, 1),
        (403, "no", ProviderSetupError, 1),
        (404, "no", ProviderSetupError, 1),
        (408, "slow", ProviderAmbiguousError, 1),
        (413, "too long", ProviderRejectedError, 1),
        (429, "GenerateRequestsPerMinutePerProjectPerModel", ProviderRejectedError, 2),
        (429, "GenerateRequestsPerDayPerProjectPerModel-FreeTier", ProviderSetupError, 1),
        (503, "busy", ProviderRejectedError, 2),
    ],
)
def test_api_errors_are_sorted_by_what_to_do_next(
    status: int, message: str, error: type[Exception], sent: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        return httpx2.Response(status, json=error_body(status, message))

    with pytest.raises(error):
        gemini(handler, monkeypatch).send(request())
    assert len(calls) == sent


@pytest.mark.parametrize(
    ("failure", "error"),
    [
        (httpx2.ReadTimeout, ProviderAmbiguousError),
        (httpx2.RemoteProtocolError, ProviderAmbiguousError),
        (httpx2.ConnectError, ProviderRejectedError),
    ],
)
def test_a_lost_connection_is_never_retried(
    failure: type[httpx2.TransportError], error: type[Exception], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        raise failure("lost", request=request)

    with pytest.raises(error):
        gemini(handler, monkeypatch).send(request())
    assert len(calls) == 1


def test_an_unreadable_reply_may_have_been_billed(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ProviderAmbiguousError):
        gemini(lambda sent: httpx2.Response(200, text="<html>"), monkeypatch).send(request())


def test_a_model_that_cannot_be_opened_is_a_setup_problem() -> None:
    provider = LangChainProvider(Integration("no_such_provider"), "test-key")
    with pytest.raises(ProviderSetupError, match="no_such_provider"):
        provider.send(request())


def test_the_wait_follows_what_the_api_asks_for(monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[float] = []
    provider = gemini(
        lambda sent: httpx2.Response(429, json=error_body(429, "'retryDelay': '14.5s'")),
        monkeypatch,
    )
    monkeypatch.setattr(langchain_module.time, "sleep", waits.append)
    with pytest.raises(ProviderRejectedError):
        provider.send(request())
    assert waits == [14.5]


def test_without_a_search_tool_nothing_searches_the_web(tmp_path: Path) -> None:
    config = load_config("diners", FIXTURE_CONFIG)
    config.models.search_tool = None
    check_pricing(config.models, 10_000, utc_now().date())
    provider, web = dining_world()
    services = make_services(make_sessions(tmp_path / "app.db"), provider, web, config=config)
    report = DiscoveryReport()
    discover_leads(services, uuid4(), report)
    assert report.web_search_off
    with pytest.raises(ModelCallError, match="web search is off"):
        services.search("tacos", CallContext())
    assert provider.requests == []
