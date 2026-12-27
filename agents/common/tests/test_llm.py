"""The model gateway: validation, cost limits, reuse and the provider's errors."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date
from typing import Any
from uuid import uuid4

import httpx2
import pytest
from common_world import PROMPTS, ModelCall
from pydantic import BaseModel
from sqlalchemy import select

from agents_common.db import SessionFactory
from agents_common.llm.call_log import CallLog, request_key
from agents_common.llm.config import ModelConfig
from agents_common.llm.costs import CostMeter, check_pricing
from agents_common.llm.errors import (
    BudgetExceededError,
    IndeterminateCallError,
    InvalidAnswerError,
    ModelCallError,
    PricingError,
    ProviderAmbiguousError,
    ProviderBusyError,
    ProviderRejectedError,
    ProviderSetupError,
)
from agents_common.llm.gateway import CallContext, ModelGateway
from agents_common.llm.provider import (
    ProviderReply,
    ProviderRequest,
    SearchHit,
    SearchRequest,
    Usage,
)
from agents_common.llm.providers.anthropic import AnthropicClient
from agents_common.llm.providers.pacing import PacedClient
from agents_common.llm.providers.retrying import RetryingClient
from agents_common.utils.text import sha256_hex


class Answer(BaseModel):
    value: int


class Provider:
    """Plays back a list of replies and errors."""

    def __init__(self, *steps: str | BaseException) -> None:
        self.steps = list(steps)
        self.requests: list[ProviderRequest] = []

    def send(self, request: ProviderRequest) -> ProviderReply:
        self.requests.append(request)
        step = self.steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
        return ProviderReply([{"type": "text", "text": step}], "end_turn", usage)


def ask(gateway: ModelGateway, content: str = "question") -> Answer:
    return gateway.structured("grade", content, Answer, CallContext())


def test_calls_are_logged_with_cost_and_reused(
    models: ModelConfig, log: CallLog, sessions: SessionFactory
) -> None:
    provider = Provider('{"value": 1}')
    gateway = ModelGateway(provider, log, PROMPTS, models, CostMeter("command", 100))
    assert ask(gateway).value == ask(gateway).value == 1
    assert len(provider.requests) == 1

    price = models.prices[models.roles["grade"]]
    expected = (price.input_usd_per_million or 0) + (price.output_usd_per_million or 0)
    assert gateway.meter.spent_usd == pytest.approx(expected)
    with sessions() as session:
        row = session.scalars(select(ModelCall)).one()
    assert (row.status, row.role) == ("completed", "grade")
    assert row.cost_usd == pytest.approx(expected)


def test_invalid_answers_get_one_corrected_retry(models: ModelConfig, log: CallLog) -> None:
    provider = Provider("not json", '{"value": 2}')
    gateway = ModelGateway(provider, log, PROMPTS, models, CostMeter("command", 100))
    assert ask(gateway).value == 2
    assert "rejected" in provider.requests[1].messages[0]["content"]

    gateway = ModelGateway(Provider("no", "no"), log, PROMPTS, models, CostMeter("command", 100))
    with pytest.raises(ModelCallError, match="no valid response"):
        ask(gateway, "another")


def test_two_invalid_answers_do_not_block_a_later_retry(
    models: ModelConfig, log: CallLog, sessions: SessionFactory
) -> None:
    provider = Provider("no", "no", '{"value": 4}')
    gateway = ModelGateway(provider, log, PROMPTS, models, CostMeter("command", 100))
    with pytest.raises(InvalidAnswerError):
        ask(gateway)
    assert ask(gateway).value == 4
    assert len(provider.requests) == 3
    # What the discarded answers cost still counts.
    with sessions() as session:
        stored = sum(session.scalars(select(ModelCall.cost_usd)))
    assert stored == pytest.approx(gateway.meter.spent_usd)


def test_a_released_call_that_is_cut_off_waits_for_the_operator(
    models: ModelConfig, log: CallLog
) -> None:
    provider = Provider("no", "no", ProviderAmbiguousError("lost"))
    gateway = ModelGateway(provider, log, PROMPTS, models, CostMeter("command", 100))
    with pytest.raises(InvalidAnswerError):
        ask(gateway)
    for _ in range(2):
        with pytest.raises(IndeterminateCallError):
            ask(gateway)
    assert len(provider.requests) == 3


def test_a_call_that_could_break_the_limit_is_not_sent(models: ModelConfig, log: CallLog) -> None:
    provider = Provider()
    gateway = ModelGateway(provider, log, PROMPTS, models, CostMeter("command", 0.0001))
    with pytest.raises(BudgetExceededError):
        ask(gateway)
    assert provider.requests == []


def test_possibly_billed_calls_wait_for_the_operator(models: ModelConfig, log: CallLog) -> None:
    provider = Provider(ProviderAmbiguousError("lost"))
    gateway = ModelGateway(provider, log, PROMPTS, models, CostMeter("command", 100))
    for _ in range(2):
        with pytest.raises(IndeterminateCallError):
            ask(gateway)
    assert len(provider.requests) == 1
    # The cost is unknown, so the limit counts the most it could have been.
    assert gateway.meter.spent_usd > 0


@pytest.mark.parametrize("cut_off", [ProviderAmbiguousError("lost"), KeyboardInterrupt()])
def test_a_resumed_run_counts_what_a_cut_off_call_may_have_cost(
    cut_off: BaseException, models: ModelConfig, log: CallLog
) -> None:
    run_id = uuid4()
    provider = Provider(cut_off, '{"value": 1}')
    gateway = ModelGateway(provider, log, PROMPTS, models, CostMeter("command", 100))
    context = CallContext(run_id=run_id)
    with pytest.raises((IndeterminateCallError, KeyboardInterrupt)):
        gateway.structured("grade", "question", Answer, context)
    lost = log.spent(run_id)
    assert lost > 0

    # Sending it again is paid for on top.
    [waiting] = log.waiting()
    log.allow_retry(waiting.request_key)
    gateway.structured("grade", "question", Answer, context)
    price = models.prices[models.roles["grade"]]
    answer = (price.input_usd_per_million or 0) + (price.output_usd_per_million or 0)
    assert log.spent(run_id) == pytest.approx(lost + answer)


def test_two_commands_with_the_same_call_pay_for_it_once(models: ModelConfig, log: CallLog) -> None:
    sent, answer = threading.Event(), threading.Event()

    class Slow(Provider):
        def send(self, request: ProviderRequest) -> ProviderReply:
            sent.set()
            assert answer.wait(5)
            return super().send(request)

    # Two gateways share nothing but the database.
    first, second = (
        ModelGateway(provider, log, PROMPTS, models, CostMeter("command", 100))
        for provider in (Slow('{"value": 1}'), Provider())
    )
    with ThreadPoolExecutor() as pool:
        one = pool.submit(ask, first)
        assert sent.wait(5)
        two = pool.submit(ask, second)
        answer.set()
        assert one.result().value == two.result().value == 1
    assert log.waiting() == []


@pytest.mark.parametrize("error", [ProviderRejectedError("busy"), ProviderSetupError("key")])
def test_calls_that_never_ran_can_be_sent_again(
    error: Exception, models: ModelConfig, log: CallLog
) -> None:
    provider = Provider(error, '{"value": 3}')
    gateway = ModelGateway(provider, log, PROMPTS, models, CostMeter("command", 100))
    run_id = uuid4()
    with pytest.raises(type(error)):
        gateway.structured("grade", "question", Answer, CallContext(run_id=run_id))
    assert gateway.meter.spent_usd == log.spent(run_id) == 0
    assert ask(gateway).value == 3


def test_an_operator_can_allow_a_retry(models: ModelConfig, log: CallLog) -> None:
    provider = Provider(ProviderAmbiguousError("lost"), '{"value": 5}')
    gateway = ModelGateway(provider, log, PROMPTS, models, CostMeter("command", 100))
    with pytest.raises(IndeterminateCallError):
        ask(gateway)
    with pytest.raises(IndeterminateCallError, match="see `some-agent calls`"):
        ask(gateway)
    [waiting] = log.waiting()
    with pytest.raises(ValueError, match="no single waiting call"):
        log.allow_retry("0")
    log.allow_retry(waiting.request_key[:12])
    assert log.waiting() == []
    assert ask(gateway).value == 5


def test_the_cost_of_a_run_is_read_back_by_stage(models: ModelConfig, log: CallLog) -> None:
    provider = Provider('{"value": 1}', '{"value": 2}')
    gateway = ModelGateway(provider, log, PROMPTS, models, CostMeter("command", 100))
    run_id = uuid4()
    for stage in ("first", "second"):
        gateway.structured("grade", stage, Answer, CallContext(run_id=run_id, stage=stage))
    total = log.spent(run_id)
    assert total == pytest.approx(gateway.meter.spent_usd)
    assert log.spent(run_id, "first") == pytest.approx(total / 2)
    assert log.spent(uuid4()) == 0


def test_old_or_missing_prices_stop_paid_work(models: ModelConfig) -> None:
    check_pricing(models, 30, date(2026, 11, 15))
    with pytest.raises(PricingError, match="older"):
        check_pricing(models, 30, date(2027, 6, 1))
    models.prices.pop(models.roles["grade"])
    with pytest.raises(PricingError, match="not set"):
        check_pricing(models, 30, date(2026, 11, 15))


def anthropic_provider(handler: Callable[[httpx2.Request], httpx2.Response]) -> RetryingClient:
    provider = AnthropicClient("test-key")
    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    provider._client = provider._client.with_options(http_client=client)
    return RetryingClient(provider, 2, lambda seconds: None)


REQUEST = ProviderRequest("grade", "some-model", "v1", "system", [{"role": "user", "content": "x"}], 10)  # noqa: E501 # fmt: skip


@pytest.mark.parametrize(
    ("status", "error", "sent"),
    [
        (401, ProviderSetupError, 1),
        (404, ProviderSetupError, 1),
        (400, ProviderRejectedError, 1),
        (429, ProviderRejectedError, 2),
        (529, ProviderRejectedError, 2),
    ],
)
def test_api_errors_are_sorted_by_what_to_do_next(
    status: int, error: type[Exception], sent: int
) -> None:
    calls: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        return httpx2.Response(status, json={"type": "error", "error": {"message": "no"}})

    with pytest.raises(error):
        anthropic_provider(handler).send(REQUEST)
    assert len(calls) == sent


def test_retries_count_against_the_quota() -> None:
    class Busy:
        def send(self, request: ProviderRequest) -> ProviderReply:
            raise ProviderBusyError("busy")

    class Paced(PacedClient):
        sent = 0

        def send(self, request: ProviderRequest) -> ProviderReply:
            self.sent += 1
            return super().send(request)

    waits: list[float] = []
    paced = Paced(Busy(), 60_000)
    with pytest.raises(ProviderBusyError):
        RetryingClient(paced, 4, waits.append).send(REQUEST)
    assert (paced.sent, waits) == (4, [2, 4, 8])


def test_a_timeout_is_never_retried() -> None:
    calls: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        raise httpx2.ReadTimeout("slow", request=request)

    with pytest.raises(ProviderAmbiguousError):
        anthropic_provider(handler).send(REQUEST)
    assert len(calls) == 1


def test_a_reply_is_converted_with_its_usage() -> None:
    body: dict[str, Any] = {
        "id": "m", "type": "message", "role": "assistant", "model": "some-model",
        "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 5, "output_tokens": 6, "cache_read_input_tokens": 7,
                  "server_tool_use": {"web_search_requests": 1, "web_fetch_requests": 0}},
    }  # fmt: skip
    provider = anthropic_provider(lambda request: httpx2.Response(200, json=body))
    reply = provider.send(REQUEST)
    assert reply.text() == "hi"
    assert reply.usage == Usage(5, 6, 7, 0, 1)


def test_a_web_search_returns_plain_links() -> None:
    sent: list[dict[str, Any]] = []
    result = {"type": "web_search_result", "url": "https://a.com/", "title": "A", "page_age": None,
              "encrypted_content": "x"}  # fmt: skip
    body: dict[str, Any] = {
        "id": "m", "type": "message", "role": "assistant", "model": "some-model",
        "content": [
            {"type": "web_search_tool_result", "tool_use_id": "s", "content": [result, result]}
        ],
        "stop_reason": "end_turn", "stop_sequence": None,
        "usage": {"input_tokens": 5, "output_tokens": 6},
    }  # fmt: skip

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json=body)

    request = replace(REQUEST, search=SearchRequest("web_search_1", "US"))
    reply = anthropic_provider(handler).send(request)
    assert reply.search_hits() == [SearchHit("https://a.com/", "A")]
    [tool] = sent[0]["tools"]
    assert (tool["type"], tool["max_uses"]) == ("web_search_1", 1)


def test_unused_request_fields_do_not_change_the_key() -> None:
    """A new optional field must not make every stored call look unsent."""
    body = {"role": "grade", "model": "some-model", "prompt_version": "v1", "system": "system",
            "messages": [{"role": "user", "content": "x"}], "max_tokens": 10, "scope": "s",
    }  # fmt: skip
    assert request_key(REQUEST, "s") == sha256_hex(json.dumps(body, sort_keys=True))
    native = replace(REQUEST, search=SearchRequest("web_search_1", "US"))
    searching = {**body, "search": {"tool_version": "web_search_1", "country": "US"}}
    assert request_key(native, "s") == sha256_hex(json.dumps(searching, sort_keys=True))
    assert request_key(replace(REQUEST, effort="low"), "s") != request_key(REQUEST, "s")
