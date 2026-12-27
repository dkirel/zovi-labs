"""Web search through Tavily, whichever model provider is used."""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest
from common_world import PROMPTS, ModelCall
from sqlalchemy import select

from agents_common.db import SessionFactory
from agents_common.llm.call_log import CallLog
from agents_common.llm.config import ModelConfig, SearchToolConfig
from agents_common.llm.costs import CostMeter
from agents_common.llm.errors import (
    BudgetExceededError,
    IndeterminateCallError,
    ModelCallError,
    ProviderAmbiguousError,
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
from agents_common.llm.providers import make_search_provider
from agents_common.llm.providers.tavily import TavilyClient
from agents_common.settings import AgentSettings

REQUEST = ProviderRequest(
    "search", "tavily", "none", "", [{"role": "user", "content": "tacos Austin"}], 0,
    search=SearchRequest("basic", None),
)  # fmt: skip
RESULTS = {
    "results": [
        {
            "url": "https://a.com/",
            "title": "A",
            "content": "text",
            "score": 0.9,
            "published_date": "Tue, 11 Mar 2025 17:00:00 GMT",
        },
        {"url": "https://www.yelp.com/biz/a", "title": "A on Yelp", "content": "", "score": 0.8},
    ]
}
PRICE = 0.008


class Api:
    """Answers with fixed steps, and records what was sent."""

    def __init__(self, *steps: httpx.Response | Exception) -> None:
        self.steps = list(steps)
        self.sent: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.sent.append(request)
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


class NoModel:
    """A search provider replaces the model, so nothing may be sent to one."""

    def send(self, request: ProviderRequest) -> ProviderReply:
        raise AssertionError(f"sent to a model: {request}")


def client(handler: Callable[[httpx.Request], httpx.Response]) -> TavilyClient:
    return TavilyClient("test-key", max_attempts=2, transport=httpx.MockTransport(handler))


@pytest.fixture
def searching(models: ModelConfig) -> ModelConfig:
    """A search provider needs no model for the search role."""
    models.search_tool = SearchToolConfig(
        provider="tavily",
        version="basic",
        country_names={"US": "united states"},
        price_usd_per_request=PRICE,
        source_url="x",
    )
    del models.roles["search"]
    return models


def gateway(models: ModelConfig, log: CallLog, api: Api, limit: float = 1) -> ModelGateway:
    meter = CostMeter("command", limit)
    return ModelGateway(NoModel(), log, PROMPTS, models, meter, client(api))


def test_a_search_sends_the_query_and_returns_links() -> None:
    api = Api(httpx.Response(200, json=RESULTS))
    reply = client(api).send(REQUEST)
    assert reply.search_hits() == [
        SearchHit("https://a.com/", "A", "Tue, 11 Mar 2025 17:00:00 GMT"),
        SearchHit("https://www.yelp.com/biz/a", "A on Yelp"),
    ]
    assert reply.usage == Usage(web_search_requests=1)
    [sent] = api.sent
    assert sent.headers["Authorization"] == "Bearer test-key"
    body = json.loads(sent.content)
    assert (body["query"], body["search_depth"]) == ("tacos Austin", "basic")
    assert not {"country", "exclude_domains"} & set(body)
    # Without this, results carry no dates.
    assert body["include_published_date"] is True


@pytest.mark.parametrize(
    ("status", "error", "message", "sent"),
    [
        (401, ProviderSetupError, "API key", 1),
        (432, ProviderSetupError, "used up", 1),
        (433, ProviderSetupError, "used up", 1),
        (400, ProviderRejectedError, "400", 1),
        (429, ProviderRejectedError, "429", 2),
        (500, ProviderRejectedError, "500", 2),
    ],
)
def test_api_errors_are_sorted_by_what_to_do_next(
    status: int,
    error: type[Exception],
    message: str,
    sent: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("agents_common.llm.providers.tavily.time.sleep", lambda seconds: None)
    api = Api(*[httpx.Response(status, json={"detail": {"error": "no"}}) for _ in range(sent)])
    with pytest.raises(error, match=message):
        client(api).send(REQUEST)
    assert len(api.sent) == sent


@pytest.mark.parametrize(
    ("step", "error"),
    [
        (httpx.ConnectError("down"), ProviderRejectedError),
        (httpx.ReadTimeout("slow"), ProviderAmbiguousError),
        (httpx.Response(200, text="not json"), ProviderAmbiguousError),
        (httpx.Response(200, json={"results": None}), ProviderAmbiguousError),
    ],
)
def test_possibly_billed_searches_are_told_apart(
    step: httpx.Response | Exception, error: type[Exception]
) -> None:
    api = Api(step)
    with pytest.raises(error):
        client(api).send(REQUEST)
    assert len(api.sent) == 1


def test_a_missing_key_is_a_setup_problem() -> None:
    with pytest.raises(ProviderSetupError, match="TAVILY_API_KEY"):
        TavilyClient(None).send(REQUEST)


def test_a_search_is_logged_priced_and_reused(
    searching: ModelConfig, log: CallLog, sessions: SessionFactory
) -> None:
    api = Api(httpx.Response(200, json=RESULTS))
    searcher = gateway(searching, log, api)
    first = searcher.search("tacos Austin", "US", CallContext())
    assert searcher.search("tacos Austin", "US", CallContext()) == first
    assert len(api.sent) == 1
    assert searcher.meter.spent_usd == pytest.approx(PRICE)
    with sessions() as session:
        row = session.scalars(select(ModelCall)).one()
    assert (row.role, row.model, row.status) == ("search", "tavily", "completed")
    assert (row.web_search_requests, row.cost_usd) == (1, pytest.approx(PRICE))


def test_a_search_counts_against_the_spending_limit(searching: ModelConfig, log: CallLog) -> None:
    api = Api()
    with pytest.raises(BudgetExceededError):
        gateway(searching, log, api, limit=PRICE / 2).search("tacos", "US", CallContext())
    assert api.sent == []


def test_a_search_that_was_cut_off_is_not_sent_again(searching: ModelConfig, log: CallLog) -> None:
    api = Api(httpx.ReadTimeout("slow"))
    searcher = gateway(searching, log, api)
    for _ in range(2):
        with pytest.raises(IndeterminateCallError):
            searcher.search("tacos", "US", CallContext())
    assert len(api.sent) == 1


def test_only_known_search_providers_are_opened(searching: ModelConfig) -> None:
    settings = AgentSettings()
    assert isinstance(make_search_provider(searching, settings), TavilyClient)
    assert searching.search_tool
    searching.search_tool.provider = "other"
    with pytest.raises(ValueError, match="unknown search provider"):
        make_search_provider(searching, settings)
    searching.search_tool = None
    assert make_search_provider(searching, settings) is None


def test_blocked_sites_and_the_country_reach_the_search(
    searching: ModelConfig, log: CallLog
) -> None:
    api = Api(httpx.Response(200, json=RESULTS))
    gateway(searching, log, api).search("tacos", "US", CallContext(), ["yelp.com"])
    body = json.loads(api.sent[0].content)
    assert (body["country"], body["exclude_domains"]) == ("united states", ["yelp.com"])


def test_without_a_search_tool_nothing_is_searched(models: ModelConfig, log: CallLog) -> None:
    models.search_tool = None
    api = Api()
    with pytest.raises(ModelCallError, match="web search is off"):
        gateway(models, log, api).search("tacos", "US", CallContext())
    assert api.sent == []
