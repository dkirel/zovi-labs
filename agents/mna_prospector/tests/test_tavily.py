"""Web search through Tavily, whichever model provider is used."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from langgraph.checkpoint.sqlite import SqliteSaver
from prospector_world import FIXTURE_CONFIG, GOOD, dining_world, make_services, make_sessions
from sqlalchemy import select

import prospector.llm.providers.tavily as tavily_module
from prospector.config import ResolvedConfig, SearchToolConfig, load_config
from prospector.db.models import ModelCall
from prospector.discovery.report import DiscoveryReport
from prospector.discovery.search import discover_leads
from prospector.graph import build_graph
from prospector.llm.costs import CostMeter
from prospector.llm.errors import (
    BudgetExceededError,
    IndeterminateCallError,
    ProviderAmbiguousError,
    ProviderRejectedError,
    ProviderSetupError,
)
from prospector.llm.gateway import CallContext, ModelGateway
from prospector.llm.provider import ProviderRequest, SearchHit, SearchRequest, Usage
from prospector.llm.providers import make_search_provider
from prospector.llm.providers.tavily import TavilyClient
from prospector.runner import execute_run, queue_url, start_run
from prospector.settings import ProspectorSettings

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


def client(handler: Callable[[httpx.Request], httpx.Response]) -> TavilyClient:
    return TavilyClient("test-key", max_attempts=2, transport=httpx.MockTransport(handler))


@pytest.fixture
def config() -> ResolvedConfig:
    config = load_config("diners", FIXTURE_CONFIG)
    config.models.search_tool = SearchToolConfig(
        provider="tavily",
        version="basic",
        country_names={"US": "united states"},
        price_usd_per_request=PRICE,
        source_url="x",
    )
    # A search provider needs no model for the search role.
    del config.models.roles["search"]
    return config


def gateway(config: ResolvedConfig, path: Path, api: Api, limit: float = 1) -> ModelGateway:
    models, _ = dining_world()
    meter = CostMeter("command", limit)
    return ModelGateway(models, make_sessions(path / "app.db"), config.models, meter, client(api))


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
    monkeypatch.setattr(tavily_module.time, "sleep", lambda seconds: None)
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


def test_a_search_is_logged_priced_and_reused(config: ResolvedConfig, tmp_path: Path) -> None:
    api = Api(httpx.Response(200, json=RESULTS))
    searcher = gateway(config, tmp_path, api)
    first = searcher.search("tacos Austin", "US", CallContext())
    assert searcher.search("tacos Austin", "US", CallContext()) == first
    assert len(api.sent) == 1
    assert searcher.meter.spent_usd == pytest.approx(PRICE)
    with make_sessions(tmp_path / "app.db")() as session:
        row = session.scalars(select(ModelCall)).one()
    assert (row.role, row.model, row.status) == ("search", "tavily", "completed")
    assert (row.web_search_requests, row.cost_usd) == (1, pytest.approx(PRICE))


def test_a_search_counts_against_the_spending_limit(config: ResolvedConfig, tmp_path: Path) -> None:
    api = Api()
    with pytest.raises(BudgetExceededError):
        gateway(config, tmp_path, api, limit=PRICE / 2).search("tacos", "US", CallContext())
    assert api.sent == []


def test_a_search_that_was_cut_off_is_not_sent_again(
    config: ResolvedConfig, tmp_path: Path
) -> None:
    api = Api(httpx.ReadTimeout("slow"))
    searcher = gateway(config, tmp_path, api)
    for _ in range(2):
        with pytest.raises(IndeterminateCallError):
            searcher.search("tacos", "US", CallContext())
    assert len(api.sent) == 1


def test_discovery_can_be_left_out_of_web_search(config: ResolvedConfig, tmp_path: Path) -> None:
    config.models.search_in_discovery = False
    config.sources.fetch.blocked_domains = ["yelp.com"]
    provider, web = dining_world()
    services = make_services(make_sessions(tmp_path / "services.db"), provider, web, config=config)
    api = Api(httpx.Response(200, json=RESULTS))
    services = replace(services, gateway=gateway(config, tmp_path, api))
    report = DiscoveryReport()
    discover_leads(services, uuid4(), report)
    assert report.web_search_off
    assert api.sent == []
    # The investigator can still search, and blocked sites are dropped from its results.
    hits = services.search("tacos Austin", CallContext())
    assert [hit.url for hit in hits] == ["https://a.com/"]
    # They are also left out by Tavily, so that they do not take up results.
    body = json.loads(api.sent[0].content)
    assert (body["country"], body["exclude_domains"]) == ("united states", ["yelp.com"])


def test_only_known_search_providers_are_opened(config: ResolvedConfig) -> None:
    settings = ProspectorSettings()
    assert isinstance(make_search_provider(config.models, settings), TavilyClient)
    assert config.models.search_tool
    config.models.search_tool.provider = "other"
    with pytest.raises(ValueError, match="unknown search provider"):
        make_search_provider(config.models, settings)
    config.models.search_tool = None
    assert make_search_provider(config.models, settings) is None


@pytest.mark.parametrize("on", [True, False])
def test_the_investigator_only_gets_the_tool_when_search_is_on(
    on: bool, config: ResolvedConfig, tmp_path: Path
) -> None:
    if not on:
        config.models.search_tool = None
    provider, web = dining_world()
    services = make_services(make_sessions(tmp_path / "app.db"), provider, web, config=config)
    with SqliteSaver.from_conn_string(str(tmp_path / "graph.db")) as saver:
        run_id = start_run(services, queue_url(services, GOOD, "Lunas Tacos"), force_brief=False)
        assert execute_run(services, build_graph(services, saver), run_id).status == "recommended"
    offered = [
        {tool["name"] for tool in request.tools}
        for request in provider.requests
        if request.role == "investigate"
    ]
    assert offered
    assert all(("web_search" in names) == on for names in offered)
    # No other step gets tools.
    assert not any(r.tools for r in provider.requests if r.role != "investigate")
