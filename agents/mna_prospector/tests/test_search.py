"""How discovery and the investigator use web search, and what happens without it."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from langgraph.checkpoint.sqlite import SqliteSaver
from prospector_world import FIXTURE_CONFIG, GOOD, dining_world, make_services, make_sessions

from agents_common.llm.config import SearchToolConfig
from agents_common.llm.costs import CostMeter, check_pricing
from agents_common.llm.errors import ModelCallError
from agents_common.llm.gateway import CallContext
from agents_common.llm.providers.tavily import TavilyClient
from agents_common.utils.clock import utc_now
from prospector.config import ResolvedConfig, load_config
from prospector.discovery.report import DiscoveryReport
from prospector.discovery.search import discover_leads
from prospector.graph import build_graph
from prospector.llm import make_gateway
from prospector.runner import execute_run, queue_url, start_run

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


@pytest.fixture
def config() -> ResolvedConfig:
    config = load_config("diners", FIXTURE_CONFIG)
    config.models.search_tool = SearchToolConfig(
        provider="tavily",
        version="basic",
        country_names={"US": "united states"},
        price_usd_per_request=0.008,
        source_url="x",
    )
    # A search provider needs no model for the search role.
    del config.models.roles["search"]
    return config


def test_discovery_can_be_left_out_of_web_search(config: ResolvedConfig, tmp_path: Path) -> None:
    config.models.search_in_discovery = False
    config.sources.fetch.blocked_domains = ["yelp.com"]
    provider, web = dining_world()
    services = make_services(make_sessions(tmp_path / "services.db"), provider, web, config=config)
    sent: list[httpx.Request] = []

    def api(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=RESULTS)

    gateway = make_gateway(
        provider,
        services.sessions,
        config.models,
        CostMeter("command", 1),
        TavilyClient("test-key", transport=httpx.MockTransport(api)),
    )
    services = replace(services, gateway=gateway)
    report = DiscoveryReport()
    discover_leads(services, uuid4(), report)
    assert report.web_search_off
    assert sent == []
    # The investigator can still search, and blocked sites are dropped from its results.
    hits = services.search("tacos Austin", CallContext())
    assert [hit.url for hit in hits] == ["https://a.com/"]
    # They are also left out by Tavily, so that they do not take up results.
    body = json.loads(sent[0].content)
    assert (body["country"], body["exclude_domains"]) == ("united states", ["yelp.com"])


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
