"""Dependencies shared by the graph and the batch steps."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime

from agents_common.db import SessionFactory, open_sessions
from agents_common.llm.costs import CostMeter, check_pricing
from agents_common.llm.gateway import CallContext, ModelGateway
from agents_common.llm.provider import SearchHit
from agents_common.llm.providers import make_provider, make_search_provider
from agents_common.llm.tracing import NOT_TRACED, TraceSession
from agents_common.utils.clock import utc_now
from agents_common.utils.urls import url_matches
from agents_common.web.fetch import Fetcher
from prospector.config import ResolvedConfig, load_config
from prospector.db.models import SCHEMA
from prospector.llm import make_gateway
from prospector.reference import ReferenceData, load_reference
from prospector.settings import ProspectorSettings
from prospector.sources.documents import DocumentStore

# How Prospector introduces itself to the sites it reads.
AGENT_NAME = "zovi-prospector"


@dataclass(frozen=True)
class Services:
    config: ResolvedConfig
    sessions: SessionFactory
    gateway: ModelGateway
    documents: DocumentStore
    reference: ReferenceData
    now: Callable[[], datetime] = utc_now
    tracing: TraceSession = NOT_TRACED

    @property
    def today(self) -> date:
        return self.now().date()

    def search(self, query: str, context: CallContext) -> list[SearchHit]:
        """Search the web in the campaign's country, without the sites that may not be read."""
        blocked = self.config.sources.fetch.blocked_domains
        hits = self.gateway.search(query, self.config.geography.country, context, blocked)
        return [hit for hit in hits if not url_matches(hit.url, blocked)]


def open_services(campaign: str, max_cost: float, tracing: TraceSession) -> Services:
    """Connect a campaign to the real database, model provider and web.

    Pass `NOT_TRACED` only if no model call will be made.
    """
    settings = ProspectorSettings()
    config = load_config(campaign, settings.config_dir)
    check_pricing(config.models, settings.pricing_review_days, utc_now().date())
    sessions = open_sessions(settings.database_url, SCHEMA)
    search_provider = make_search_provider(config.models, settings)
    gateway = make_gateway(
        tracing.wrap(make_provider(config.models, settings), config.models),
        sessions,
        config.models,
        CostMeter("command", max_cost),
        tracing.wrap(search_provider, config.models) if search_provider else None,
    )
    fetcher = Fetcher(
        config.sources.fetch,
        agent_name=AGENT_NAME,
        contact=settings.operator_contact,
        proxy=settings.fetch_proxy,
    )
    documents = DocumentStore(fetcher, sessions, config.sources.fetch.cache_days, utc_now)
    reference = load_reference(sessions, config)
    return Services(config, sessions, gateway, documents, reference, tracing=tracing)
