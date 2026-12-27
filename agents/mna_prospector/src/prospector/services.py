"""Dependencies shared by the graph and the batch steps."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime

from prospector.config import ResolvedConfig, load_config
from prospector.db.session import SessionFactory, open_sessions
from prospector.llm.costs import CostMeter, check_pricing
from prospector.llm.gateway import CallContext, ModelGateway
from prospector.llm.provider import SearchHit
from prospector.llm.providers import make_provider, make_search_provider
from prospector.reference import ReferenceData, load_reference
from prospector.settings import ProspectorSettings
from prospector.sources.documents import DocumentStore
from prospector.sources.fetch import Fetcher
from prospector.utils.clock import utc_now
from prospector.utils.urls import url_matches


@dataclass(frozen=True)
class Services:
    config: ResolvedConfig
    sessions: SessionFactory
    gateway: ModelGateway
    documents: DocumentStore
    reference: ReferenceData
    now: Callable[[], datetime] = utc_now

    @property
    def today(self) -> date:
        return self.now().date()

    def search(self, query: str, context: CallContext) -> list[SearchHit]:
        """Search the web in the campaign's country, without the sites that may not be read."""
        blocked = self.config.sources.fetch.blocked_domains
        hits = self.gateway.search(query, self.config.geography.country, context, blocked)
        return [hit for hit in hits if not url_matches(hit.url, blocked)]


def open_services(campaign: str, max_cost: float) -> Services:
    """Connect a campaign to the real database, model provider and web."""
    settings = ProspectorSettings()
    config = load_config(campaign, settings.config_dir)
    review_days = min(config.models.pricing_review_days, settings.pricing_review_days)
    check_pricing(config.models, review_days, utc_now().date())
    sessions = open_sessions(settings.database_url)
    gateway = ModelGateway(
        make_provider(config.models, settings),
        sessions,
        config.models,
        CostMeter("command", max_cost),
        make_search_provider(config.models, settings),
    )
    fetcher = Fetcher(
        config.sources.fetch, contact=settings.operator_contact, proxy=settings.fetch_proxy
    )
    documents = DocumentStore(fetcher, sessions, config.sources.fetch.cache_days, utc_now)
    return Services(config, sessions, gateway, documents, load_reference(sessions, config))
