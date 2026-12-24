"""The web channel: names of businesses that people write about."""

from __future__ import annotations

import random
import uuid
from collections import Counter
from collections.abc import Collection, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from sqlalchemy import select

from prospector.config import DiscoveryConfig
from prospector.db.models import Document, Lead
from prospector.discovery.report import DiscoveryReport
from prospector.evidence.quotes import normalize_text, quote_problem
from prospector.llm.errors import BudgetExceededError, ModelCallError, WaitingCallError
from prospector.llm.gateway import CallContext
from prospector.prompting import sections, untrusted
from prospector.resolve.match import own_domain
from prospector.schemas import StrictModel
from prospector.services import Services
from prospector.sources.fetch import FetchBlockedError, FetchFailedError
from prospector.sources.urls import canonical_url, host_matches, host_of, normalize_url
from workflows_shared.logging import get_logger

logger = get_logger(__name__)

PAGES_PER_SEARCH = 4
MAX_PAGE_CHARS = 20_000
WORKERS = 4
# One failed search is skipped. Several in a row mean that the service is down.
MAX_FAILED_SEARCHES_IN_A_ROW = 3


class LeadItem(StrictModel):
    name: str
    quote: str
    website: str | None
    place: str | None


class LeadResponse(StrictModel):
    businesses: list[LeadItem]


@dataclass(frozen=True)
class SearchPlan:
    query: str
    anchor: str


def plan_searches(discovery: DiscoveryConfig, anchors: Sequence[str]) -> list[SearchPlan]:
    """Spread a limited number of searches across anchors, terms and templates.

    Each round visits every anchor once with a different term and template.
    """
    combinations = [
        (template, term)
        for template in discovery.search_templates
        for term in discovery.search_terms
    ]
    # A fixed shuffle stops early anchors from always getting the first template.
    random.Random(0).shuffle(combinations)
    plans = [
        SearchPlan(template.format(term=term, place=anchor), anchor)
        for round_number in range(len(combinations))
        for index, anchor in enumerate(anchors)
        for template, term in [combinations[(round_number + index) % len(combinations)]]
    ]
    return plans[: discovery.max_searches]


def discover_leads(services: Services, campaign_id: uuid.UUID, report: DiscoveryReport) -> None:
    """Search the web, then read names from the pages it finds."""
    plans = plan_searches(services.config.focus.discovery, services.config.geography.place_names)
    try:
        pages = _search(services, campaign_id, plans, report)
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            jobs = [
                pool.submit(_read_leads, services, campaign_id, url, plan)
                for url, plan in pages.items()
            ]
            outcomes = [job.result() for job in jobs]
    except BudgetExceededError as error:
        report.stopped_early = str(error)
        return
    counts: Counter[str] = Counter()
    for plan, found in outcomes:
        if found is None:
            report.pages_skipped += 1
        else:
            report.pages_read += 1
            counts[plan.anchor] += found
    report.leads_by_anchor = {
        anchor: counts[anchor] for anchor in services.config.geography.place_names
    }


def _search(
    services: Services,
    campaign_id: uuid.UUID,
    plans: Sequence[SearchPlan],
    report: DiscoveryReport,
) -> dict[str, SearchPlan]:
    """Run the searches and return the pages to read, each with the search that found it."""
    country = services.config.geography.country
    blocked = services.config.sources.fetch.blocked_domains
    # Results change over time, so a stored search is reused only on the same day.
    context = CallContext(stage="discover", scope=f"{campaign_id}:{services.today}")
    pages: dict[str, SearchPlan] = {}
    failed_in_a_row = 0
    for plan in plans:
        try:
            hits = services.gateway.search(plan.query, country, context)
        except ModelCallError as error:
            logger.warning("search %r skipped: %s", plan.query, error)
            report.searches_failed += 1
            # A search cut off in an earlier run says nothing about the service now.
            if not isinstance(error, WaitingCallError):
                failed_in_a_row += 1
            if failed_in_a_row == MAX_FAILED_SEARCHES_IN_A_ROW:
                report.stopped_early = "web search keeps failing"
                break
            continue
        failed_in_a_row = 0
        report.searches += 1
        allowed = [hit for hit in hits if not host_matches(host_of(hit.url), blocked)]
        for hit in allowed[:PAGES_PER_SEARCH]:
            pages.setdefault(normalize_url(hit.url), plan)
    return pages


def _read_leads(
    services: Services, campaign_id: uuid.UUID, url: str, plan: SearchPlan
) -> tuple[SearchPlan, int | None]:
    """Extract names from one fetched page. Returns None when the page could not be used."""
    config = services.config
    try:
        document = services.documents.get(url)
        links = "\n".join(f"- {link['text']} | {link['url']}" for link in document.links)
        response = services.gateway.structured(
            "extract",
            sections(
                {
                    "Target": config.focus.model_dump(include={"include", "exclude"}),
                    "Region": f"{config.geography.region}, {config.geography.country}",
                    "Page": untrusted(
                        f"{document.title or ''}\n\n{document.text[:MAX_PAGE_CHARS]}"
                        f"\n\nLinks:\n{links}",
                        url=document.final_url,
                    ),
                }
            ),
            LeadResponse,
            CallContext(stage="discover"),
        )
    except (FetchBlockedError, FetchFailedError) as error:
        logger.info("skipped %s: %s", url, error)
        return plan, None
    except ModelCallError as error:
        logger.warning("could not read leads from %s: %s", url, error)
        return plan, None
    leads = [item for item in response.businesses if _lead_is_grounded(item, document)]
    with services.sessions.begin() as session:
        known = set(
            session.scalars(
                select(Lead.name).where(
                    Lead.campaign_id == campaign_id, Lead.document_id == document.id
                )
            )
        )
        added = {item.name: item for item in leads if item.name not in known}
        session.add_all(
            Lead(
                campaign_id=campaign_id,
                name=item.name,
                url=_known_link(item.website, document, services.reference.shared_hosts),
                place_name=item.place,
                query=plan.query,
                anchor=plan.anchor,
                quote=item.quote,
                document_id=document.id,
            )
            for item in added.values()
        )
    return plan, len(added)


def _lead_is_grounded(item: LeadItem, document: Document) -> bool:
    page = f"{document.title or ''}\n{document.text}"
    return (
        bool(item.name.strip())
        and quote_problem(item.quote, page) is None
        and normalize_text(item.name).casefold() in normalize_text(item.quote).casefold()
    )


def _known_link(
    website: str | None, document: Document, shared_hosts: Collection[str]
) -> str | None:
    """Accept a website only if the page links to it, or is itself on that site."""
    if not website:
        return None
    wanted = canonical_url(website)
    if own_domain(website, shared_hosts) is None:
        return None
    linked = {canonical_url(link["url"]) for link in document.links}
    if wanted in linked or host_of(normalize_url(website)) == host_of(document.final_url):
        return normalize_url(website)
    return None
