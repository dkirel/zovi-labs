"""Find places and leads, and turn them into brands and candidates."""

from __future__ import annotations

import random
import uuid
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from prospector.config import DiscoveryConfig, ResolvedConfig
from prospector.db.models import Brand, BrandPlace, Campaign, Candidate, Document, Lead, Place
from prospector.evidence.quotes import normalize_text, quote_problem
from prospector.llm import BudgetExceededError, CallContext, ModelCallError, WaitingCallError
from prospector.prompting import sections, untrusted
from prospector.resolve.match import (
    Link,
    Record,
    candidate_pairs,
    compare,
    drop_shared_domains,
    make_record,
    own_domain,
)
from prospector.runner import get_campaign
from prospector.services import Services
from prospector.sources.fetch import FetchBlockedError, FetchFailedError
from prospector.sources.overture import Boundary, query_places
from prospector.sources.urls import canonical_url, host_matches, host_of, normalize_url
from prospector.status import transition
from prospector.steps.grade import StrictResponse
from workflows_shared.logging import get_logger

logger = get_logger(__name__)

PAGES_PER_SEARCH = 4
MAX_PAGE_CHARS = 20_000
WORKERS = 4
# One failed search is skipped. Several in a row mean that the service is down.
MAX_FAILED_SEARCHES_IN_A_ROW = 3


class LeadItem(StrictResponse):
    name: str
    quote: str
    website: str | None
    place: str | None


class LeadResponse(StrictResponse):
    businesses: list[LeadItem]


class PairResponse(StrictResponse):
    same_brand: bool
    reason: str


@dataclass(frozen=True)
class SearchPlan:
    query: str
    anchor: str


@dataclass
class DiscoveryReport:
    """Counts at each step, so that nothing is lost silently."""

    places: dict[str, int] = field(default_factory=dict)
    searches: int = 0
    searches_failed: int = 0
    pages_read: int = 0
    pages_skipped: int = 0
    leads_by_anchor: dict[str, int] = field(default_factory=dict)
    matching: dict[str, int] = field(default_factory=dict)
    shared_hosts: int = 0
    brands_created: int = 0
    candidates_created: int = 0
    stopped_early: str | None = None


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


def discover(
    services: Services, *, paid: bool = True, overture_path: str | None = None
) -> DiscoveryReport:
    """Run both channels, then group what they found into brands and candidates.

    Without `paid`, only map data and matching rules are used.
    """
    report = DiscoveryReport()
    with services.sessions.begin() as session:
        campaign_id = get_campaign(session, services.config).id
    _discover_places(services, report, overture_path)
    if paid:
        _discover_leads(services, campaign_id, report)
    _resolve(services, campaign_id, report, paid)
    return report


# -------------------------------------------------------------------- places


def _discover_places(services: Services, report: DiscoveryReport, path: str | None) -> None:
    config = services.config
    taxonomy = config.focus.discovery.overture_taxonomy
    if not taxonomy:
        report.places = {"skipped: the focus lists no place categories": 0}
        return
    boundary_file = config.geography.boundary_file
    boundary = (
        Boundary(config.config_dir / "geographies" / boundary_file) if boundary_file else None
    )
    records, report.places = query_places(
        config.sources.overture, config.geography, taxonomy, boundary, path
    )
    with services.sessions.begin() as session:
        known = set(session.scalars(select(Place.overture_id)))
        fresh = {
            record.overture_id: record for record in records if record.overture_id not in known
        }
        session.add_all(Place(**asdict(record)) for record in fresh.values())
    report.places["new"] = len(fresh)


# -------------------------------------------------------------------- search leads


def _discover_leads(services: Services, campaign_id: uuid.UUID, report: DiscoveryReport) -> None:
    config = services.config
    plans = plan_searches(config.focus.discovery, config.geography.place_names)
    # Results change over time, so a stored search is reused only on the same day.
    context = CallContext(stage="discover", scope=f"{campaign_id}:{services.today}")
    skip = config.sources.fetch.blocked_domains
    pages: dict[str, SearchPlan] = {}
    failed_in_a_row = 0
    try:
        for plan in plans:
            try:
                hits = services.gateway.search(plan.query, config.geography.country, context)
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
            allowed = [hit for hit in hits if not host_matches(host_of(hit.url), skip)]
            for hit in allowed[:PAGES_PER_SEARCH]:
                pages.setdefault(normalize_url(hit.url), plan)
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
    report.leads_by_anchor = {anchor: counts[anchor] for anchor in config.geography.place_names}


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
                url=_known_link(item.website, document, config),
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


def _known_link(website: str | None, document: Document, config: ResolvedConfig) -> str | None:
    """Accept a website only if the page links to it, or is itself on that site."""
    if not website:
        return None
    wanted = canonical_url(website)
    if own_domain(website, config.sources.shared_hosts) is None:
        return None
    linked = {canonical_url(link["url"]) for link in document.links}
    if wanted in linked or host_of(normalize_url(website)) == host_of(document.final_url):
        return normalize_url(website)
    return None


# -------------------------------------------------------------------- brands


class _Item(BaseModel):
    """A place or lead waiting to be grouped."""

    kind: str
    id: uuid.UUID
    name: str
    website: str | None
    channel: str
    anchor: str | None


def _resolve(
    services: Services, campaign_id: uuid.UUID, report: DiscoveryReport, paid: bool
) -> None:
    config = services.config
    with services.sessions() as session:
        items, records = _load_items(session, campaign_id, config)
    listed = {record.domain for record in records.values()}
    records = drop_shared_domains(records.values())
    report.shared_hosts = len(listed - {record.domain for record in records.values()})
    links = _link_records(services, records, report, paid)
    groups = _groups(records, links)
    with services.sessions.begin() as session:
        campaign = session.get_one(Campaign, campaign_id)
        store = _BrandStore(session, campaign, links)
        for keys in groups:
            store.save(keys, items, records, report)


def _load_items(
    session: Session, campaign_id: uuid.UUID, config: ResolvedConfig
) -> tuple[dict[str, _Item], dict[str, Record]]:
    """Every place this focus covers, plus this campaign's leads."""
    items: dict[str, _Item] = {}
    records: dict[str, Record] = {}
    shared = config.sources.shared_hosts
    taxonomy = set(config.focus.discovery.overture_taxonomy)
    box = config.geography.bbox
    for place in session.scalars(
        select(Place).where(
            Place.lon.between(box.west, box.east), Place.lat.between(box.south, box.north)
        )
    ):
        if not taxonomy & {place.taxonomy_primary, *place.taxonomy_hierarchy}:
            continue
        key = f"place:{place.overture_id}"
        items[key] = _Item(
            kind="place",
            id=place.id,
            name=place.name,
            website=place.website,
            channel="overture",
            anchor=place.locality,
        )
        records[key] = make_record(
            key, place.name, place.website, place.phones, place.address, place.locality, shared
        )
    for lead in session.scalars(select(Lead).where(Lead.campaign_id == campaign_id)):
        key = f"search:{lead.id}"
        items[key] = _Item(
            kind="lead",
            id=lead.id,
            name=lead.name,
            website=lead.url,
            channel="search",
            anchor=lead.anchor,
        )
        records[key] = make_record(key, lead.name, lead.url, [], None, lead.place_name, shared)
    return items, records


def _link_records(
    services: Services, records: dict[str, Record], report: DiscoveryReport, paid: bool
) -> list[Link]:
    """Link records by domain, then by rule, and ask the model only about unclear pairs."""
    matching = services.config.sources.matching
    links: list[Link] = []
    by_domain: dict[str, list[Record]] = defaultdict(list)
    by_name_and_place: dict[tuple[str, str], list[Record]] = defaultdict(list)
    for record in sorted(records.values(), key=lambda item: item.key):
        if record.domain:
            by_domain[record.domain].append(record)
        if record.name and record.locality:
            by_name_and_place[record.name, record.locality].append(record)
    for group in by_domain.values():
        links += [Link(group[0].key, item.key, "domain", 1.0) for item in group[1:]]
    counts: Counter[str] = Counter(domain=len(links))
    unclear: list[tuple[Record, Record, float]] = []
    exact = {
        key
        for key, group in by_name_and_place.items()
        if len({r.domain for r in group} - {None}) < 2
    }
    for left, right in candidate_pairs(list(records.values())):
        decision, method, score = compare(
            left, right, matching.merge_threshold, matching.review_threshold
        )
        lead_involved = "search:" in f"{left.key}{right.key}"
        if (
            decision == "review"
            and lead_involved
            and left.name == right.name
            and (left.name, left.locality) in exact
        ):
            # A lead has no phone or address, so an exact name in one city is the best match.
            decision, method = "same", "name"
        if decision == "same":
            links.append(Link(left.key, right.key, method, score))
            counts[method] += 1
        elif decision == "review":
            unclear.append((left, right, score))
    unclear.sort(key=lambda pair: (-pair[2], pair[0].key, pair[1].key))
    asked = unclear[: matching.max_model_calls] if paid else []
    counts["unclear pairs left separate"] = len(unclear) - len(asked)
    for left, right, _ in asked:
        try:
            answer = services.gateway.structured(
                "match",
                sections({"Records": untrusted(sections({"A": str(left), "B": str(right)}))}),
                PairResponse,
                CallContext(stage="resolve"),
            )
        except BudgetExceededError as error:
            report.stopped_early = str(error)
            break
        except ModelCallError as error:
            logger.warning("match call failed, records kept separate: %s", error)
            continue
        counts["model: same" if answer.same_brand else "model: different"] += 1
        if answer.same_brand:
            links.append(Link(left.key, right.key, "model", 0.75))
    report.matching = dict(counts)
    return links


def _groups(records: dict[str, Record], links: Iterable[Link]) -> list[list[str]]:
    """Join linked records, never putting two different own domains in one brand."""
    group_of: dict[str, list[str]] = {key: [key] for key in records}
    domain_of = {key: {record.domain} - {None} for key, record in records.items()}
    for link in sorted(links, key=lambda item: -item.confidence):
        left, right = group_of[link.left], group_of[link.right]
        if left is right:
            continue
        domains = {domain for key in (left[0], right[0]) for domain in domain_of[key]}
        if len(domains) > 1:
            continue
        left += right
        for key in right:
            group_of[key] = left
        domain_of[left[0]] = domains
    unique = {id(group): sorted(group) for group in group_of.values()}
    return sorted(unique.values())


class _BrandStore:
    """Creates or extends brands. Loads what exists once, since a region has thousands of groups."""

    def __init__(self, session: Session, campaign: Campaign, links: Iterable[Link]) -> None:
        self._session = session
        self._campaign = campaign
        brands = {brand.id: brand for brand in session.scalars(select(Brand))}
        self._by_domain = {b.primary_domain: b for b in brands.values() if b.primary_domain}
        self._by_member: dict[uuid.UUID, Brand] = {
            place_id: brands[brand_id]
            for place_id, brand_id in session.execute(
                select(BrandPlace.place_id, BrandPlace.brand_id)
            )
        }
        self._linked_places = set(self._by_member)
        self._leads = {
            lead.id: lead
            for lead in session.scalars(select(Lead).where(Lead.campaign_id == campaign.id))
        }
        self._by_member |= {
            lead.id: brands[lead.brand_id] for lead in self._leads.values() if lead.brand_id
        }
        self._candidates = {
            candidate.brand_id: candidate
            for candidate in session.scalars(
                select(Candidate).where(Candidate.campaign_id == campaign.id)
            )
        }
        self._link_of = {key: link for link in links for key in (link.right, link.left)}

    def save(
        self,
        keys: list[str],
        items: dict[str, _Item],
        records: dict[str, Record],
        report: DiscoveryReport,
    ) -> None:
        """Existing links are kept, so a repeat run adds nothing."""
        members = [items[key] for key in keys]
        domain = next((records[key].domain for key in keys if records[key].domain), None)
        own_site = next((items[key].website for key in keys if records[key].domain), None)
        brand = self._existing(members, domain)
        if brand is None:
            website = own_site or next((item.website for item in members if item.website), None)
            names = Counter(item.name for item in members)
            brand = Brand(
                id=uuid.uuid4(),
                name=min(names, key=lambda value: (-names[value], len(value), value)),
                primary_domain=domain,
                website=normalize_url(website) if website else None,
            )
            self._session.add(brand)
            report.brands_created += 1
        elif domain and brand.primary_domain is None:
            brand.primary_domain = domain
            brand.website = normalize_url(own_site or domain)
        if domain:
            self._by_domain.setdefault(domain, brand)
        for key in keys:
            self._attach(brand, key, items[key])
        self._save_candidate(brand, members, report)

    def _existing(self, members: list[_Item], domain: str | None) -> Brand | None:
        if domain and domain in self._by_domain:
            return self._by_domain[domain]
        for item in sorted(members, key=lambda item: item.kind != "place"):
            brand = self._by_member.get(item.id)
            if brand and (domain is None or brand.primary_domain in (None, domain)):
                return brand
        return None

    def _attach(self, brand: Brand, key: str, item: _Item) -> None:
        if item.kind == "lead":
            self._leads[item.id].brand_id = brand.id
        elif item.id not in self._linked_places:
            link = self._link_of.get(key)
            self._session.add(
                BrandPlace(
                    brand_id=brand.id,
                    place_id=item.id,
                    match_method=link.method if link else "single",
                    confidence=link.confidence if link else 1.0,
                )
            )

    def _save_candidate(self, brand: Brand, members: list[_Item], report: DiscoveryReport) -> None:
        channels = {item.channel for item in members}
        anchors = {item.anchor for item in members if item.anchor}
        candidate = self._candidates.get(brand.id)
        if candidate is None:
            candidate = Candidate(
                campaign_id=self._campaign.id,
                brand_id=brand.id,
                status="discovered",
                discovery_channels=sorted(channels),
                anchors=sorted(anchors),
            )
            self._session.add(candidate)
            self._candidates[brand.id] = candidate
            transition(candidate, "resolved")
            report.candidates_created += 1
        else:
            candidate.discovery_channels = sorted({*candidate.discovery_channels, *channels})
            candidate.anchors = sorted({*candidate.anchors, *anchors})
