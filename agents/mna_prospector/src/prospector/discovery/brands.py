"""Group places and leads, and store the groups as brands and candidates."""

from __future__ import annotations

import uuid
from collections import Counter
from collections.abc import Iterable

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from prospector.db.models import Brand, BrandPlace, Campaign, Candidate, Lead, Place
from prospector.discovery.linking import (
    LEAD_PREFIX,
    PLACE_PREFIX,
    group_records,
    link_records,
)
from prospector.discovery.report import DiscoveryReport
from prospector.resolve.match import Link, Record, drop_shared_domains, make_record
from prospector.services import Services
from prospector.sources.urls import normalize_url
from prospector.status import transition


class _Item(BaseModel):
    """A place or lead waiting to be grouped."""

    kind: str
    id: uuid.UUID
    name: str
    website: str | None
    channel: str
    anchor: str | None


def resolve_brands(
    services: Services, campaign_id: uuid.UUID, report: DiscoveryReport, paid: bool
) -> None:
    with services.sessions() as session:
        items, records = _load_items(session, campaign_id, services)
    listed = {record.domain for record in records.values()}
    records = drop_shared_domains(records.values())
    report.shared_hosts = len(listed - {record.domain for record in records.values()})
    links = link_records(services, records, report, paid)
    groups = group_records(records, links)
    with services.sessions.begin() as session:
        campaign = session.get_one(Campaign, campaign_id)
        store = _BrandStore(session, campaign, links)
        for keys in groups:
            store.save(keys, items, records, report)


def _load_items(
    session: Session, campaign_id: uuid.UUID, services: Services
) -> tuple[dict[str, _Item], dict[str, Record]]:
    """Every place this focus covers, plus this campaign's leads."""
    items: dict[str, _Item] = {}
    records: dict[str, Record] = {}
    shared = services.reference.shared_hosts
    taxonomy = set(services.config.focus.discovery.overture_taxonomy)
    region = services.reference.region
    bounds = region.bounds()
    for place in session.scalars(
        select(Place).where(
            Place.lon.between(bounds["west"], bounds["east"]),
            Place.lat.between(bounds["south"], bounds["north"]),
        )
    ):
        if not region.contains(place.lon, place.lat):
            continue
        if not taxonomy & {place.taxonomy_primary, *place.taxonomy_hierarchy}:
            continue
        key = f"{PLACE_PREFIX}{place.overture_id}"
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
        key = f"{LEAD_PREFIX}{lead.id}"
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
