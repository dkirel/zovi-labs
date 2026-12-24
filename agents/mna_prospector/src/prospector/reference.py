"""Facts about the world that the pipeline needs but nobody should maintain by hand.

`prospector sync` derives them from public sources and stores them in the database. Config holds
only the choices: which release, which region and which thresholds.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from prospector.config import ResolvedConfig, SourcesConfig
from prospector.db.models import ReferenceSet
from prospector.db.session import SessionFactory
from prospector.resolve.match import MAX_SHARED_HOST_NAME_SHARE, Chain, ChainIndex, name_share
from prospector.resolve.normalize import normalize_name
from prospector.schemas import StrictModel
from prospector.sources.overture import Region, query_domains, query_region
from prospector.sources.technologies import Technology, download_technologies
from prospector.sources.urls import registrable_domain
from workflows_shared.logging import get_logger

logger = get_logger(__name__)

# Rarer domains say too little to judge.
MIN_LISTINGS = 10
FROM_OVERTURE = ("region", "domains")


class DomainUse(StrictModel):
    """A website domain that several places share."""

    domain: str
    name: str
    listings: int
    # Part of its listings that carry about the same name.
    name_share: float


@dataclass(frozen=True)
class ReferenceData:
    region: Region
    chains: ChainIndex
    shared_hosts: frozenset[str]
    tools: Mapping[str, Technology]


def build_reference(
    region: Region,
    domains: list[DomainUse],
    technologies: list[Technology],
    config: SourcesConfig,
) -> ReferenceData:
    """Apply the configured thresholds. One name on most listings is a chain, many are a host."""
    rules = config.chains
    return ReferenceData(
        region=region,
        chains=ChainIndex(
            [
                Chain(item.domain, item.name, item.listings)
                for item in domains
                if item.listings >= rules.min_locations and item.name_share >= rules.min_name_share
            ]
        ),
        shared_hosts=frozenset(config.fetch.blocked_domains)
        | {item.domain for item in domains if item.name_share < MAX_SHARED_HOST_NAME_SHARE},
        tools={domain: tool for tool in technologies for domain in tool.domains},
    )


def load_reference(sessions: SessionFactory, config: ResolvedConfig) -> ReferenceData:
    keys = _keys(config)
    with sessions() as session:
        stored = {kind: _find(session, kind, key) for kind, key in keys.items()}
        missing = [kind for kind, row in stored.items() if row is None]
        if missing:
            raise ValueError(
                f"reference data is missing ({', '.join(missing)}); run `prospector sync` first"
            )
        content = {kind: row.content for kind, row in stored.items() if row}
    if local := {item["source"] for item in content.values() if item.get("source")}:
        logger.warning(
            "reference data comes from %s; run `prospector sync` for the full data",
            ", ".join(sorted(local)),
        )
    return build_reference(
        Region(bytes.fromhex(content["region"]["wkb"])),
        [DomainUse.model_validate(item) for item in content["domains"]["items"]],
        [Technology.model_validate(item) for item in content["technologies"]["items"]],
        config.sources,
    )


def sync_reference(
    sessions: SessionFactory,
    config: ResolvedConfig,
    now: datetime,
    *,
    refresh: bool = False,
    overture_path: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, str]:
    """Fetch what is missing, or everything with `refresh`. Returns what happened to each set.

    Data from another Overture path is fetched again, so a local sample never passes for the
    full data.
    """
    sources = config.sources

    def region() -> dict[str, Any]:
        return {"wkb": query_region(sources.overture, config.geography, overture_path).hex()}

    def domains() -> dict[str, Any]:
        with sessions() as session:
            outline = _find(session, "region", keys["region"])
        assert outline is not None
        area = Region(bytes.fromhex(outline.content["wkb"])).bounds(sources.chains.margin_degrees)
        found = query_domains(
            sources.overture, config.geography.country, area, MIN_LISTINGS, overture_path
        )
        items = [
            DomainUse(
                domain=item.domain,
                name=item.most_common,
                listings=item.listings,
                name_share=name_share(item.domain, [normalize_name(name) for name in item.sample]),
            ).model_dump()
            for item in found
            if registrable_domain(item.domain) == item.domain
        ]
        return {"items": items}

    def technologies() -> dict[str, Any]:
        found = download_technologies(sources.technologies, transport)
        return {"items": [item.model_dump() for item in found]}

    # The order matters: domains are counted around the stored region.
    steps: dict[str, Callable[[], dict[str, Any]]] = {
        "region": region,
        "domains": domains,
        "technologies": technologies,
    }
    keys = _keys(config)
    outcome: dict[str, str] = {}
    for kind, fetch in steps.items():
        with sessions() as session:
            stored = _find(session, kind, keys[kind])
        source = overture_path if kind in FROM_OVERTURE else None
        if stored and not refresh and stored.content.get("source") == source:
            outcome[kind] = f"up to date, fetched {stored.fetched_at:%F}"
            continue
        content = {**fetch(), "source": source}
        if not content.get("items", True):
            raise ValueError(f"found no {kind} in {source or 'the configured source'}")
        with sessions.begin() as session:
            row = _find(session, kind, keys[kind])
            if row is None:
                row = ReferenceSet(kind=kind, key=keys[kind])
                session.add(row)
            row.content = content
            row.fetched_at = now
        outcome[kind] = f"fetched {len(content['items'])}" if "items" in content else "fetched"
    return outcome


def _keys(config: ResolvedConfig) -> dict[str, str]:
    """What each set was derived from. Changing one of these settings makes a new set."""
    sources = config.sources
    region = f"{sources.overture.release} {config.geography.country}-{config.geography.region}"
    return {
        "region": region,
        "domains": f"{region} +{sources.chains.margin_degrees}",
        "technologies": " ".join([sources.technologies.url, *sources.technologies.categories]),
    }


def _find(session: Session, kind: str, key: str) -> ReferenceSet | None:
    return session.scalars(
        select(ReferenceSet).where(ReferenceSet.kind == kind, ReferenceSet.key == key)
    ).first()
