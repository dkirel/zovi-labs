"""The map channel: places from Overture."""

from __future__ import annotations

from dataclasses import asdict

from sqlalchemy import select

from prospector.db.models import Place
from prospector.discovery.report import DiscoveryReport
from prospector.services import Services
from prospector.sources.overture import query_places


def discover_places(services: Services, report: DiscoveryReport, path: str | None) -> None:
    config = services.config
    taxonomy = config.focus.discovery.overture_taxonomy
    if not taxonomy:
        report.places = {"skipped: the focus lists no place categories": 0}
        return
    records, report.places = query_places(
        config.sources.overture, services.reference.region, taxonomy, path
    )
    with services.sessions.begin() as session:
        known = set(session.scalars(select(Place.overture_id)))
        fresh = {
            record.overture_id: record for record in records if record.overture_id not in known
        }
        session.add_all(Place(**asdict(record)) for record in fresh.values())
    report.places["new"] = len(fresh)
