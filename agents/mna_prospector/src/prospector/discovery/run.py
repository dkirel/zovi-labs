"""Run both discovery channels, then group what they found."""

from __future__ import annotations

from prospector.db.queries import save_campaign
from prospector.discovery.brands import resolve_brands
from prospector.discovery.places import discover_places
from prospector.discovery.report import DiscoveryReport
from prospector.discovery.search import discover_leads
from prospector.services import Services


def discover(
    services: Services, *, paid: bool = True, overture_path: str | None = None
) -> DiscoveryReport:
    """Run both channels, then group what they found into brands and candidates.

    Without `paid`, only map data and matching rules are used.
    """
    report = DiscoveryReport()
    with services.sessions.begin() as session:
        campaign_id = save_campaign(session, services.config).id
    discover_places(services, report, overture_path)
    if paid:
        discover_leads(services, campaign_id, report)
    resolve_brands(services, campaign_id, report, paid)
    return report
