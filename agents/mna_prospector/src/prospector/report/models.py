"""The lead report's contents, as every output format shows them."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from pydantic import BaseModel

from prospector.steps.brief import WILLINGNESS_TO_SELL
from prospector.steps.score import RecommendationResult

# Investigated outcomes, in the order the report shows them.
SECTION_TITLES = {
    "recommended": "Recommended",
    "needs_evidence": "Promising, but needs evidence",
    "not_recommended": "Well evidenced, short of the bar",
    "below_bar": "Cannot reach the bar",
    "rejected": "Rejected on a gate",
}
SECTIONS = tuple(SECTION_TITLES)


class Location(BaseModel):
    name: str
    address: str | None
    locality: str | None
    postcode: str | None
    phones: list[str]
    sources: list[str]


class Source(BaseModel):
    """A checked claim as the reader sees it."""

    id: str
    statement: str
    quote: str
    asserted_by: str
    as_of: date | None
    support: str
    note: str | None
    url: str
    title: str | None


class GateLine(BaseModel):
    name: str
    kind: str
    question: str
    result: str
    basis: str | None
    rationale: str
    adjustments: list[str]
    claim_ids: list[str]


class DimensionLine(BaseModel):
    name: str
    question: str
    weight: float
    grade: int | None
    anchor: str | None
    strength: str | None
    rationale: str
    adjustments: list[str]
    claim_ids: list[str]


class LeadRecord(BaseModel):
    rank: int | None = None
    status: str
    name: str
    website: str | None
    locations: list[Location]
    socials: list[str]
    discovery_channels: list[str]
    interest: str | None
    score: RecommendationResult
    gates: list[GateLine]
    dimensions: list[DimensionLine]
    unknowns: list[str]
    conflicts: list[str]
    brief: dict[str, Any] | None
    claims: list[Source]
    registry_checked: bool = False
    willingness_to_sell: str = WILLINGNESS_TO_SELL
    reasons: list[str]
    run_id: str
    config_hash: str
    researched_on: date
    cost_usd: float


class LeadReport(BaseModel):
    campaign: str
    thesis: str
    geography: str
    generated_at: datetime
    min_coverage: float
    min_fit_floor: float
    leads: list[LeadRecord]
    status_counts: dict[str, int]
    screened_out: list[tuple[str, str]]
    failed: list[tuple[str, str]]
    total_cost_usd: float
    cost_by_status: dict[str, float]

    def section(self, status: str) -> list[LeadRecord]:
        return [lead for lead in self.leads if lead.status == status]
