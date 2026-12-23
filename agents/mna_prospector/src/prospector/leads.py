"""Assemble the lead list: every fact, result, reason and source for each candidate."""

from __future__ import annotations

import uuid
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import date, datetime
from typing import Any

from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from prospector.config import ResolvedConfig
from prospector.db.models import (
    Brand,
    BrandPlace,
    Brief,
    Campaign,
    Candidate,
    Claim,
    ClaimConflict,
    DimensionGrade,
    GateResult,
    ModelCall,
    Run,
    Scorecard,
)
from prospector.evidence.pack import copies_of_company_text, effective_source_class, short_id
from prospector.steps.brief import WILLINGNESS_TO_SELL, label, what_we_do_not_know
from prospector.steps.grade import DimensionOutcome, GateOutcome
from prospector.steps.score import RecommendationResult, recommendation_sort_key

# Investigated outcomes, in the order the report shows them.
SECTIONS = ("recommended", "needs_evidence", "not_recommended", "below_bar", "rejected")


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


def build_report(session: Session, config: ResolvedConfig, now: datetime) -> LeadReport:
    campaign = session.scalars(
        select(Campaign).where(Campaign.name == config.campaign.name)
    ).first()
    if campaign is None:
        raise ValueError(f"campaign {config.campaign.name!r} has no results yet")
    candidates = session.scalars(
        select(Candidate)
        .where(Candidate.campaign_id == campaign.id)
        .options(joinedload(Candidate.brand))
    ).all()
    leads: list[LeadRecord] = []
    costs: dict[str, float] = defaultdict(float)
    spent_on: dict[uuid.UUID, float] = {
        candidate_id: float(spent)
        for candidate_id, spent in session.execute(
            select(Run.candidate_id, func.sum(ModelCall.cost_usd))
            .join(ModelCall, ModelCall.run_id == Run.id)
            .group_by(Run.candidate_id)
        )
    }
    for candidate in candidates:
        spent = spent_on.get(candidate.id, 0.0)
        if spent:
            costs[candidate.status] += spent
        if candidate.status in SECTIONS:
            leads.append(_lead(session, config, candidate, spent))
    batch_cost = session.scalars(
        select(func.coalesce(func.sum(ModelCall.cost_usd), 0.0)).where(ModelCall.run_id.is_(None))
    ).one()
    if batch_cost:
        costs["discovery and screening (all campaigns)"] = batch_cost

    def named(status: str) -> list[tuple[str, str]]:
        rows = [(c.brand.name, c.status_reason or "") for c in candidates if c.status == status]
        return sorted(rows, key=lambda row: row[0].casefold())

    return LeadReport(
        campaign=campaign.name,
        thesis=config.focus.thesis.strip(),
        geography=config.geography.name,
        generated_at=now,
        min_coverage=config.policy.recommendation.min_coverage,
        min_fit_floor=config.policy.recommendation.min_fit_floor,
        leads=order_leads(leads, config.campaign.max_recommendations),
        status_counts=dict(Counter(candidate.status for candidate in candidates)),
        screened_out=named("screened_out"),
        failed=named("failed"),
        total_cost_usd=sum(costs.values()),
        cost_by_status=dict(costs),
    )


def order_leads(leads: Sequence[LeadRecord], max_recommendations: int) -> list[LeadRecord]:
    """Rank recommendations by fit floor, and order the rest so the most promising come first.

    A recommendation beyond the campaign's limit stays in the list without a rank.
    """
    ordered: list[LeadRecord] = []
    for status in SECTIONS:
        group = [lead for lead in leads if lead.status == status]
        if status == "needs_evidence":
            group.sort(key=lambda lead: (-lead.score.fit_ceiling, lead.name.casefold()))
        else:
            group.sort(key=lambda lead: recommendation_sort_key(lead.name, lead.score))
        if status == "recommended":
            for rank, lead in enumerate(group[:max_recommendations], start=1):
                lead.rank = rank
        ordered += group
    return ordered


def _lead(
    session: Session, config: ResolvedConfig, candidate: Candidate, cost: float
) -> LeadRecord:
    brand = candidate.brand
    run = session.scalars(
        select(Run)
        .where(Run.candidate_id == candidate.id, Run.status == "completed")
        .order_by(Run.started_at.desc())
    ).first()
    if run is None:
        raise ValueError(f"{brand.name} has status {candidate.status} but no completed run")
    card = session.scalars(select(Scorecard).where(Scorecard.run_id == run.id)).one()
    focus = config.focus
    gate_rows = {
        row.gate: row
        for row in session.scalars(select(GateResult).where(GateResult.run_id == run.id))
    }
    grade_rows = {
        row.dimension: row
        for row in session.scalars(select(DimensionGrade).where(DimensionGrade.run_id == run.id))
    }
    conflicts = _conflicts(session, run.id)
    places = _places(session, brand.id)
    brief = session.scalars(select(Brief).where(Brief.run_id == run.id)).first()
    gates = [gate_rows[key] for key in focus.gates if key in gate_rows]
    grades = [grade_rows[key] for key in focus.dimensions if key in grade_rows]
    return LeadRecord(
        status=candidate.status,
        name=brand.name,
        website=brand.website,
        locations=[
            Location(
                name=place.name,
                address=place.address,
                locality=place.locality,
                postcode=place.postcode,
                phones=place.phones,
                sources=sorted(
                    {
                        f"{item['dataset']} ({item.get('license') or 'license not stated'})"
                        for item in place.source_attribution
                        if item.get("dataset")
                    }
                ),
            )
            for place in places
        ],
        socials=sorted({url for place in places for url in place.socials}),
        discovery_channels=candidate.discovery_channels,
        interest=candidate.interest,
        score=RecommendationResult.model_validate(
            {name: getattr(card, name) for name in RecommendationResult.model_fields}
        ),
        gates=[
            GateLine(
                name=label(row.gate),
                kind=focus.gates[row.gate].kind,
                question=focus.gates[row.gate].question,
                result=row.result,
                basis=row.basis,
                rationale=row.rationale,
                adjustments=row.adjustments,
                claim_ids=row.claim_ids,
            )
            for row in gates
        ],
        dimensions=[
            DimensionLine(
                name=label(row.dimension),
                question=focus.dimensions[row.dimension].question,
                weight=focus.dimensions[row.dimension].weight,
                grade=row.grade,
                anchor=(
                    None
                    if row.grade is None
                    else focus.dimensions[row.dimension].anchors[row.grade]
                ),
                strength=row.strength,
                rationale=row.rationale,
                adjustments=row.adjustments,
                claim_ids=row.claim_ids,
            )
            for row in grades
        ],
        unknowns=what_we_do_not_know(
            focus,
            [GateOutcome.model_validate(row, from_attributes=True) for row in gates],
            [DimensionOutcome.model_validate(row, from_attributes=True) for row in grades],
            conflicts,
        ),
        conflicts=conflicts,
        reasons=_reasons(card),
        brief=brief.content_json if brief else None,
        claims=_claims(session, brand, config.policy.evidence.near_duplicate_similarity),
        run_id=str(run.id),
        config_hash=card.config_hash,
        researched_on=(run.ended_at or run.started_at).date(),
        cost_usd=cost,
    )


def _reasons(card: Scorecard) -> list[str]:
    """Why a lead is not recommended, in words. After a failed gate nothing else was assessed."""
    blockers = card.blockers
    if card.outcome == "rejected":
        blockers = [item for item in blockers if item.startswith("gate_failed:")]
    return [item.replace(":", ": ").replace("_", " ") for item in blockers]


def _places(session: Session, brand_id: uuid.UUID) -> list[Any]:
    links = session.scalars(
        select(BrandPlace)
        .where(BrandPlace.brand_id == brand_id)
        .options(joinedload(BrandPlace.place))
    )
    return sorted(
        (link.place for link in links), key=lambda place: (place.locality or "", place.name)
    )


def _conflicts(session: Session, run_id: uuid.UUID) -> list[str]:
    rows = session.scalars(
        select(ClaimConflict).where(
            ClaimConflict.run_id == run_id, ClaimConflict.resolution == "unresolved"
        )
    )
    return [
        f'"{session.get_one(Claim, row.claim_a_id).statement}" and '
        f'"{session.get_one(Claim, row.claim_b_id).statement}"'
        for row in rows
    ]


def _claims(session: Session, brand: Brand, copy_threshold: float) -> list[Source]:
    """Every checked claim. Unsupported ones stay visible in the data, with the reason."""
    rows = session.scalars(
        select(Claim)
        .where(Claim.brand_id == brand.id)
        .options(joinedload(Claim.document))
        .order_by(Claim.created_at, Claim.id)
    ).all()
    copies = copies_of_company_text(session, brand, [row.document for row in rows], copy_threshold)
    return [
        Source(
            id=short_id(row.id),
            statement=row.statement,
            quote=row.quote,
            asserted_by=effective_source_class(row, brand, copies),
            as_of=row.as_of,
            support=row.support,
            note=row.support_note,
            url=row.document.final_url,
            title=row.document.title,
        )
        for row in rows
    ]
