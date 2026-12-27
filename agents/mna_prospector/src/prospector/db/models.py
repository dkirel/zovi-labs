"""Tables in the `prospector` schema. Alembic owns the real schema; keep the two in step."""

from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any

from sqlalchemy import ForeignKey, String, UniqueConstraint, false
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from agents_common.db import COLUMN_TYPES, ModelCallRecord, Record, schema_metadata
from agents_common.utils.clock import utc_now

SCHEMA = "prospector"


class Base(Record, DeclarativeBase):
    metadata = schema_metadata(SCHEMA)
    type_annotation_map = COLUMN_TYPES


def _fk(target: str, **kwargs: Any) -> Any:
    return mapped_column(ForeignKey(f"{SCHEMA}.{target}.id"), index=True, **kwargs)


class Campaign(Base):
    __tablename__ = "campaigns"

    name: Mapped[str] = mapped_column(unique=True)
    focus: Mapped[str]
    geography: Mapped[str]
    config_hash: Mapped[str]
    resolved_config: Mapped[dict[str, Any]]


class Place(Base):
    __tablename__ = "places"

    overture_id: Mapped[str] = mapped_column(unique=True)
    release: Mapped[str]
    name: Mapped[str]
    address: Mapped[str | None]
    locality: Mapped[str | None]
    region: Mapped[str | None]
    postcode: Mapped[str | None]
    lat: Mapped[float]
    lon: Mapped[float]
    taxonomy_primary: Mapped[str | None]
    taxonomy_hierarchy: Mapped[list[str]]
    basic_category: Mapped[str | None]
    operating_status: Mapped[str | None]
    confidence: Mapped[float | None]
    website: Mapped[str | None]
    socials: Mapped[list[str]]
    phones: Mapped[list[str]]
    source_attribution: Mapped[list[Any]]


class ReferenceSet(Base):
    """Data that `prospector sync` derived from a public source."""

    __tablename__ = "reference_sets"
    __table_args__ = (UniqueConstraint("kind", "key"),)

    kind: Mapped[str] = mapped_column(String(32))
    key: Mapped[str]
    fetched_at: Mapped[datetime]
    content: Mapped[dict[str, Any]]


class Document(Base):
    __tablename__ = "documents"

    url: Mapped[str] = mapped_column(index=True)
    final_url: Mapped[str]
    fetched_at: Mapped[datetime]
    published_on: Mapped[date | None]
    is_post: Mapped[bool] = mapped_column(default=False, server_default=false())
    title: Mapped[str | None]
    content_hash: Mapped[str]
    text: Mapped[str]
    links: Mapped[list[Any]]
    asset_hosts: Mapped[list[str]]
    source_type: Mapped[str] = mapped_column(String(32))


class Lead(Base):
    __tablename__ = "leads"
    __table_args__ = (UniqueConstraint("campaign_id", "name", "document_id"),)

    campaign_id: Mapped[uuid.UUID] = _fk("campaigns")
    name: Mapped[str]
    url: Mapped[str | None]
    place_name: Mapped[str | None]
    query: Mapped[str]
    anchor: Mapped[str]
    quote: Mapped[str]
    document_id: Mapped[uuid.UUID] = _fk("documents")
    brand_id: Mapped[uuid.UUID | None] = _fk("brands")


class Brand(Base):
    __tablename__ = "brands"

    name: Mapped[str]
    primary_domain: Mapped[str | None] = mapped_column(unique=True)
    website: Mapped[str | None]


class BrandPlace(Base):
    __tablename__ = "brand_places"
    __table_args__ = (UniqueConstraint("place_id"),)

    brand_id: Mapped[uuid.UUID] = _fk("brands")
    place_id: Mapped[uuid.UUID] = _fk("places")
    match_method: Mapped[str] = mapped_column(String(32))
    confidence: Mapped[float]
    place: Mapped[Place] = relationship()


class Candidate(Base):
    __tablename__ = "candidates"
    __table_args__ = (UniqueConstraint("campaign_id", "brand_id"),)

    campaign_id: Mapped[uuid.UUID] = _fk("campaigns")
    brand_id: Mapped[uuid.UUID] = _fk("brands")
    status: Mapped[str] = mapped_column(String(32), index=True)
    status_reason: Mapped[str | None]
    discovery_channels: Mapped[list[str]]
    anchors: Mapped[list[str]]
    interest: Mapped[str | None] = mapped_column(String(16))
    screen_quote: Mapped[str | None]
    brand: Mapped[Brand] = relationship()


class Run(Base):
    __tablename__ = "runs"

    candidate_id: Mapped[uuid.UUID] = _fk("candidates")
    status: Mapped[str] = mapped_column(String(32))
    force_brief: Mapped[bool] = mapped_column(default=False)
    prompt_versions: Mapped[dict[str, Any]]
    started_at: Mapped[datetime] = mapped_column(default=utc_now)
    ended_at: Mapped[datetime | None]
    stop_reason: Mapped[str | None]
    cost_usd: Mapped[float] = mapped_column(default=0.0)
    candidate: Mapped[Candidate] = relationship()


class Claim(Base):
    __tablename__ = "claims"

    brand_id: Mapped[uuid.UUID] = _fk("brands")
    run_id: Mapped[uuid.UUID] = _fk("runs")
    parent_id: Mapped[uuid.UUID | None] = _fk("claims")
    question_id: Mapped[str]
    topic: Mapped[str]
    claim_type: Mapped[str] = mapped_column(String(32))
    statement: Mapped[str]
    value_json: Mapped[dict[str, Any] | None]
    quote: Mapped[str]
    document_id: Mapped[uuid.UUID] = _fk("documents")
    source_class: Mapped[str] = mapped_column(String(32))
    ownership_signal: Mapped[str] = mapped_column(String(32), default="none")
    temporal_kind: Mapped[str] = mapped_column(String(16))
    as_of: Mapped[date | None]
    support: Mapped[str] = mapped_column(String(16), default="unchecked")
    support_note: Mapped[str | None]
    document: Mapped[Document] = relationship()


class ClaimConflict(Base):
    __tablename__ = "claim_conflicts"
    __table_args__ = (UniqueConstraint("run_id", "claim_a_id", "claim_b_id"),)

    run_id: Mapped[uuid.UUID] = _fk("runs")
    claim_a_id: Mapped[uuid.UUID] = _fk("claims")
    claim_b_id: Mapped[uuid.UUID] = _fk("claims")
    resolution: Mapped[str] = mapped_column(String(32))
    winning_claim_id: Mapped[uuid.UUID | None] = _fk("claims")
    reason: Mapped[str]


class GateResult(Base):
    __tablename__ = "gate_results"
    __table_args__ = (UniqueConstraint("run_id", "gate"),)

    run_id: Mapped[uuid.UUID] = _fk("runs")
    gate: Mapped[str]
    result: Mapped[str] = mapped_column(String(16))
    basis: Mapped[str | None]
    claim_ids: Mapped[list[str]]
    adjustments: Mapped[list[str]]
    rationale: Mapped[str]


class DimensionGrade(Base):
    __tablename__ = "dimension_grades"
    __table_args__ = (UniqueConstraint("run_id", "dimension"),)

    run_id: Mapped[uuid.UUID] = _fk("runs")
    dimension: Mapped[str]
    grade: Mapped[int | None]
    strength: Mapped[str | None] = mapped_column(String(16))
    claim_ids: Mapped[list[str]]
    adjustments: Mapped[list[str]]
    rationale: Mapped[str]


class Scorecard(Base):
    __tablename__ = "scorecards"
    __table_args__ = (UniqueConstraint("run_id"),)

    run_id: Mapped[uuid.UUID] = _fk("runs")
    fit: Mapped[float | None]
    coverage: Mapped[float]
    fit_floor: Mapped[float]
    fit_ceiling: Mapped[float]
    weak_share: Mapped[float | None]
    outcome: Mapped[str] = mapped_column(String(32))
    recommended: Mapped[bool]
    blockers: Mapped[list[str]]
    config_hash: Mapped[str]


class Brief(Base):
    __tablename__ = "briefs"
    __table_args__ = (UniqueConstraint("run_id"),)

    run_id: Mapped[uuid.UUID] = _fk("runs")
    content_json: Mapped[dict[str, Any]]


class ModelCall(ModelCallRecord, Base):
    __tablename__ = "model_calls"

    run_id: Mapped[uuid.UUID | None] = _fk("runs")
