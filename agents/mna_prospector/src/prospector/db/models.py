"""Tables in the `prospector` schema. Alembic owns the real schema; keep the two in step."""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Text,
    TypeDecorator,
    UniqueConstraint,
    Uuid,
    false,
)
from sqlalchemy.engine import Dialect
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

SCHEMA = "prospector"


def utcnow() -> datetime:
    return datetime.now(UTC)


class UtcDateTime(TypeDecorator[datetime]):
    """A timezone-aware timestamp on every backend; SQLite would otherwise drop the zone."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_result_value(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is not None and value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value


class Base(DeclarativeBase):
    metadata = MetaData(
        schema=SCHEMA,
        naming_convention={
            "ix": "ix_%(table_name)s_%(column_0_N_name)s",
            "uq": "uq_%(table_name)s_%(column_0_N_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s",
            "pk": "pk_%(table_name)s",
        },
    )
    type_annotation_map = {
        dict[str, Any]: JSON,
        list[Any]: JSON,
        list[str]: JSON,
        str: Text,
        datetime: UtcDateTime,
        date: Date,
        float: Float,
        bool: Boolean,
        int: Integer,
    }

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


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
    started_at: Mapped[datetime] = mapped_column(default=utcnow)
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


class ModelCall(Base):
    __tablename__ = "model_calls"

    run_id: Mapped[uuid.UUID | None] = _fk("runs")
    stage: Mapped[str | None] = mapped_column(String(32))
    role: Mapped[str] = mapped_column(String(32))
    model: Mapped[str]
    prompt_version: Mapped[str]
    request_key: Mapped[str] = mapped_column(String(64), unique=True)
    status: Mapped[str] = mapped_column(String(16), index=True)
    error: Mapped[str | None]
    response_json: Mapped[dict[str, Any] | None]
    input_tokens: Mapped[int] = mapped_column(default=0)
    output_tokens: Mapped[int] = mapped_column(default=0)
    cache_read_tokens: Mapped[int] = mapped_column(default=0)
    cache_write_tokens: Mapped[int] = mapped_column(default=0)
    web_search_requests: Mapped[int] = mapped_column(default=0)
    cost_usd: Mapped[float] = mapped_column(default=0.0)
    latency_ms: Mapped[int | None]
