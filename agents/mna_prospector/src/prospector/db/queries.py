"""Lookups that several steps share."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from prospector.config import ResolvedConfig
from prospector.db.models import Brand, BrandPlace, Campaign, Claim, Place, Run


def find_campaign(session: Session, name: str) -> Campaign | None:
    return session.scalars(select(Campaign).where(Campaign.name == name)).first()


def save_campaign(session: Session, config: ResolvedConfig) -> Campaign:
    """Find or create the campaign row, keeping its stored config current."""
    campaign = find_campaign(session, config.campaign.name)
    if campaign is None:
        campaign = Campaign(name=config.campaign.name)
        session.add(campaign)
    campaign.focus = config.focus.name
    campaign.geography = config.geography.name
    campaign.config_hash = config.config_hash
    campaign.resolved_config = config.model_dump(mode="json", exclude={"config_dir"})
    session.flush()
    return campaign


def brand_of_run(session: Session, run_id: uuid.UUID) -> Brand:
    return session.get_one(Run, run_id).candidate.brand


def brand_places(session: Session, brand_id: uuid.UUID) -> Sequence[Place]:
    return session.scalars(
        select(Place)
        .join(BrandPlace, BrandPlace.place_id == Place.id)
        .where(BrandPlace.brand_id == brand_id)
    ).all()


def brand_claims(
    session: Session, brand_id: uuid.UUID, support: str | None = None
) -> Sequence[Claim]:
    """Claims about a brand from every run, oldest first, with their documents."""
    query = (
        select(Claim)
        .where(Claim.brand_id == brand_id)
        .options(joinedload(Claim.document))
        .order_by(Claim.created_at, Claim.id)
    )
    if support is not None:
        query = query.where(Claim.support == support)
    return session.scalars(query).all()


def next_unchecked_claim(session: Session, run_id: uuid.UUID) -> Claim | None:
    return session.scalars(
        select(Claim)
        .where(Claim.run_id == run_id, Claim.support == "unchecked")
        .options(joinedload(Claim.document))
        .order_by(Claim.created_at, Claim.id)
        .limit(1)
    ).first()


def cited_documents(session: Session, run_id: uuid.UUID) -> list[uuid.UUID]:
    """Documents that the run's claims quote, in the order they were first cited."""
    ids = session.scalars(
        select(Claim.document_id).where(Claim.run_id == run_id).order_by(Claim.created_at, Claim.id)
    )
    return list(dict.fromkeys(ids))
