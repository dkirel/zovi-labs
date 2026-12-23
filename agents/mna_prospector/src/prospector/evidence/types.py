"""The view of a stored claim that evidence rules work on."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict

ClaimType = Literal[
    "ownership_statement",
    "investment_event",
    "acquisition_event",
    "franchise_statement",
    "role_statement",
    "officer_listing",
    "operating_fact",
    "demand_signal",
    "community_signal",
    "technology_observation",
    "other",
]
SourceClass = Literal["self_reported", "government", "independent", "direct_observation"]
TemporalKind = Literal["event", "state"]
Support = Literal["unchecked", "supported", "partial", "unsupported", "contradicted"]
# What an ownership claim says about who owns or funds the business.
OwnershipSignal = Literal["none", "institutional_or_parent", "independent_owner"]

INDEPENDENT_CLASSES = frozenset({"independent", "government", "direct_observation"})


class ClaimView(BaseModel):
    """One supported claim with the facts about its source that the rules need."""

    model_config = ConfigDict(frozen=True)

    id: str
    question_id: str
    topic: str
    claim_type: ClaimType
    statement: str
    quote: str
    fact_key: str | None = None
    fact_value: str | None = None
    source_class: SourceClass
    ownership_signal: OwnershipSignal = "none"
    temporal_kind: TemporalKind
    as_of: date | None
    origin: str
    url: str
    title: str | None = None
    dated: bool = True
    stale: bool = False
    disputed: bool = False

    @property
    def independent(self) -> bool:
        return self.source_class in INDEPENDENT_CLASSES

    @property
    def usable(self) -> bool:
        """Current and undisputed, so it can support a gate result or a grade."""
        return not self.stale and not self.disputed
