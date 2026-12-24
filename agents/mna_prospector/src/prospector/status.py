"""Candidate status transitions. Nothing else may assign `Candidate.status`."""

from __future__ import annotations

import uuid
from collections.abc import Iterable
from typing import get_args

from sqlalchemy.orm import Session

from prospector.db.models import Candidate
from prospector.steps.score import CandidateOutcome

OUTCOMES: frozenset[str] = frozenset(get_args(CandidateOutcome))

TRANSITIONS: dict[str, frozenset[str]] = {
    "discovered": frozenset({"resolved"}),
    "resolved": frozenset({"screened_out", "queued"}),
    "screened_out": frozenset({"queued"}),
    "queued": frozenset({"investigating"}),
    "investigating": OUTCOMES | {"failed"},
    "failed": frozenset({"queued", "investigating"}),
    "recommended": frozenset({"decided", "queued"}),
    "decided": frozenset({"queued"}),
    **{status: frozenset({"queued", "decided"}) for status in OUTCOMES - {"recommended"}},
}


class InvalidTransitionError(ValueError):
    """A status change the workflow does not allow."""


def add_candidate(
    session: Session,
    campaign_id: uuid.UUID,
    brand_id: uuid.UUID,
    channels: Iterable[str],
    anchors: Iterable[str] = (),
) -> Candidate:
    """Add a brand to a campaign. It is already grouped, so it starts as resolved."""
    candidate = Candidate(
        campaign_id=campaign_id,
        brand_id=brand_id,
        status="discovered",
        discovery_channels=sorted(channels),
        anchors=sorted(anchors),
    )
    session.add(candidate)
    transition(candidate, "resolved")
    return candidate


def transition(candidate: Candidate, new_status: str, reason: str | None = None) -> None:
    """Move a candidate to `new_status`. Repeating the current status is a no-op, for resumes."""
    if candidate.status != new_status:
        if new_status not in TRANSITIONS.get(candidate.status, frozenset()):
            raise InvalidTransitionError(f"{candidate.status} -> {new_status} is not allowed")
        candidate.status = new_status
    candidate.status_reason = reason
