"""Candidate status transitions. Nothing else may assign `Candidate.status`."""

from __future__ import annotations

from typing import get_args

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


def transition(candidate: Candidate, new_status: str, reason: str | None = None) -> None:
    """Move a candidate to `new_status`. Repeating the current status is a no-op, for resumes."""
    if candidate.status != new_status:
        if new_status not in TRANSITIONS.get(candidate.status, frozenset()):
            raise InvalidTransitionError(f"{candidate.status} -> {new_status} is not allowed")
        candidate.status = new_status
    candidate.status_reason = reason
