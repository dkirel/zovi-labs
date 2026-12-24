"""Find claims that disagree and settle them only where a rule allows it."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from itertools import combinations
from typing import Literal

from pydantic import BaseModel

from prospector.evidence.types import ClaimView

Resolution = Literal["later_state", "government_record", "unresolved"]
# Pages read days apart describe the same moment, so a small gap does not explain a difference.
MIN_GAP_DAYS = 60


class Conflict(BaseModel):
    claim_a: str
    claim_b: str
    resolution: Resolution
    winner: str | None = None
    reason: str


def find_conflicts(claims: Sequence[ClaimView]) -> list[Conflict]:
    """Compare current claims pairwise. Nothing is averaged or chosen silently."""
    current = [claim for claim in claims if not claim.stale]
    conflicts: list[Conflict] = []
    for left, right in combinations(sorted(current, key=lambda claim: claim.id), 2):
        if {left.ownership_signal, right.ownership_signal} == {
            "institutional_or_parent",
            "independent_owner",
        }:
            conflicts.append(
                Conflict(
                    claim_a=left.id,
                    claim_b=right.id,
                    resolution="unresolved",
                    reason="sources disagree about who owns or funds the business",
                )
            )
        elif (
            left.fact_key
            and left.fact_key == right.fact_key
            and left.fact_value
            and right.fact_value
            and left.fact_value.casefold().strip() != right.fact_value.casefold().strip()
        ):
            conflicts.append(_settle_fact(left, right))
    return conflicts


def _settle_fact(left: ClaimView, right: ClaimView) -> Conflict:
    difference = f"{left.fact_key}: {left.fact_value!r} against {right.fact_value!r}"
    if left.as_of and right.as_of and abs((left.as_of - right.as_of).days) >= MIN_GAP_DAYS:
        later = max(left, right, key=lambda claim: claim.as_of or date.min)
        return Conflict(
            claim_a=left.id,
            claim_b=right.id,
            resolution="later_state",
            winner=later.id,
            reason=f"{difference}; the later one is current",
        )
    official = [claim for claim in (left, right) if claim.source_class == "government"]
    if len(official) == 1:
        return Conflict(
            claim_a=left.id,
            claim_b=right.id,
            resolution="government_record",
            winner=official[0].id,
            reason=f"{difference}; the government record is preferred",
        )
    return Conflict(claim_a=left.id, claim_b=right.id, resolution="unresolved", reason=difference)


def excluded_by_conflicts(conflicts: Sequence[Conflict]) -> tuple[set[str], set[str]]:
    """Return (superseded, disputed) claim IDs. Neither kind can support a result."""
    superseded: set[str] = set()
    disputed: set[str] = set()
    for conflict in conflicts:
        pair = {conflict.claim_a, conflict.claim_b}
        if conflict.winner is None:
            disputed |= pair
        else:
            superseded |= pair - {conflict.winner}
    return superseded, disputed - superseded
