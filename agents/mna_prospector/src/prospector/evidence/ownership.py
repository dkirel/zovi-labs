"""Ownership and control rules. Both gates stay `unknown` without explicit evidence."""

from __future__ import annotations

from collections.abc import Sequence

from prospector.evidence.types import ClaimView, GateStatus

OWNERSHIP_CLAIM_TYPES = frozenset(
    {"ownership_statement", "investment_event", "acquisition_event", "franchise_statement"}
)


def basis_of(support: Sequence[ClaimView]) -> str:
    """Whose word a gate result rests on."""
    independent = any(claim.independent for claim in support)
    return "independent source" if independent else "company statement only"


def ownership_result(
    proposed: GateStatus, cited: Sequence[ClaimView], all_claims: Sequence[ClaimView]
) -> tuple[GateStatus, str | None, list[ClaimView], list[str]]:
    """Return the allowed result, its basis, the claims that support it and any adjustments."""
    notes: list[str] = []
    explicit = [claim for claim in cited if claim.claim_type in OWNERSHIP_CLAIM_TYPES]
    if len(explicit) < len(cited):
        notes.append("dropped claims that are not evidence of ownership")
    if proposed == "unknown":
        return "unknown", None, explicit, notes

    if any(
        claim.disputed and claim.claim_type in OWNERSHIP_CLAIM_TYPES and not claim.stale
        for claim in all_claims
    ):
        notes.append("unresolved ownership conflict")
        return "unknown", None, explicit, notes

    wanted = "institutional_or_parent" if proposed == "fail" else "independent_owner"
    support = [claim for claim in explicit if claim.usable and claim.ownership_signal == wanted]
    # A dated company page counts here, but an undated page elsewhere cannot settle a gate.
    support = [claim for claim in support if claim.dated]
    if not support:
        notes.append(f"no explicit current claim supports '{proposed}'")
        return "unknown", None, explicit, notes
    return proposed, basis_of(support), support, notes
