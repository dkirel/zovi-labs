"""The checker: does the quoted text really support the claim?"""

from __future__ import annotations

from typing import Any, Literal

from agents_common.prompting import sections, untrusted
from agents_common.schemas import StrictModel
from prospector.db.models import Claim
from prospector.evidence.quotes import quote_context
from prospector.evidence.types import ClaimType, OwnershipSignal, SourceClass


class VerifyResponse(StrictModel):
    same_business: bool
    support: Literal["supported", "partial", "unsupported", "contradicted"]
    source_class: SourceClass
    claim_type: ClaimType
    ownership_signal: OwnershipSignal
    narrower_statement: str | None
    note: str


def verify_check(response: VerifyResponse) -> None:
    if response.support == "partial" and not (response.narrower_statement or "").strip():
        raise ValueError("partial support needs a narrower_statement")


def verify_task(claim: Claim, profile: dict[str, Any]) -> str:
    """Everything the checker sees. It never sees how the claim was found."""
    document = claim.document
    return sections(
        {
            "Business": untrusted(sections({"Profile": profile})),
            "Statement": untrusted(claim.statement),
            "Quote": untrusted(claim.quote),
            "Text around the quote": untrusted(quote_context(claim.quote, document.text)),
            "Page": untrusted(
                f"title: {document.title or 'none'}\nurl: {document.final_url}\n"
                f"published: {document.published_on or 'unknown'}\n"
                f"kind: {document.source_type}"
            ),
        }
    )
