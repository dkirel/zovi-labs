"""Build the checked evidence pack for a brand from stored claims."""

from __future__ import annotations

import uuid
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from urllib.parse import urlsplit

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from prospector.config import EvidencePolicy
from prospector.db.models import Brand, Claim, Document
from prospector.evidence.conflicts import Conflict, excluded_by_conflicts, find_conflicts
from prospector.evidence.dedupe import Source, origin_groups
from prospector.evidence.freshness import is_stale
from prospector.evidence.types import ClaimView
from prospector.sources.urls import host_matches, host_of, registrable_domain

SHORT_ID = 8


@dataclass(frozen=True)
class EvidencePack:
    """Supported claims by short ID, with every conflict between them."""

    claims: dict[str, ClaimView]
    conflicts: list[Conflict]

    @property
    def usable(self) -> dict[str, ClaimView]:
        return {key: claim for key, claim in self.claims.items() if claim.usable}

    def disputed_conflicts(self) -> list[Conflict]:
        return [conflict for conflict in self.conflicts if conflict.resolution == "unresolved"]


def short_id(claim_id: uuid.UUID) -> str:
    """The form shown to models and readers. It is unique within one brand's evidence."""
    return claim_id.hex[:SHORT_ID]


def is_company_page(document: Document, brand: Brand) -> bool:
    """True for the business's own pages, including one on a shared host."""
    host = host_of(document.final_url)
    if brand.primary_domain and host_matches(host, [brand.primary_domain]):
        return True
    if not brand.website or host != host_of(brand.website):
        return False
    # On a shared host, only the business's own section counts.
    own = urlsplit(brand.website).path.rstrip("/")
    path = urlsplit(document.final_url).path.rstrip("/")
    return path == own or path.startswith(f"{own}/")


def copies_of_company_text(
    session: Session, brand: Brand, documents: Iterable[Document], threshold: float
) -> set[uuid.UUID]:
    """Documents that reprint one of the brand's own stored pages, such as a press release.

    Only the text is compared. A newspaper that reprints a release may also have its own
    article, and that one stays independent.
    """
    site = brand.primary_domain or (host_of(brand.website) if brand.website else "")
    if not site:
        return set()
    stored = session.scalars(
        select(Document).where(Document.source_type == "web", Document.final_url.contains(site))
    )
    own = {page.id: page for page in stored if is_company_page(page, brand)}
    pages = own | {document.id: document for document in documents}
    groups = origin_groups(
        [Source(str(key), str(key), page.text) for key, page in pages.items()], threshold
    )
    company_groups = {groups[str(key)] for key in own}
    return {key for key in pages if key not in own and groups[str(key)] in company_groups}


def effective_source_class(claim: Claim, brand: Brand, copies: Collection[uuid.UUID]) -> str:
    """Limit what a source class may be, whatever the models said.

    A company's own site or a copy of its text never counts as independent, and only an official
    site or a registry record counts as government.
    """
    document = claim.document
    if document.source_type == "tech_scan":
        return "direct_observation"
    if document.source_type == "registry":
        return "government"
    if is_company_page(document, brand) or document.id in copies:
        return "self_reported"
    if claim.source_class == "government" and not host_of(document.final_url).endswith(".gov"):
        return "independent"
    # Nothing but the scanner observes a site directly.
    return "independent" if claim.source_class == "direct_observation" else claim.source_class


def _origin_domain(document: Document) -> str:
    if document.source_type == "tech_scan":
        return f"scan:{document.id}"
    return registrable_domain(document.final_url) or host_of(document.final_url)


def build_pack(claims: list[ClaimView], conflicts: list[Conflict] | None = None) -> EvidencePack:
    """Mark claims that a conflict rules out."""
    found = find_conflicts(claims) if conflicts is None else conflicts
    superseded, disputed = excluded_by_conflicts(found)
    marked = [
        claim.model_copy(
            update={
                "stale": claim.stale or claim.id in superseded,
                "disputed": claim.id in disputed,
            }
        )
        for claim in claims
    ]
    return EvidencePack({claim.id: claim for claim in marked}, found)


def load_pack(
    session: Session, brand_id: uuid.UUID, policy: EvidencePolicy, today: date
) -> EvidencePack:
    """Load every supported claim about a brand, from this run and earlier ones."""
    brand = session.get_one(Brand, brand_id)
    rows = session.scalars(
        select(Claim)
        .where(Claim.brand_id == brand_id, Claim.support == "supported")
        .options(joinedload(Claim.document))
        .order_by(Claim.created_at, Claim.id)
    ).all()
    documents = {row.document_id: row.document for row in rows}
    origins = origin_groups(
        [
            Source(str(document.id), _origin_domain(document), document.text)
            for document in documents.values()
        ],
        policy.near_duplicate_similarity,
    )
    copies = copies_of_company_text(
        session, brand, documents.values(), policy.near_duplicate_similarity
    )
    return build_pack([_view(row, brand, origins, copies, policy, today) for row in rows])


def _view(
    row: Claim,
    brand: Brand,
    origins: Mapping[str, str],
    copies: Collection[uuid.UUID],
    policy: EvidencePolicy,
    today: date,
) -> ClaimView:
    value = row.value_json or {}
    return ClaimView.model_validate(
        {
            "id": short_id(row.id),
            "question_id": row.question_id,
            "topic": row.topic,
            "claim_type": row.claim_type,
            "statement": row.statement,
            "quote": row.quote,
            "fact_key": value.get("key"),
            "fact_value": value.get("value"),
            "source_class": effective_source_class(row, brand, copies),
            "ownership_signal": row.ownership_signal,
            "temporal_kind": row.temporal_kind,
            "as_of": row.as_of,
            "origin": origins[str(row.document_id)],
            "url": row.document.final_url,
            "title": row.document.title,
            "dated": row.as_of is not None,
            "stale": is_stale(row.temporal_kind, row.topic, row.as_of, policy.max_age_days, today),
        }
    )
