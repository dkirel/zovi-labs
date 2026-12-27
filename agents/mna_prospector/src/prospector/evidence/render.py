"""Show pages and checked evidence to a model."""

from __future__ import annotations

from agents_common.prompting import sections, untrusted
from prospector.db.models import Document
from prospector.evidence.pack import EvidencePack


def render_page(
    document: Document, *, max_chars: int, links_title: str, max_links: int | None = None
) -> str:
    links = "\n".join(f"- {link['text']} | {link['url']}" for link in document.links[:max_links])
    text = document.text[:max_chars]
    return untrusted(
        f"{document.title or ''}\n\n{text}\n\n{links_title}:\n{links}", url=document.final_url
    )


def render_claims(pack: EvidencePack) -> str:
    fields = {
        "id",
        "question_id",
        "claim_type",
        "statement",
        "quote",
        "source_class",
        "ownership_signal",
        "as_of",
        "origin",
        "url",
        "title",
    }
    usable = [claim.model_dump(mode="json", include=fields) for claim in pack.usable.values()]
    return untrusted(sections({"Claims": usable}) if usable else "No checked claims.")


def render_conflicts(pack: EvidencePack) -> str:
    lines = [
        f"- {pack.claims[item.claim_a].statement} / {pack.claims[item.claim_b].statement}: "
        f"{item.reason}"
        for item in pack.disputed_conflicts()
    ]
    return untrusted("\n".join(lines) or "None.")
