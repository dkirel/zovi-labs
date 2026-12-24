"""Show checked evidence to a model."""

from __future__ import annotations

from prospector.evidence.pack import EvidencePack
from prospector.prompting import sections, untrusted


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
