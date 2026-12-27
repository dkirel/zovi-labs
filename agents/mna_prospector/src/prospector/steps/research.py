"""What the investigator is told about a business before each stage of research."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from datetime import date
from typing import Any

from agents_common.prompting import sections, untrusted
from prospector.config import Budget, FocusConfig
from prospector.db.models import Brand, Place
from prospector.evidence.pack import EvidencePack

MAX_LOCATIONS_LISTED = 15


def business_profile(brand: Brand, places: Iterable[Place]) -> dict[str, Any]:
    listed = sorted(places, key=lambda place: place.overture_id)[:MAX_LOCATIONS_LISTED]
    return {
        "name": brand.name,
        "website": brand.website,
        "listed_locations": [
            f"{place.name}, {place.address or 'no address'}, {place.locality or ''}"
            for place in listed
        ],
    }


def research_task(
    profile: Mapping[str, Any],
    focus: FocusConfig,
    questions: Mapping[str, str],
    topics: Collection[str],
    budget: Budget,
    pack: EvidencePack,
    pages: Mapping[str, str],
    today: date,
) -> str:
    established = "\n".join(f"- {claim.statement}" for claim in pack.usable.values())
    return sections(
        {
            "Business": untrusted(sections({"Profile": profile}), source="business directory"),
            "Target": focus.target(),
            "Questions, most important first": questions,
            "Freshness topics": sorted(topics),
            "Limits": f"{budget.tool_calls} searches, fetches and scans in total, of which "
            f"at most {budget.fetches} may be new page fetches.",
            "Already established": untrusted(established or "Nothing yet."),
            "Pages already stored": pages or "None.",
            "Today": str(today),
        }
    )
