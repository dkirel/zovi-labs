"""Group pages that share one origin, so that copies count once."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

SHINGLE_WORDS = 5
MIN_SHINGLES = 20


@dataclass(frozen=True)
class Source:
    """What is needed to tell whether two pages are the same source."""

    document_id: str
    domain: str
    text: str


def shingles(text: str) -> frozenset[str]:
    words = re.findall(r"\w+", text.casefold())
    return frozenset(
        " ".join(words[index : index + SHINGLE_WORDS])
        for index in range(len(words) - SHINGLE_WORDS + 1)
    )


def similarity(left: frozenset[str], right: frozenset[str]) -> float:
    """Share of the shorter text found in the longer one.

    This also catches a press release reprinted inside a longer page.
    """
    smaller = min(len(left), len(right))
    return len(left & right) / smaller if smaller >= MIN_SHINGLES else 0.0


def origin_groups(sources: Sequence[Source], threshold: float) -> dict[str, str]:
    """Map each document ID to an origin ID.

    Pages on one domain share an origin: two articles from one newspaper are not two
    independent sources.
    """
    parent = {source.document_id: source.document_id for source in sources}

    def find(item: str) -> str:
        while parent[item] != item:
            item = parent[item]
        return item

    prints = {source.document_id: shingles(source.text) for source in sources}
    for index, left in enumerate(sources):
        for right in sources[index + 1 :]:
            same_domain = left.domain == right.domain
            if (
                same_domain
                or similarity(prints[left.document_id], prints[right.document_id]) >= threshold
            ):
                roots = sorted((find(left.document_id), find(right.document_id)))
                parent[roots[1]] = roots[0]
    return {source.document_id: find(source.document_id) for source in sources}
