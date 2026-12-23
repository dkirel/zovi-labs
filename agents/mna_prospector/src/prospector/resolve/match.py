"""Decide which places and leads belong to one brand."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from itertools import combinations
from typing import Literal

from rapidfuzz import fuzz

from prospector.config import FranchiseConfig
from prospector.resolve.normalize import normalize_address, normalize_name, normalize_phone
from prospector.sources.urls import host_matches, host_of, registrable_domain

Decision = Literal["same", "different", "review"]
# A domain is judged by its listings' names only when there are enough of them to compare.
MIN_LISTINGS_TO_JUDGE = 4
SAME_FAMILY_NAME = 80
MIN_FAMILY_SHARE = 0.4


@dataclass(frozen=True)
class Record:
    """One place or lead, ready to compare."""

    key: str
    name: str
    domain: str | None
    phones: frozenset[str]
    address: str
    locality: str


def make_record(
    key: str,
    name: str,
    website: str | None,
    phones: Iterable[str],
    address: str | None,
    locality: str | None,
    shared_hosts: Sequence[str],
) -> Record:
    return Record(
        key=key,
        name=normalize_name(name),
        domain=own_domain(website, shared_hosts),
        phones=frozenset(phone for raw in phones if (phone := normalize_phone(raw))),
        address=normalize_address(address),
        locality=(locality or "").casefold().strip(),
    )


def own_domain(website: str | None, shared_hosts: Sequence[str]) -> str | None:
    """The business's own domain, or None for a missing site or a host shared by many."""
    if not website or host_matches(host_of(website), shared_hosts):
        return None
    return registrable_domain(website)


@dataclass(frozen=True)
class Link:
    left: str
    right: str
    method: str
    confidence: float


def compare(
    left: Record, right: Record, merge_at: float, review_at: float
) -> tuple[Decision, str, float]:
    """Compare two records that may be the same brand. Returns the decision, method and score."""
    if left.domain and left.domain == right.domain:
        return "same", "domain", 1.0
    if left.domain and right.domain:
        # Two different own websites are strong evidence of two businesses.
        return "different", "domain", 1.0
    name = fuzz.token_sort_ratio(left.name, right.name)
    same_phone = bool(left.phones & right.phones)
    same_address = bool(left.address) and left.address == right.address
    evidence = same_phone or same_address
    method = "phone" if same_phone else "address" if same_address else "name"
    if name >= merge_at and evidence:
        return "same", method, name / 100
    if (evidence and name >= review_at) or (name >= merge_at and left.locality == right.locality):
        return "review", method, name / 100
    return "different", method, name / 100


def hosts_many_businesses(names: Sequence[str]) -> bool:
    """True when listings on one domain mostly have unrelated names.

    A brand's locations repeat its name. A booking tool's or site builder's customers do not, and
    no fixed list can name every such host.
    """
    if len(names) < MIN_LISTINGS_TO_JUDGE:
        return False
    family = max(
        sum(fuzz.token_set_ratio(name, other) >= SAME_FAMILY_NAME for other in names)
        for name in set(names)
    )
    return family / len(names) < MIN_FAMILY_SHARE


def drop_shared_domains(records: Iterable[Record]) -> dict[str, Record]:
    """Forget domains that belong to a platform instead of to the business listed there."""
    by_key = {record.key: record for record in records}
    names: dict[str, list[str]] = defaultdict(list)
    for record in by_key.values():
        if record.domain:
            names[record.domain].append(record.name)
    shared = {domain for domain, listed in names.items() if hosts_many_businesses(listed)}
    return {
        key: replace(record, domain=None) if record.domain in shared else record
        for key, record in by_key.items()
    }


def candidate_pairs(records: Sequence[Record]) -> list[tuple[Record, Record]]:
    """Pairs worth comparing: a shared phone, address, or name within one locality."""
    blocks: dict[tuple[str, str], list[Record]] = defaultdict(list)
    for record in records:
        for phone in record.phones:
            blocks["phone", phone].append(record)
        if record.address:
            blocks["address", f"{record.address}|{record.locality}"].append(record)
        if record.name:
            blocks["name", f"{record.name.split()[0]}|{record.locality}"].append(record)
    pairs: dict[tuple[str, str], tuple[Record, Record]] = {}
    for block in blocks.values():
        for left, right in combinations(sorted(block, key=lambda item: item.key), 2):
            if not (left.domain and right.domain):
                pairs[left.key, right.key] = (left, right)
    return [pairs[key] for key in sorted(pairs)]


def franchise_match(name: str, website: str | None, franchises: FranchiseConfig) -> str | None:
    """Return the listed chain that a brand belongs to, if any."""
    host = host_of(website) if website else ""
    for domain in franchises.domains:
        if host and host_matches(host, [domain]):
            return domain
    normalized = normalize_name(name)
    for chain in franchises.names:
        listed = normalize_name(chain)
        # Chains add a location after their name, as in "Chain Name - Brickell". A one-word name
        # is too likely to begin an unrelated business's name, so it must match exactly.
        if normalized == listed or (" " in listed and normalized.startswith(f"{listed} ")):
            return chain
    return None
