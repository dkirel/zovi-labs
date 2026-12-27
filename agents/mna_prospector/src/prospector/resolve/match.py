"""Decide which places and leads belong to one brand."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, replace
from itertools import combinations
from typing import Literal

from rapidfuzz import fuzz

from agents_common.utils.urls import registrable_domain
from prospector.resolve.normalize import normalize_address, normalize_name, normalize_phone

Decision = Literal["same", "different", "review"]
# A domain is judged by its listings' names only when there are enough of them to compare.
MIN_LISTINGS_TO_JUDGE = 4
SAME_FAMILY_NAME = 80
MIN_BRAND_LENGTH = 3
MIN_BRANDED_SHARE = 0.75
MAX_SHARED_HOST_NAME_SHARE = 0.4
MIN_WORDS_OF_CHAIN_NAME = 3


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
    shared_hosts: Collection[str],
) -> Record:
    return Record(
        key=key,
        name=normalize_name(name),
        domain=own_domain(website, shared_hosts),
        phones=frozenset(phone for raw in phones if (phone := normalize_phone(raw))),
        address=normalize_address(address),
        locality=(locality or "").casefold().strip(),
    )


def own_domain(website: str | None, shared_hosts: Collection[str]) -> str | None:
    """The business's own domain, or None for a missing site or a host shared by many."""
    domain = registrable_domain(website) if website else None
    return None if domain in shared_hosts else domain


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


def name_share(domain: str, names: Sequence[str]) -> float:
    """The largest part of a domain's listings that carry one brand's name."""
    alike = max(
        sum(fuzz.token_set_ratio(name, other) >= SAME_FAMILY_NAME for other in names)
        for name in set(names)
    )
    # A short brand name followed by a location looks unrelated to the next one, as in "Oak
    # Downtown" and "Oak Riverside". The domain, such as oakcafe.com, shows that "Oak" is the brand.
    brands = [_brand_in_domain(domain, name) for name in names]
    named = max(
        sum(other.startswith(brand) for other in brands) if brand else 0 for brand in set(brands)
    )
    # Some platforms list their own places next to their customers, so this needs a clear majority.
    if named / len(names) < MIN_BRANDED_SHARE:
        named = 0
    return max(alike, named) / len(names)


def _brand_in_domain(domain: str, name: str) -> str:
    """The first words of the name that the domain also begins with, joined, or nothing."""
    label = _label(domain)
    words = name.split()
    for length in range(len(words), 0, -1):
        brand = "".join(words[:length])
        if label.startswith(brand):
            return brand if len(brand) >= MIN_BRAND_LENGTH and brand != "the" else ""
    return ""


def _label(domain: str) -> str:
    return domain.partition(".")[0].replace("-", "")


def hosts_many_businesses(domain: str, names: Sequence[str]) -> bool:
    """True when listings on one domain mostly have unrelated names.

    A brand's locations repeat its name. A booking tool's or site builder's customers do not.
    """
    return (
        len(names) >= MIN_LISTINGS_TO_JUDGE
        and name_share(domain, names) < MAX_SHARED_HOST_NAME_SHARE
    )


def drop_shared_domains(records: Iterable[Record]) -> dict[str, Record]:
    """Forget domains that belong to a platform instead of to the business listed there."""
    by_key = {record.key: record for record in records}
    names: dict[str, list[str]] = defaultdict(list)
    for record in by_key.values():
        if record.domain:
            names[record.domain].append(record.name)
    shared = {domain for domain, listed in names.items() if hosts_many_businesses(domain, listed)}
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


@dataclass(frozen=True)
class Chain:
    domain: str
    name: str
    locations: int


class ChainIndex:
    """Looks up the chain a business belongs to, by its website and its name."""

    def __init__(self, chains: Collection[Chain]) -> None:
        self._by_domain = {chain.domain: chain for chain in chains}
        self._by_name = {normalize_name(chain.name): chain for chain in chains}

    def find(
        self,
        name: str,
        website: str | None,
        shared_hosts: Collection[str],
        towns: Collection[str] = (),
    ) -> Chain | None:
        """The chain, or None when unsure. `towns` are where the business has locations."""
        domain = own_domain(website, shared_hosts)
        if domain is None:
            return self._named(name)
        if domain in self._by_domain:
            return self._by_domain[domain]
        # A location can have a website of its own, as in chain-springfield.com. Any other
        # website shows that a business only shares its name with the chain.
        chain = self._named(name, towns)
        return chain if chain and _label(domain).startswith(_label(chain.domain)) else None

    def _named(self, name: str, towns: Collection[str] = ()) -> Chain | None:
        """The chain with this name. Chains often add a location to it: "Chain Name - Airport".

        A short chain name is likely to begin an unrelated business's name, so only one of the
        `towns` may follow it.
        """
        words = normalize_name(name).split()
        places = {"", *(normalize_name(town) for town in towns)}
        for length in range(len(words), 0, -1):
            chain = self._by_name.get(" ".join(words[:length]))
            rest = " ".join(words[length:])
            if chain and (length >= MIN_WORDS_OF_CHAIN_NAME or rest in places):
                return chain
        return None
