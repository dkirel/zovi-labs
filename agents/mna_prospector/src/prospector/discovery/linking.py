"""Decide which places and leads are one brand."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping

from agents_common.llm.errors import BudgetExceededError, ModelCallError
from agents_common.llm.gateway import CallContext
from agents_common.prompting import sections, untrusted
from agents_common.schemas import StrictModel
from prospector.config import MatchingConfig
from prospector.discovery.report import DiscoveryReport
from prospector.resolve.match import Link, Record, candidate_pairs, compare
from prospector.services import Services
from workflows_shared.logging import get_logger

logger = get_logger(__name__)

PLACE_PREFIX = "place:"
LEAD_PREFIX = "search:"
MODEL_CONFIDENCE = 0.75


class PairResponse(StrictModel):
    same_brand: bool
    reason: str


def link_records(
    services: Services, records: Mapping[str, Record], report: DiscoveryReport, paid: bool
) -> list[Link]:
    """Link records by domain, then by rule, and ask the model only about unclear pairs."""
    links = _links_by_domain(records.values())
    counts: Counter[str] = Counter(domain=len(links))
    by_rule, unclear = _links_by_rule(services.config.sources.matching, records.values())
    links += by_rule
    counts.update(link.method for link in by_rule)
    asked = unclear[: services.config.sources.matching.max_model_calls] if paid else []
    counts["unclear pairs left separate"] = len(unclear) - len(asked)
    for left, right in asked:
        try:
            same = _ask_model(services, left, right)
        except BudgetExceededError as error:
            report.stopped_early = str(error)
            break
        except ModelCallError as error:
            logger.warning("match call failed, records kept separate: %s", error)
            continue
        counts["model: same" if same else "model: different"] += 1
        if same:
            links.append(Link(left.key, right.key, "model", MODEL_CONFIDENCE))
    report.matching = dict(counts)
    return links


def _links_by_domain(records: Iterable[Record]) -> list[Link]:
    by_domain: dict[str, list[Record]] = defaultdict(list)
    for record in sorted(records, key=lambda item: item.key):
        if record.domain:
            by_domain[record.domain].append(record)
    return [
        Link(group[0].key, item.key, "domain", 1.0)
        for group in by_domain.values()
        for item in group[1:]
    ]


def _links_by_rule(
    matching: MatchingConfig, records: Collection[Record]
) -> tuple[list[Link], list[tuple[Record, Record]]]:
    """Certain links, and the pairs that the rules cannot settle, most similar first."""
    one_business = _names_of_one_business(records)
    links: list[Link] = []
    unclear: list[tuple[Record, Record, float]] = []
    for left, right in candidate_pairs(list(records)):
        decision, method, score = compare(
            left, right, matching.merge_threshold, matching.review_threshold
        )
        lead_involved = any(record.key.startswith(LEAD_PREFIX) for record in (left, right))
        same_name = left.name == right.name and (left.name, left.locality) in one_business
        if decision == "review" and lead_involved and same_name:
            # A lead has no phone or address, so an exact name in one city is the best match.
            decision, method = "same", "name"
        if decision == "same":
            links.append(Link(left.key, right.key, method, score))
        elif decision == "review":
            unclear.append((left, right, score))
    unclear.sort(key=lambda pair: (-pair[2], pair[0].key, pair[1].key))
    return links, [(left, right) for left, right, _ in unclear]


def _names_of_one_business(records: Iterable[Record]) -> set[tuple[str, str]]:
    """Name and town pairs that do not occur with two different websites."""
    domains: dict[tuple[str, str], set[str]] = defaultdict(set)
    for record in records:
        if record.name and record.locality:
            own = {record.domain} if record.domain else set[str]()
            domains[record.name, record.locality] |= own
    return {key for key, found in domains.items() if len(found) < 2}


def _ask_model(services: Services, left: Record, right: Record) -> bool:
    answer = services.gateway.structured(
        "match",
        sections({"Records": untrusted(sections({"A": str(left), "B": str(right)}))}),
        PairResponse,
        CallContext(stage="resolve"),
    )
    return answer.same_brand


def group_records(records: Mapping[str, Record], links: Iterable[Link]) -> list[list[str]]:
    """Join linked records, never putting two different own domains in one brand."""
    group_of: dict[str, list[str]] = {key: [key] for key in records}
    domain_of = {key: {record.domain} - {None} for key, record in records.items()}
    for link in sorted(links, key=lambda item: -item.confidence):
        left, right = group_of[link.left], group_of[link.right]
        if left is right:
            continue
        domains = {domain for key in (left[0], right[0]) for domain in domain_of[key]}
        if len(domains) > 1:
            continue
        left += right
        for key in right:
            group_of[key] = left
        domain_of[left[0]] = domains
    unique = {id(group): sorted(group) for group in group_of.values()}
    return sorted(unique.values())
