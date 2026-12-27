"""Cheap first screen: known chains, then the home page."""

from __future__ import annotations

import random
import uuid
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Literal

from sqlalchemy import select
from sqlalchemy.orm import joinedload

from agents_common.llm.errors import BudgetExceededError, ModelCallError
from agents_common.llm.gateway import CallContext
from agents_common.prompting import sections, untrusted
from agents_common.schemas import StrictModel
from agents_common.web.fetch import FetchError
from prospector.db.models import BrandPlace, Candidate, Place
from prospector.db.queries import save_campaign
from prospector.evidence.quotes import quote_problem
from prospector.services import Services
from prospector.status import transition
from workflows_shared.logging import get_logger

logger = get_logger(__name__)

MAX_HOMEPAGE_CHARS = 12_000
WORKERS = 8


class ScreenResponse(StrictModel):
    decision: Literal["keep", "screen_out"]
    failed_gate: str | None
    quote: str | None
    interest: Literal["high", "normal", "low"]
    reason: str


@dataclass(frozen=True)
class Verdict:
    status: Literal["queued", "screened_out"]
    reason: str
    interest: str | None = None
    quote: str | None = None
    page_read: bool = True


@dataclass
class ScreenReport:
    counts: Counter[str] = field(default_factory=Counter)
    by_channel: dict[str, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))
    not_screened: int = 0
    pages_not_read: int = 0
    stopped_early: str | None = None


@dataclass(frozen=True)
class ScreenItem:
    key: str
    group: str
    from_search: bool
    has_site: bool


def screening_order(items: Sequence[ScreenItem], limit: int, seed: int) -> list[str]:
    """Choose which brands get a home page read when there are more than the limit.

    Search leads go first because someone wrote about them. The rest are drawn in turn from each
    place category, in seeded random order, so that rare categories are not crowded out.
    """
    leads = sorted(item.key for item in items if item.from_search)
    groups: dict[str, list[ScreenItem]] = defaultdict(list)
    for item in sorted(items, key=lambda item: item.key):
        if not item.from_search:
            groups[item.group].append(item)
    shuffler = random.Random(seed)
    for group in groups.values():
        shuffler.shuffle(group)
        # Without a site there is nothing to screen on, so those brands wait.
        group.sort(key=lambda item: not item.has_site)
    chosen = leads[:limit]
    queues = [groups[name] for name in sorted(groups)]
    while queues and len(chosen) < limit:
        for queue in queues:
            if len(chosen) < limit:
                chosen.append(queue.pop(0).key)
        queues = [queue for queue in queues if queue]
    return chosen


def screen(services: Services, limit: int | None = None) -> ScreenReport:
    """Move resolved candidates to `queued` or `screened_out`."""
    report = ScreenReport()
    config = services.config
    items, done = _drop_chains(services, report)
    room = max(0, config.campaign.max_screened - done)
    if limit is not None:
        room = min(room, limit)
    chosen = screening_order(items, room, config.campaign.sample_seed)
    report.not_screened = len(items) - len(chosen)

    unread: list[str] = []

    def work(key: str) -> None:
        candidate_id = uuid.UUID(key)
        verdict = _screen_one(services, candidate_id)
        with services.sessions.begin() as session:
            candidate = session.get_one(Candidate, candidate_id, with_for_update=True)
            if candidate.status != "resolved":
                logger.info("skipped %s: another command has already screened it", candidate_id)
                return
            transition(candidate, verdict.status, verdict.reason)
            candidate.interest = verdict.interest
            candidate.screen_quote = verdict.quote
            _count(report, candidate, verdict.status)
        if not verdict.page_read:
            unread.append(key)

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for job in [pool.submit(work, key) for key in chosen]:
            try:
                job.result()
            except BudgetExceededError as error:
                report.stopped_early = str(error)
                report.not_screened += 1
    report.pages_not_read = len(unread)
    return report


def _drop_chains(services: Services, report: ScreenReport) -> tuple[list[ScreenItem], int]:
    """Screen out known chains. Returns the brands left, and how many were screened before."""
    reference = services.reference
    items: list[ScreenItem] = []
    with services.sessions.begin() as session:
        campaign_id = save_campaign(session, services.config).id
        candidates = session.scalars(
            select(Candidate)
            .where(Candidate.campaign_id == campaign_id)
            .options(joinedload(Candidate.brand))
            .with_for_update(of=Candidate)
        ).all()
        categories: dict[uuid.UUID, str] = {}
        towns: dict[uuid.UUID, set[str]] = defaultdict(set)
        for brand_id, category, town in session.execute(
            select(BrandPlace.brand_id, Place.taxonomy_primary, Place.locality).join(Place)
        ):
            categories[brand_id] = category or ""
            towns[brand_id].add(town or "")
        for candidate in candidates:
            if candidate.status != "resolved":
                continue
            brand = candidate.brand
            chain = reference.chains.find(
                brand.name, brand.website, reference.shared_hosts, towns[brand.id]
            )
            if chain:
                reason = f"chain: {chain.name}, {chain.locations} listings"
                transition(candidate, "screened_out", reason)
                _count(report, candidate, "screened_out: chain")
                continue
            items.append(
                ScreenItem(
                    str(candidate.id),
                    categories.get(brand.id, ""),
                    "search" in candidate.discovery_channels,
                    brand.website is not None,
                )
            )
        done = sum(1 for candidate in candidates if candidate.interest is not None)
    return items, done


def _count(report: ScreenReport, candidate: Candidate, outcome: str) -> None:
    report.counts[outcome] += 1
    for channel in candidate.discovery_channels:
        report.by_channel[channel][outcome] += 1


def _screen_one(services: Services, candidate_id: uuid.UUID) -> Verdict:
    """Screen on the home page. Every doubt or failure keeps the brand."""
    with services.sessions() as session:
        brand = session.get_one(Candidate, candidate_id).brand
    if not brand.website:
        return Verdict("queued", "kept: no website to screen", "low")
    try:
        document = services.documents.get(brand.website)
    except FetchError as error:
        return Verdict("queued", f"kept: home page not read ({error})", "low", page_read=False)
    focus = services.config.focus
    gates = {key: gate.question for key, gate in focus.gates.items() if gate.must_pass}
    page = f"{document.title or ''}\n{document.text}"[:MAX_HOMEPAGE_CHARS]
    try:
        answer = services.gateway.structured(
            "screen",
            sections(
                {
                    "Target": focus.target(),
                    "Gates": gates,
                    "Home page": untrusted(page, business=brand.name, url=document.final_url),
                }
            ),
            ScreenResponse,
            CallContext(stage="screen"),
        )
    except ModelCallError as error:
        logger.warning("screening %s failed: %s", brand.name, error)
        return Verdict("queued", "kept: the screen gave no usable answer", "normal")
    if answer.decision == "screen_out":
        grounded = answer.quote is not None and quote_problem(answer.quote, page) is None
        if grounded and answer.failed_gate in gates:
            reason = f"{answer.failed_gate}: {answer.reason}"
            return Verdict("screened_out", reason, answer.interest, answer.quote)
        return Verdict("queued", "kept: the mismatch was not backed by the page", "low")
    return Verdict("queued", answer.reason, answer.interest)
