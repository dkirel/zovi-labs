"""Start, resume and close candidate runs."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from prospector.config import ResolvedConfig
from prospector.db.models import Brand, BrandPlace, Campaign, Candidate, Run
from prospector.graph import RECURSION_LIMIT
from prospector.llm import BudgetExceededError, ProviderSetupError, spent_so_far
from prospector.prompting import prompt_versions
from prospector.services import Services
from prospector.sources.urls import host_matches, host_of, normalize_url, registrable_domain
from prospector.status import OUTCOMES, transition
from prospector.steps.priority import QueueItem, investigation_order
from workflows_shared.logging import get_logger

logger = get_logger(__name__)

Graph = CompiledStateGraph[Any, Any, Any, Any]
DEFAULT_CONCURRENCY = 4


@dataclass(frozen=True)
class RunResult:
    run_id: uuid.UUID
    brand: str
    status: str
    cost_usd: float


def get_campaign(session: Session, config: ResolvedConfig) -> Campaign:
    """Find or create the campaign row, keeping its stored config current."""
    campaign = session.scalars(
        select(Campaign).where(Campaign.name == config.campaign.name)
    ).first()
    if campaign is None:
        campaign = Campaign(name=config.campaign.name)
        session.add(campaign)
    campaign.focus = config.focus.name
    campaign.geography = config.geography.name
    campaign.config_hash = config.config_hash
    campaign.resolved_config = config.model_dump(mode="json", exclude={"config_dir"})
    session.flush()
    return campaign


def queue_url(services: Services, url: str, name: str | None = None) -> uuid.UUID:
    """Queue one business by its website, creating the brand and candidate when new."""
    website = normalize_url(url)
    host = host_of(website)
    shared = host_matches(host, services.config.sources.shared_hosts)
    domain = None if shared else registrable_domain(website)
    if not host or (domain is None and not shared):
        raise ValueError(f"{url!r} is not a public website address")
    with services.sessions.begin() as session:
        campaign = get_campaign(session, services.config)
        same = Brand.primary_domain == domain if domain else Brand.website == website
        brand = session.scalars(select(Brand).where(same)).first()
        if brand is None:
            brand = Brand(name=name or domain or website, primary_domain=domain, website=website)
            session.add(brand)
            session.flush()
        candidate = session.scalars(
            select(Candidate).where(
                Candidate.campaign_id == campaign.id, Candidate.brand_id == brand.id
            )
        ).first()
        if candidate is None:
            candidate = Candidate(
                campaign_id=campaign.id,
                brand_id=brand.id,
                status="discovered",
                discovery_channels=["manual"],
                anchors=[],
            )
            session.add(candidate)
            transition(candidate, "resolved")
        if candidate.status != "investigating":
            transition(candidate, "queued", "requested by URL")
        session.flush()
        return candidate.id


def next_candidates(services: Services, limit: int) -> list[uuid.UUID]:
    """Queued candidates in investigation order."""
    with services.sessions() as session:
        campaign_id = _campaign_id(session, services.config)
        sites = (
            select(BrandPlace.brand_id, func.count().label("sites"))
            .group_by(BrandPlace.brand_id)
            .subquery()
        )
        rows = session.execute(
            select(Candidate, Brand.name, func.coalesce(sites.c.sites, 0))
            .join(Brand, Brand.id == Candidate.brand_id)
            .outerjoin(sites, sites.c.brand_id == Candidate.brand_id)
            .where(Candidate.campaign_id == campaign_id, Candidate.status == "queued")
        ).all()
    items = [
        QueueItem(str(candidate.id), name, candidate.interest or "normal", count)
        for candidate, name, count in rows
    ]
    campaign = services.config.campaign
    order = investigation_order(items, limit, campaign.exploration_share, campaign.sample_seed)
    return [uuid.UUID(key) for key in order]


def investigated_count(services: Services) -> int:
    """Candidates that already used an investigation slot in this campaign."""
    with services.sessions() as session:
        return session.scalars(
            select(func.count(func.distinct(Run.candidate_id)))
            .join(Candidate)
            .where(Candidate.campaign_id == _campaign_id(session, services.config))
        ).one()


def unfinished_runs(services: Services, include_failed: bool) -> list[uuid.UUID]:
    statuses = ["running", "paused", *(["failed"] if include_failed else [])]
    with services.sessions() as session:
        runs = session.scalars(
            select(Run)
            .join(Candidate)
            .where(
                Candidate.campaign_id == _campaign_id(session, services.config),
                Candidate.status.in_(["investigating", "failed"]),
                Run.status.in_(statuses),
            )
            .order_by(Run.started_at)
        ).all()
        # Only the newest run of a candidate can continue.
        return list({run.candidate_id: run.id for run in runs}.values())


def start_run(services: Services, candidate_id: uuid.UUID, *, force_brief: bool) -> uuid.UUID:
    with services.sessions.begin() as session:
        candidate = session.get_one(Candidate, candidate_id)
        transition(candidate, "investigating")
        run = Run(
            candidate_id=candidate_id,
            status="running",
            force_brief=force_brief,
            prompt_versions=prompt_versions(),
        )
        session.add(run)
        session.flush()
        return run.id


def execute_run(services: Services, graph: Graph, run_id: uuid.UUID) -> RunResult:
    """Run or resume one candidate.

    A spent command budget pauses the run, and other errors are stored on it.
    """
    config: RunnableConfig = {
        "configurable": {"thread_id": str(run_id)},
        "recursion_limit": RECURSION_LIMIT,
    }
    with services.sessions.begin() as session:
        run = session.get_one(Run, run_id)
        run.status = "running"
        run.stop_reason = None
        transition(run.candidate, "investigating")
        initial = {"run_id": str(run_id), "force_brief": run.force_brief}
    try:
        # With a checkpoint, `None` continues from it instead of starting again.
        started = bool(graph.get_state(config).values)
        graph.invoke(None if started else initial, config, durability="sync")
    except BudgetExceededError as error:
        if error.budget == "command":
            _close(services, run_id, "paused", "cost limit of the command reached")
        else:
            _close(services, run_id, "failed", str(error))
    except ProviderSetupError as error:
        # Nothing is wrong with this business, so its run stays open for the next command.
        _close(services, run_id, "paused", str(error))
        raise
    except Exception as error:
        logger.exception("run %s failed", run_id)
        _close(services, run_id, "failed", f"{type(error).__name__}: {error}")
    return _result(services, run_id)


def execute_runs(
    services: Services, graph: Graph, run_ids: Sequence[uuid.UUID], concurrency: int
) -> list[RunResult]:
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        return list(pool.map(lambda run_id: execute_run(services, graph, run_id), run_ids))


def investigate_queue(
    services: Services,
    graph: Graph,
    *,
    limit: int,
    concurrency: int = DEFAULT_CONCURRENCY,
    force_brief: bool = False,
    retry_failed: bool = False,
) -> list[RunResult]:
    """Finish interrupted runs first, then start new ones within the campaign's limit."""
    results = execute_runs(
        services, graph, unfinished_runs(services, retry_failed)[:limit], concurrency
    )
    slots = services.config.campaign.max_investigations - investigated_count(services)
    room = min(limit - len(results), slots)
    if room <= 0:
        return results
    pending = next_candidates(services, room)
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:

        def work(candidate_id: uuid.UUID) -> RunResult | None:
            # Once money has run out, leave the rest queued instead of opening runs that pause.
            meter = services.gateway.meter
            if meter.exhausted:
                return None
            run_id = start_run(services, candidate_id, force_brief=force_brief)
            return execute_run(services, graph, run_id)

        results += [result for result in pool.map(work, pending) if result is not None]
    return results


def _close(services: Services, run_id: uuid.UUID, status: str, reason: str) -> None:
    with services.sessions.begin() as session:
        run = session.get_one(Run, run_id)
        run.status = status
        run.stop_reason = reason[:2000]
        if status == "failed":
            run.ended_at = services.now()
            # The outcome may already be stored when the failure came after the last node.
            if run.candidate.status not in OUTCOMES:
                transition(run.candidate, "failed", reason[:500])


def _result(services: Services, run_id: uuid.UUID) -> RunResult:
    cost = spent_so_far(services.sessions, run_id)
    with services.sessions.begin() as session:
        run = session.get_one(Run, run_id)
        run.cost_usd = cost
        status = "paused" if run.status == "paused" else run.candidate.status
        return RunResult(run.id, run.candidate.brand.name, status, cost)


def _campaign_id(session: Session, config: ResolvedConfig) -> uuid.UUID | None:
    return session.scalars(select(Campaign.id).where(Campaign.name == config.campaign.name)).first()
