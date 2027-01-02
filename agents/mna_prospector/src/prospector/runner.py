"""Start, resume and close candidate runs."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from agents_common.llm.errors import BudgetExceededError, ProviderSetupError
from agents_common.locks import Lock, LockLostError, hold_lock
from agents_common.utils.urls import normalize_url, registrable_domain
from prospector.config import ResolvedConfig
from prospector.db.models import Brand, BrandPlace, Candidate, Run
from prospector.db.queries import find_campaign, save_campaign
from prospector.graph import RECURSION_LIMIT
from prospector.llm import PROMPTS
from prospector.resolve.match import own_domain
from prospector.services import Services
from prospector.status import OUTCOMES, add_candidate, transition
from prospector.steps.priority import QueueItem, investigation_order
from workflows_shared.logging import get_logger

logger = get_logger(__name__)

Graph = CompiledStateGraph[Any, Any, Any, Any]
DEFAULT_CONCURRENCY = 4


class RunTakenError(RuntimeError):
    """Another command is working on this business, or has just finished it."""


@dataclass(frozen=True)
class RunResult:
    run_id: uuid.UUID
    brand: str
    status: str
    cost_usd: float
    stop_reason: str | None = None
    # Not the same as the status, which keeps an outcome that was stored before the failure.
    failed: bool = False


def queue_url(services: Services, url: str, name: str | None = None) -> uuid.UUID:
    """Queue one business by its website, creating the brand and candidate when new."""
    website = normalize_url(url)
    if registrable_domain(website) is None:
        raise ValueError(f"{url!r} is not a public website address")
    domain = own_domain(website, services.reference.shared_hosts)
    with services.sessions.begin() as session:
        campaign = save_campaign(session, services.config)
        same = Brand.primary_domain == domain if domain else Brand.website == website
        brand = session.scalars(select(Brand).where(same)).first()
        if brand is None:
            brand = Brand(name=name or domain or website, primary_domain=domain, website=website)
            session.add(brand)
            session.flush()
        candidate = session.scalars(
            select(Candidate)
            .where(Candidate.campaign_id == campaign.id, Candidate.brand_id == brand.id)
            .with_for_update()
        ).first()
        if candidate is None:
            candidate = add_candidate(session, campaign.id, brand.id, ["manual"])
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


def room_for_new(services: Services, wanted: int) -> int:
    """How many of the wanted investigations the campaign's limit still allows."""
    with services.sessions() as session:
        used = session.scalars(
            select(func.count(func.distinct(Run.candidate_id)))
            .join(Candidate)
            .where(Candidate.campaign_id == _campaign_id(session, services.config))
        ).one()
    return max(0, min(wanted, services.config.campaign.max_investigations - used))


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
    """Open a run for a queued candidate. Only one of several commands gets each of them."""
    with services.sessions.begin() as session:
        candidate = session.get_one(Candidate, candidate_id, with_for_update=True)
        if candidate.status != "queued":
            raise RunTakenError("another command has already started on this business")
        transition(candidate, "investigating")
        run = Run(
            candidate_id=candidate_id,
            status="running",
            force_brief=force_brief,
            prompt_versions=PROMPTS.versions(),
        )
        session.add(run)
        session.flush()
        return run.id


def execute_run(
    services: Services, graph: Graph, run_id: uuid.UUID, *, retry_failed: bool = False
) -> RunResult:
    """Run or resume one candidate.

    A spent command budget pauses the run, and other errors are stored on it. Raises
    `RunTakenError`, and changes nothing more, if another command has or may have the run.
    """
    with _claim(services, run_id, retry_failed) as lock:
        with services.sessions() as session:
            brand = session.get_one(Run, run_id).candidate.brand.name
        with services.tracing.trace(brand, {"business": brand}) as store_result:
            result = _execute(services, graph, run_id, lock)
            # `_execute` stores most errors on the run instead of raising them.
            store_result(
                {
                    "status": result.status,
                    "cost_usd": result.cost_usd,
                    "stop_reason": result.stop_reason,
                },
                error=(result.stop_reason or "failed") if result.failed else None,
            )
            return result


@contextmanager
def _claim(services: Services, run_id: uuid.UUID, retry_failed: bool) -> Iterator[Lock]:
    """Keep other commands off a run. If this process dies, the run is free again at once."""
    with hold_lock(services.sessions, f"prospector run {run_id}", wait=False) as lock:
        if not lock.obtained:
            raise RunTakenError("another command is working on this business")
        # The caller may have listed the run before another command finished or failed it.
        if run_id not in unfinished_runs(services, retry_failed):
            raise RunTakenError("this run is no longer open, another command has worked on it")
        yield lock


def _execute(services: Services, graph: Graph, run_id: uuid.UUID, lock: Lock) -> RunResult:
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
        for _ in graph.stream(None if started else initial, config, durability="sync"):
            lock.check()
    except LockLostError as error:
        # The run stays as it is, because another command may have it by now.
        raise RunTakenError(f"{error}; run the command again to continue") from error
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
    services: Services,
    graph: Graph,
    run_ids: Sequence[uuid.UUID],
    concurrency: int,
    *,
    retry_failed: bool = False,
) -> list[RunResult]:
    """Work on several runs, and leave out those that another command has."""

    def work(run_id: uuid.UUID) -> RunResult | None:
        try:
            return execute_run(services, graph, run_id, retry_failed=retry_failed)
        except RunTakenError as taken:
            logger.info("skipped run %s: %s", run_id, taken)
            return None

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        return [result for result in pool.map(work, run_ids) if result is not None]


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
    unfinished = unfinished_runs(services, retry_failed)[:limit]
    results = execute_runs(services, graph, unfinished, concurrency, retry_failed=retry_failed)
    room = room_for_new(services, limit - len(results))
    if not room:
        return results
    pending = next_candidates(services, room)
    refused = threading.Event()
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:

        def work(candidate_id: uuid.UUID) -> RunResult | None:
            # Once money has run out or the provider refuses every call, leave the rest queued
            # instead of opening runs that pause.
            meter = services.gateway.meter
            if meter.exhausted or refused.is_set():
                return None
            try:
                run_id = start_run(services, candidate_id, force_brief=force_brief)
                return execute_run(services, graph, run_id)
            except RunTakenError as taken:
                logger.info("skipped candidate %s: %s", candidate_id, taken)
                return None
            except ProviderSetupError:
                refused.set()
                raise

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
    cost = services.gateway.log.spent(run_id)
    with services.sessions.begin() as session:
        run = session.get_one(Run, run_id)
        run.cost_usd = cost
        status = "paused" if run.status == "paused" else run.candidate.status
        return RunResult(
            run.id,
            run.candidate.brand.name,
            status,
            cost,
            stop_reason=run.stop_reason,
            failed=run.status == "failed",
        )


def _campaign_id(session: Session, config: ResolvedConfig) -> uuid.UUID | None:
    campaign = find_campaign(session, config.campaign.name)
    return campaign.id if campaign else None
