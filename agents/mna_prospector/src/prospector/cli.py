"""Command line interface. Run it from anywhere inside the repository."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError

from agents_common.db import open_sessions
from agents_common.llm.call_log import SHORT_KEY
from agents_common.llm.errors import BudgetExceededError, PricingError
from agents_common.llm.providers import api_key, require_search_key
from agents_common.llm.tracing import (
    NOT_TRACED,
    TraceSession,
    open_langfuse,
    open_trace_session,
)
from agents_common.utils.clock import utc_now
from prospector.config import ResolvedConfig, load_config
from prospector.db.models import SCHEMA, Campaign, Candidate
from prospector.discovery.run import discover as run_discovery
from prospector.graph import build_graph, open_checkpointer
from prospector.llm import open_call_log
from prospector.reference import sync_reference
from prospector.report.build import build_report
from prospector.report.models import LeadReport
from prospector.report.write import write_report
from prospector.runner import (
    DEFAULT_CONCURRENCY,
    RunResult,
    execute_run,
    investigate_queue,
    next_candidates,
    queue_url,
    room_for_new,
    start_run,
    unfinished_runs,
)
from prospector.services import Services, open_services
from prospector.settings import ProspectorSettings
from prospector.steps.screen import screen as run_screening
from workflows_shared.logging import set_log_level

app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False, help=__doc__)

# Where the traces of these commands are in Langfuse. Live tests have their own environment.
TRACE_ENVIRONMENT = "prospector"

CampaignOption = Annotated[str, typer.Option(help="Name of a file in campaigns/ in the config.")]
MaxCostOption = Annotated[float, typer.Option(min=0.01, help="Hard spending limit in USD.")]
LimitOption = Annotated[int, typer.Option(min=1, help="Businesses to investigate this time.")]
ConcurrencyOption = Annotated[int, typer.Option(min=1, max=16)]
ForceBriefOption = Annotated[
    bool, typer.Option(help="Also write briefs for leads that miss the bar.")
]
OvertureOption = Annotated[
    str | None,
    typer.Option(
        help="Read Overture from these parquet files instead of S3. {type} in the path becomes "
        "place or division_area."
    ),
]


@contextmanager
def _friendly_errors() -> Iterator[None]:
    """Show expected problems as one line instead of a traceback, and logs at the chosen level."""
    try:
        set_log_level(ProspectorSettings().log_level)
        yield
    except BudgetExceededError:
        typer.echo("Stopped: --max-cost reached. Run the command again to continue.", err=True)
        raise typer.Exit(2) from None
    except (ValueError, PricingError, RuntimeError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(1) from None
    except SQLAlchemyError as error:
        detail = str(getattr(error, "orig", None) or error).splitlines()[0]
        typer.echo(
            f"Database error: {detail}\nCheck DATABASE_URL and run `make migrate`, "
            "or the `prospector-migrate` service if you use Docker.",
            err=True,
        )
        raise typer.Exit(1) from None


@contextmanager
def _tracing(paid: bool = True) -> Iterator[TraceSession]:
    """Trace a command that makes model calls. Keys that do not work stop it before the first."""
    settings = ProspectorSettings()
    with open_trace_session(
        settings, TRACE_ENVIRONMENT, enabled=paid and settings.tracing, tell=typer.echo
    ) as session:
        yield session


def _sync(campaign: str, overture_path: str | None, refresh: bool) -> None:
    config = load_config(campaign)
    sessions = open_sessions(ProspectorSettings().database_url, SCHEMA)
    typer.echo("Fetching reference data that is missing. The first time takes a few minutes.")
    outcome = sync_reference(
        sessions, config, utc_now(), refresh=refresh, overture_path=overture_path
    )
    for kind, result in outcome.items():
        typer.echo(f"Reference data, {kind}: {result}")


@app.command()
@_friendly_errors()
def sync(
    campaign: CampaignOption = "v1",
    overture_path: OvertureOption = None,
    refresh: Annotated[bool, typer.Option(help="Fetch again what is already stored.")] = False,
) -> None:
    """Fetch the region's outline, known chains, shared hosts and website tools. Free."""
    _sync(campaign, overture_path, refresh)


@app.command()
@_friendly_errors()
def check(campaign: CampaignOption = "v1") -> None:
    """Check config, prices, the database, the API key and tracing. Makes no paid call."""
    settings = ProspectorSettings()
    services = open_services(campaign, 0.01, NOT_TRACED)
    with services.sessions() as session:
        session.execute(select(func.count()).select_from(Campaign))
    config = services.config
    typer.echo(f"Config: ok ({config.focus.name}, {config.geography.name})")
    typer.echo("Prices: ok\nDatabase: ok\nReference data: ok")
    provider = config.models.provider
    typer.echo(f"Models: {settings.model_profile}, {_key_state(provider, settings)}")
    tool = config.models.search_tool
    if tool is None:
        typer.echo("Web search: off")
    else:
        searcher = tool.provider or provider
        scope = (
            "discovery and investigations"
            if config.models.search_in_discovery
            else "investigations only"
        )
        typer.echo(f"Web search: {searcher}, for {scope}, {_key_state(searcher, settings)}")
    typer.echo(f"Operator contact: {settings.operator_contact or 'not set'}")
    typer.echo(f"Tracing: {_tracing_state(settings)}")


def _require_search_key(campaign: str) -> None:
    require_search_key(load_config(campaign).models, ProspectorSettings())


def _tracing_state(settings: ProspectorSettings) -> str:
    """Signs in to Langfuse, which is free and records nothing."""
    if not settings.tracing:
        return "off"
    if open_langfuse(settings, TRACE_ENVIRONMENT) is None:
        return "on, but nothing is traced: no Langfuse keys in .env"
    return f"on, signed in to Langfuse at {settings.langfuse_base_url}"


def _key_state(provider: str, settings: ProspectorSettings) -> str:
    state = "set" if api_key(provider, settings) else "not set in .env"
    return f"API key for {provider}: {state}"


@app.command()
@_friendly_errors()
def discover(
    max_cost: MaxCostOption,
    campaign: CampaignOption = "v1",
    overture_path: OvertureOption = None,
    paid: Annotated[
        bool,
        typer.Option(
            "--paid/--free",
            help="Free: map data only, without web searches or model checks of unclear matches.",
        ),
    ] = True,
) -> None:
    """Find businesses from Overture Maps and web search, and group them into brands."""
    if paid and load_config(campaign).models.search_in_discovery:
        _require_search_key(campaign)
    with _tracing(paid) as tracing:
        _discover(open_services(campaign, max_cost, tracing), overture_path, paid)


def _discover(services: Services, overture_path: str | None, paid: bool) -> None:
    report = run_discovery(services, paid=paid, overture_path=overture_path)
    for name, count in report.places.items():
        typer.echo(f"Places {name}: {count}")
    typer.echo(
        f"Searches: {report.searches}, failed searches: {report.searches_failed}, "
        f"pages read: {report.pages_read}, "
        f"pages skipped: {report.pages_skipped}"
    )
    for anchor, count in report.leads_by_anchor.items():
        typer.echo(f"Search leads near {anchor}: {count}")
    typer.echo(f"Domains that host many unrelated businesses: {report.shared_hosts}")
    for name, count in report.matching.items():
        typer.echo(f"Matching, {name}: {count}")
    if report.web_search_off:
        typer.echo("Discovery did not search the web in this setup: only map data was used.")
    typer.echo(f"New brands: {report.brands_created}, new candidates: {report.candidates_created}")
    _echo_spend(services, report.stopped_early)


@app.command()
@_friendly_errors()
def screen(
    max_cost: MaxCostOption,
    campaign: CampaignOption = "v1",
    limit: Annotated[int | None, typer.Option(min=1, help="Home pages to read now.")] = None,
) -> None:
    """Read home pages and drop clear mismatches. Doubtful businesses are kept."""
    with _tracing() as tracing:
        _screen(open_services(campaign, max_cost, tracing), limit)


def _screen(services: Services, limit: int | None) -> None:
    report = run_screening(services, limit)
    for outcome, count in sorted(report.counts.items()):
        typer.echo(f"{outcome}: {count}")
    for channel, counts in sorted(report.by_channel.items()):
        detail = ", ".join(f"{name} {count}" for name, count in sorted(counts.items()))
        typer.echo(f"Found by {channel}: {detail}")
    typer.echo(f"Kept because the home page could not be read: {report.pages_not_read}")
    typer.echo(f"Not screened yet: {report.not_screened}")
    _echo_spend(services, report.stopped_early)


@app.command()
@_friendly_errors()
def run(
    campaign: CampaignOption = "v1",
    max_cost: Annotated[float | None, typer.Option(min=0.01, help="Spending limit, USD.")] = None,
    limit: LimitOption = 10,
    concurrency: ConcurrencyOption = DEFAULT_CONCURRENCY,
    force_brief: ForceBriefOption = False,
    retry_failed: Annotated[bool, typer.Option(help="Continue failed runs too.")] = False,
    dry_run: Annotated[bool, typer.Option(help="Show the plan and cost, spend nothing.")] = False,
) -> None:
    """Investigate queued businesses. Interrupted runs continue where they stopped."""
    if max_cost is None and not dry_run:
        raise ValueError("--max-cost is required for paid runs")
    if not dry_run:
        _require_search_key(campaign)
    with _tracing(paid=not dry_run) as tracing:
        services = open_services(campaign, max_cost or 0.01, tracing)
        if dry_run:
            _dry_run(services, limit, retry_failed)
        else:
            _investigate(services, limit, concurrency, force_brief, retry_failed)


def _echo_result(result: RunResult) -> None:
    typer.echo(f"{result.brand}: {result.status} (${result.cost_usd:.2f})")


def _echo_spend(services: Services, stopped_early: str | None) -> None:
    typer.echo(f"Spent by this command so far: ${services.gateway.meter.spent_usd:.2f}")
    if stopped_early:
        typer.echo(f"Stopped early: {stopped_early}. Run again to continue.")


def _dry_run(services: Services, limit: int, retry_failed: bool) -> None:
    resumed = len(unfinished_runs(services, retry_failed)[:limit])
    new = len(next_candidates(services, room_for_new(services, limit - resumed)))
    ceiling = (resumed + new) * services.config.policy.budgets.candidate_total_usd
    typer.echo(f"Would investigate {new} new and continue {resumed} interrupted businesses.")
    typer.echo(f"Cost: at most ${ceiling:.2f}, the per-business limit times the count.")


def _investigate(
    services: Services, limit: int, concurrency: int, force_brief: bool, retry_failed: bool
) -> list[RunResult]:
    with open_checkpointer(ProspectorSettings()) as checkpointer:
        results = investigate_queue(
            services,
            build_graph(services, checkpointer),
            limit=limit,
            concurrency=concurrency,
            force_brief=force_brief,
            retry_failed=retry_failed,
        )
    for result in results:
        _echo_result(result)
    if not results:
        typer.echo("Nothing to investigate. Run `prospector discover` and `screen` first.")
    paused = services.gateway.meter.exhausted
    _echo_spend(services, "command budget reached" if paused else None)
    return results


@app.command("run-one")
@_friendly_errors()
def run_one(
    url: Annotated[str, typer.Option(help="The business's website.")],
    max_cost: MaxCostOption,
    campaign: CampaignOption = "v1",
    name: Annotated[str | None, typer.Option(help="Trade name; the domain otherwise.")] = None,
    force_brief: Annotated[
        bool, typer.Option(help="Write a brief even if the lead misses the bar.")
    ] = False,
) -> None:
    """Research one business from its website and write the report."""
    _require_search_key(campaign)
    with _tracing() as tracing:
        services = open_services(campaign, max_cost, tracing)
        candidate_id = queue_url(services, url, name)
        with services.sessions() as session:
            busy = session.get_one(Candidate, candidate_id).status == "investigating"
        if busy:
            raise ValueError("this business has an interrupted run; use `prospector run`")
        with open_checkpointer(ProspectorSettings()) as checkpointer:
            run_id = start_run(services, candidate_id, force_brief=force_brief)
            result = execute_run(services, build_graph(services, checkpointer), run_id)
        _echo_result(result)
        _write_report(services)


@app.command()
@_friendly_errors()
def prospect(
    max_cost: MaxCostOption,
    campaign: CampaignOption = "v1",
    limit: LimitOption = 10,
    screen_limit: Annotated[int, typer.Option(min=1, help="Home pages to read.")] = 100,
    concurrency: ConcurrencyOption = DEFAULT_CONCURRENCY,
    overture_path: OvertureOption = None,
    force_brief: ForceBriefOption = False,
) -> None:
    """Do everything: discover, screen, investigate and write the lead report."""
    _require_search_key(campaign)
    # Opened first, so that Langfuse keys that do not work are noticed before the long sync.
    with _tracing() as tracing:
        _sync(campaign, overture_path, refresh=False)
        services = open_services(campaign, max_cost, tracing)
        _discover(services, overture_path, paid=True)
        _screen(services, screen_limit)
        _investigate(services, limit, concurrency, force_brief, retry_failed=False)
        _write_report(services)


@app.command()
@_friendly_errors()
def report(
    campaign: CampaignOption = "v1",
    output: Annotated[Path | None, typer.Option(help="Folder to write to.")] = None,
) -> None:
    """Write the lead list, rationale and briefs as HTML, CSV and JSON. Costs nothing."""
    config = load_config(campaign)
    sessions = open_sessions(ProspectorSettings().database_url, SCHEMA)
    with sessions() as session:
        _save_report(build_report(session, config, utc_now()), config, output)


def _write_report(services: Services) -> None:
    with services.sessions() as session:
        content = build_report(session, services.config, services.now())
    _save_report(content, services.config, None)


def _save_report(content: LeadReport, config: ResolvedConfig, output: Path | None) -> None:
    folder = output or (
        ProspectorSettings().output_dir
        / config.campaign.name
        / content.generated_at.strftime("%Y%m%d-%H%M%S")
    )
    paths = write_report(content, folder)
    typer.echo(f"\n{len(content.section('recommended'))} recommended")
    for lead in content.section("recommended"):
        typer.echo(
            f"{lead.rank or '-'}. {lead.name}: floor {lead.score.fit_floor:.1f}, "
            f"coverage {lead.score.coverage:.0%}"
        )
    for path in paths:
        typer.echo(f"Wrote {path}")


@app.command()
@_friendly_errors()
def calls(
    retry: Annotated[
        str | None, typer.Option(help="Allow this call to be sent, and maybe billed, again.")
    ] = None,
) -> None:
    """List model calls that were cut off and may have been billed, or allow one to be retried."""
    sessions = open_sessions(ProspectorSettings().database_url, SCHEMA)
    log = open_call_log(sessions)
    if retry is not None:
        log.allow_retry(retry)
        typer.echo("Retry allowed. Now run `prospector run --retry-failed`.")
        return
    rows = log.waiting()
    for row in rows:
        typer.echo(f"{row.request_key[:SHORT_KEY]} {row.role} {row.status} {row.created_at:%F %T}")
    typer.echo(f"{len(rows)} call(s) waiting")


if __name__ == "__main__":
    app()
