"""The per-candidate graph: research, check, grade, challenge and brief."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import psycopg
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from sqlalchemy.engine import make_url

from prospector.nodes import Nodes
from prospector.services import Services
from prospector.settings import ProspectorSettings
from prospector.state import ProspectorState

SCHEMA = "prospector"
# Enough for every stage's turn limit, at two steps a turn.
RECURSION_LIMIT = 150
# These outcomes cannot change with more research, so no further paid work is done.
CLOSED = frozenset({"rejected", "below_bar"})


def after_agent_turn(state: ProspectorState) -> str:
    return "verify" if state["stage_done"] else "run_tools"


def after_tools(state: ProspectorState) -> str:
    return "verify" if state["stage_done"] else "agent_turn"


def after_grade(state: ProspectorState) -> str:
    """Stop early on a closed outcome, and otherwise move to the next stage."""
    if state["stage"] == "disqualifiers":
        # Only the gates are graded so far, so nothing but a failed gate is decided.
        return "finish" if state["outcome"] == "rejected" else "start_investigation"
    if state["outcome"] == "rejected":
        return "finish"
    if state["stage"] == "investigate" and state["outcome"] not in CLOSED:
        return "challenge"
    return after_research(state)


def after_challenge(state: ProspectorState) -> str:
    return "start_follow_up" if state["challenge"]["questions"] else after_research(state)


def after_research(state: ProspectorState) -> str:
    wanted = state["outcome"] == "recommended" or state.get("force_brief")
    return "brief" if wanted else "finish"


def build_graph(
    services: Services, checkpointer: BaseCheckpointSaver[Any]
) -> CompiledStateGraph[Any, Any, Any, Any]:
    nodes = Nodes(services)
    graph = StateGraph(ProspectorState)
    for name in (
        "start_disqualifiers",
        "start_investigation",
        "start_follow_up",
        "agent_turn",
        "run_tools",
        "verify",
        "grade",
        "challenge",
        "brief",
        "finish",
    ):
        graph.add_node(name, getattr(nodes, name))
    graph.add_edge(START, "start_disqualifiers")
    for stage in ("start_disqualifiers", "start_investigation", "start_follow_up"):
        graph.add_edge(stage, "agent_turn")
    graph.add_conditional_edges("agent_turn", after_agent_turn, ["run_tools", "verify"])
    graph.add_conditional_edges("run_tools", after_tools, ["agent_turn", "verify"])
    graph.add_edge("verify", "grade")
    graph.add_conditional_edges(
        "grade", after_grade, ["start_investigation", "challenge", "brief", "finish"]
    )
    graph.add_conditional_edges(
        "challenge", after_challenge, ["start_follow_up", "brief", "finish"]
    )
    graph.add_edge("brief", "finish")
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer)


@contextmanager
def open_checkpointer(settings: ProspectorSettings) -> Iterator[BaseCheckpointSaver[Any]]:
    """SQLite locally, Postgres when deployed. Postgres tables stay in the `prospector` schema."""
    if settings.checkpointer == "sqlite":
        path: Path = settings.sqlite_checkpoint_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with SqliteSaver.from_conn_string(str(path)) as saver:
            yield saver
        return
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is required for the Postgres checkpointer")
    with postgres_checkpointer(settings.database_url) as saver:
        yield saver


@contextmanager
def postgres_checkpointer(database_url: str) -> Iterator[BaseCheckpointSaver[Any]]:
    url = make_url(database_url).set(drivername="postgresql")
    with ConnectionPool(
        url.render_as_string(hide_password=False),
        min_size=1,
        max_size=8,
        connection_class=psycopg.Connection[dict[str, Any]],
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
            "options": f"-csearch_path={SCHEMA}",
        },
    ) as pool:
        with pool.connection() as connection:
            connection.execute(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")
        saver = PostgresSaver(pool)
        saver.setup()
        yield saver
