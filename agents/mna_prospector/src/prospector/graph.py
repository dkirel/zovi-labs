"""The per-candidate graph: research, check, grade, challenge and brief."""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agents_common import checkpoints
from prospector.db.models import SCHEMA
from prospector.nodes import Nodes
from prospector.services import Services
from prospector.settings import ProspectorSettings
from prospector.state import ProspectorState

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


def open_checkpointer(
    settings: ProspectorSettings,
) -> AbstractContextManager[BaseCheckpointSaver[Any]]:
    return checkpoints.open_checkpointer(
        settings.checkpointer,
        sqlite_path=settings.sqlite_checkpoint_path,
        database_url=settings.database_url,
        schema=SCHEMA,
    )
