"""Graph state. It holds plain JSON values only, so every checkpoint can be read back."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

Stage = Literal["disqualifiers", "investigate", "follow_up"]


class ProspectorState(TypedDict):
    """Nodes return partial updates. Later fields are set once their stage has run."""

    run_id: str
    force_brief: bool

    # The current research stage. `messages` is append-only within a stage.
    stage: Stage
    messages: list[dict[str, Any]]
    questions: dict[str, dict[str, str]]
    documents: dict[str, str]
    tool_calls: int
    fetches: int
    turns: int
    calls_since_claim: int
    stage_done: bool
    stop_reasons: dict[str, str]

    # Results of the latest evaluation.
    gates: dict[str, str]
    grades: dict[str, int | None]
    outcome: str
    challenge: dict[str, Any]
