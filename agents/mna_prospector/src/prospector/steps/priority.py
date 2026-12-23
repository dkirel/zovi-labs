"""Deterministic ordering of research questions and of candidates to investigate."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import ceil

from prospector.config import FocusConfig, QuestionConfig

INTEREST_ORDER = {"high": 0, "normal": 1, "low": 2}


def gate_questions(focus: FocusConfig) -> list[QuestionConfig]:
    """Questions that can disqualify a candidate, required gates first."""
    serving = [q for q in focus.questions if any(target in focus.gates for target in q.serves)]
    return sorted(
        serving,
        key=lambda q: not any(t in focus.gates and focus.gates[t].must_pass for t in q.serves),
    )


def open_questions(
    focus: FocusConfig, gates: Mapping[str, str], grades: Mapping[str, int | None]
) -> list[QuestionConfig]:
    """Questions that can still change the decision, most valuable first.

    Questions whose gates are settled and whose dimensions are graded are left out.
    """

    def rank(question: QuestionConfig) -> tuple[int, float]:
        unknown = [
            t for t in question.serves if t in focus.gates and gates.get(t, "unknown") == "unknown"
        ]
        if any(focus.gates[target].must_pass for target in unknown):
            return 0, 0.0
        weight = sum(
            focus.dimensions[target].weight
            for target in question.serves
            if target in focus.dimensions and grades.get(target) is None
        )
        if weight:
            return 1, -weight
        if any(focus.gates[target].kind == "ownership" for target in unknown):
            return 2, 0.0
        return 3, 0.0

    ranked = sorted(focus.questions, key=rank)
    return [question for question in ranked if rank(question)[0] < 3]


@dataclass(frozen=True)
class QueueItem:
    key: str
    name: str
    interest: str
    sites: int


def investigation_order(
    items: Sequence[QueueItem], limit: int, exploration_share: float, seed: int
) -> list[str]:
    """Pick candidates by interest, sites and name, keeping some slots for a random sample.

    The sample shows whether screening hides good candidates among lower-interest brands.
    """
    ranked = sorted(
        items,
        key=lambda item: (
            INTEREST_ORDER.get(item.interest, 1),
            -item.sites,
            item.name.casefold(),
            item.key,
        ),
    )
    if len(ranked) <= limit:
        return [item.key for item in ranked]
    explore = ceil(limit * exploration_share)
    chosen = ranked[: limit - explore]
    rest = [item for item in ranked[limit - explore :] if item.interest != "high"]
    sample = random.Random(seed).sample(rest, min(explore, len(rest)))
    picked = {item.key for item in chosen + sample}
    fill = [item for item in ranked if item.key not in picked][: limit - len(picked)]
    return [item.key for item in chosen + sample + fill]
