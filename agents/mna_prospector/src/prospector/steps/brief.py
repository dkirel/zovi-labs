"""The brief's format, its checks, and the parts that code writes."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

from prospector.config import FocusConfig
from prospector.schemas import StrictModel
from prospector.steps.challenge import require_known
from prospector.steps.grade import DimensionOutcome, GateOutcome

MAX_REASONS = 3
FOUNDER_QUESTIONS = 3
WILLINGNESS_TO_SELL = "Willingness to sell: not assessed"


class CitedText(StrictModel):
    text: str
    claim_ids: list[str]


class Trigger(StrictModel):
    text: str
    when: str
    claim_ids: list[str]


class FounderQuestion(StrictModel):
    text: str
    serves: str


class BriefResponse(StrictModel):
    bottom_line: CitedText
    what_it_sells: CitedText
    locations: CitedText
    why_it_fits: list[CitedText]
    technology_observed: list[CitedText]
    technology_opportunity: CitedText | None
    why_now: list[Trigger]
    founder_questions: list[FounderQuestion]


def unknown_ownership_gates(focus: FocusConfig, gates: Mapping[str, str]) -> set[str]:
    return {
        gate_id
        for gate_id, gate in focus.gates.items()
        if gate.kind == "ownership" and gates.get(gate_id, "unknown") == "unknown"
    }


def brief_check(
    usable: Collection[str], focus: FocusConfig, gates: Mapping[str, str]
) -> Callable[[BriefResponse], None]:
    """Reject a brief with an uncited sentence, a bad citation or misplaced questions."""
    ownership = unknown_ownership_gates(focus, gates)
    targets = set(focus.gates) | set(focus.dimensions)

    def check(response: BriefResponse) -> None:
        sentences: list[CitedText | Trigger] = [
            response.bottom_line,
            response.what_it_sells,
            response.locations,
            *response.why_it_fits,
            *response.technology_observed,
            *response.why_now,
        ]
        if response.technology_opportunity:
            sentences.append(response.technology_opportunity)
        uncited = [item.text for item in sentences if not item.claim_ids]
        if uncited:
            raise ValueError(f"every factual sentence needs claim_ids; missing for: {uncited[0]}")
        require_known({c for item in sentences for c in item.claim_ids}, usable)
        if not 1 <= len(response.why_it_fits) <= MAX_REASONS:
            raise ValueError(f"why_it_fits needs 1 to {MAX_REASONS} points")
        if len(response.founder_questions) != FOUNDER_QUESTIONS:
            raise ValueError(f"founder_questions needs exactly {FOUNDER_QUESTIONS} questions")
        bad = [q.serves for q in response.founder_questions if q.serves not in targets]
        if bad:
            raise ValueError(f"founder question serves an unknown ID: {bad[0]}")
        if ownership and response.founder_questions[0].serves not in ownership:
            raise ValueError(f"the first founder question must serve one of {sorted(ownership)}")

    return check


def what_we_do_not_know(
    focus: FocusConfig,
    gates: Iterable[GateOutcome],
    dimensions: Iterable[DimensionOutcome],
    conflicts: Sequence[str],
) -> list[str]:
    """List every gap in plain words. Code writes this, so that a model cannot leave one out."""
    lines = [
        f"{label(outcome.gate)}: unknown. {focus.gates[outcome.gate].question}"
        for outcome in gates
        if outcome.result == "unknown"
    ]
    for outcome in dimensions:
        name = label(outcome.dimension)
        if outcome.grade is None:
            lines.append(f"{name}: not graded, because no usable evidence was found")
        elif outcome.strength == "weak":
            lines.append(f"{name}: graded on the company's own statements only")
    return lines + [f"Sources disagree on {conflict}" for conflict in conflicts]


def label(identifier: str) -> str:
    """`some_gate_id` -> `Some gate id`."""
    return identifier.replace("_", " ").capitalize()
