"""The judge's answer format, and the code that limits what the judge may conclude."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

from prospector.config import DimensionConfig, FocusConfig, GateConfig
from prospector.evidence.ownership import COMPANY_ONLY, Result, ownership_result
from prospector.evidence.types import ClaimView
from prospector.steps.score import DimensionAssessment, Strength

UNDATED_GRADE_CAP = 2


class StrictResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GateJudgement(StrictResponse):
    id: str
    result: Literal["pass", "fail", "unknown"]
    claim_ids: list[str]
    rationale: str


class DimensionJudgement(StrictResponse):
    id: str
    grade: Literal[0, 1, 2, 3, 4] | None
    claim_ids: list[str]
    rationale: str


class GradeResponse(StrictResponse):
    gates: list[GateJudgement]
    dimensions: list[DimensionJudgement]


class GateOutcome(BaseModel):
    gate: str
    result: Result
    basis: str | None
    claim_ids: list[str]
    adjustments: list[str]
    rationale: str


class DimensionOutcome(BaseModel):
    dimension: str
    grade: int | None
    strength: Strength | None
    claim_ids: list[str]
    adjustments: list[str]
    rationale: str

    def assessment(self) -> DimensionAssessment:
        return DimensionAssessment(grade=self.grade, strength=self.strength)


def completeness_check(
    gates: Sequence[str], dimensions: Sequence[str]
) -> Callable[[GradeResponse], None]:
    """Reject an answer that skips, repeats or invents a gate or dimension."""

    def check(response: GradeResponse) -> None:
        for label, expected, received in (
            ("gates", gates, [item.id for item in response.gates]),
            ("dimensions", dimensions, [item.id for item in response.dimensions]),
        ):
            if sorted(expected) != sorted(received):
                raise ValueError(f"{label} must be exactly {sorted(expected)}, got {received}")

    return check


def enforce_gate(
    gate_id: str,
    gate: GateConfig,
    judgement: GateJudgement,
    claims: Mapping[str, ClaimView],
) -> GateOutcome:
    """Keep a pass or fail only when a current, supported claim backs it."""
    cited, notes = _cited(judgement.claim_ids, claims)
    result: Result = judgement.result
    basis: str | None = None
    if gate.kind == "ownership":
        result, basis, cited, extra = ownership_result(result, cited, list(claims.values()))
        notes += extra
    elif result != "unknown":
        cited = [claim for claim in cited if claim.usable and claim.dated]
        if cited:
            independent = any(claim.independent for claim in cited)
            basis = "independent source" if independent else COMPANY_ONLY
        else:
            notes.append(f"no current supported claim for '{result}'")
            result = "unknown"
    return GateOutcome(
        gate=gate_id,
        result=result,
        basis=basis,
        claim_ids=[claim.id for claim in cited],
        adjustments=notes,
        rationale=judgement.rationale,
    )


def enforce_dimension(
    dimension_id: str,
    dimension: DimensionConfig,
    judgement: DimensionJudgement,
    claims: Mapping[str, ClaimView],
    origins_for_strong: int,
) -> DimensionOutcome:
    """Apply the citation, independence and date rules, then set the strength."""
    cited, notes = _cited(judgement.claim_ids, claims)
    usable = [claim for claim in cited if claim.usable]
    if len(usable) < len(cited):
        notes.append("dropped stale or disputed claims")
    grade: int | None = judgement.grade
    if grade is not None and not usable:
        notes.append(f"no current supported claim for grade {grade}")
        grade = None
    if grade is not None and grade > UNDATED_GRADE_CAP and not any(c.dated for c in usable):
        notes.append(f"capped from {grade} to {UNDATED_GRADE_CAP}: only undated sources")
        grade = UNDATED_GRADE_CAP
    threshold = dimension.independent_from_grade
    if (
        grade is not None
        and threshold is not None
        and grade >= threshold
        and not any(claim.independent and claim.dated for claim in usable)
    ):
        capped = max(threshold - 1, 0)
        notes.append(f"capped from {grade} to {capped}: no dated independent source")
        grade = capped
    return DimensionOutcome(
        dimension=dimension_id,
        grade=grade,
        strength=None if grade is None else _strength(usable, origins_for_strong),
        claim_ids=[claim.id for claim in usable],
        adjustments=notes,
        rationale=judgement.rationale,
    )


def enforce_grades(
    response: GradeResponse,
    focus: FocusConfig,
    claims: Mapping[str, ClaimView],
    origins_for_strong: int,
) -> tuple[list[GateOutcome], list[DimensionOutcome]]:
    gates = [enforce_gate(item.id, focus.gates[item.id], item, claims) for item in response.gates]
    dimensions = [
        enforce_dimension(item.id, focus.dimensions[item.id], item, claims, origins_for_strong)
        for item in response.dimensions
    ]
    return gates, dimensions


def _strength(claims: Sequence[ClaimView], origins_for_strong: int) -> Strength:
    origins = {claim.origin for claim in claims if claim.independent}
    if len(origins) >= origins_for_strong:
        return "strong"
    return "moderate" if origins else "weak"


def _cited(
    claim_ids: Sequence[str], claims: Mapping[str, ClaimView]
) -> tuple[list[ClaimView], list[str]]:
    found = [claims[claim_id] for claim_id in dict.fromkeys(claim_ids) if claim_id in claims]
    missing = [claim_id for claim_id in claim_ids if claim_id not in claims]
    notes = [f"dropped unknown citations: {', '.join(missing)}"] if missing else []
    return found, notes
