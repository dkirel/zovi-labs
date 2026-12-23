"""Deterministic score and recommendation calculations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Strength = Literal["strong", "moderate", "weak"]
GateStatus = Literal["pass", "fail", "unknown"]
CandidateOutcome = Literal[
    "recommended",
    "rejected",
    "below_bar",
    "needs_evidence",
    "not_recommended",
]


class DimensionAssessment(BaseModel):
    """Validated evaluator output used by the pure scoring layer."""

    model_config = ConfigDict(extra="forbid")

    grade: int | None = Field(default=None, ge=0, le=4)
    strength: Strength | None = None

    @model_validator(mode="after")
    def grade_and_strength_are_consistent(self) -> DimensionAssessment:
        if (self.grade is None) != (self.strength is None):
            raise ValueError("grade and strength must both be set or both be empty")
        return self


class ScoreMetrics(BaseModel):
    """Candidate score components, with unknown evidence kept explicit."""

    model_config = ConfigDict(frozen=True)

    fit: float | None
    coverage: float
    fit_floor: float
    fit_ceiling: float
    weak_share: float | None


class RecommendationResult(ScoreMetrics):
    """Score plus a deterministic outcome and machine-readable blockers."""

    outcome: CandidateOutcome
    blockers: list[str]


def calculate_score(
    weights: Mapping[str, float], assessments: Mapping[str, DimensionAssessment]
) -> ScoreMetrics:
    """Calculate fit, evidence coverage, conservative floor and optimistic ceiling."""
    if not weights:
        raise ValueError("at least one scoring dimension is required")
    if any(weight <= 0 for weight in weights.values()):
        raise ValueError("dimension weights must be positive")
    if set(assessments) - set(weights):
        extra = sorted(set(assessments) - set(weights))
        raise ValueError(f"assessments contain unknown dimensions: {', '.join(extra)}")

    total_weight = sum(weights.values())
    known_weight = 0.0
    earned = 0.0
    weak_weight = 0.0
    unknown_weight = 0.0
    for dimension, weight in weights.items():
        assessment = assessments.get(dimension)
        if assessment is None or assessment.grade is None:
            unknown_weight += weight
            continue
        known_weight += weight
        earned += weight * assessment.grade / 4
        if assessment.strength == "weak":
            weak_weight += weight

    if known_weight == 0:
        fit = None
        weak_share = None
    else:
        fit = 100 * earned / known_weight
        weak_share = weak_weight / known_weight

    return ScoreMetrics(
        fit=fit,
        coverage=known_weight / total_weight,
        fit_floor=100 * earned / total_weight,
        fit_ceiling=100 * (earned + unknown_weight) / total_weight,
        weak_share=weak_share,
    )


def evaluate_candidate(
    *,
    weights: Mapping[str, float],
    assessments: Mapping[str, DimensionAssessment],
    required_dimensions: set[str],
    minimum_strengths: dict[str, Strength],
    gates: Mapping[str, GateStatus],
    must_pass_gates: set[str],
    min_coverage: float,
    min_fit_floor: float,
) -> RecommendationResult:
    """Apply the configured recommendation rules without model judgment."""
    metrics = calculate_score(weights, assessments)
    if not 0 <= min_coverage <= 1:
        raise ValueError("min_coverage must be between 0 and 1")
    if not 0 <= min_fit_floor <= 100:
        raise ValueError("min_fit_floor must be between 0 and 100")
    if required_dimensions - set(weights):
        raise ValueError("required_dimensions must be configured scoring dimensions")
    if must_pass_gates - set(gates):
        raise ValueError("must_pass_gates must be configured gates")
    if set(minimum_strengths) - set(weights):
        raise ValueError("minimum_strengths must reference configured dimensions")

    blockers: list[str] = []
    failed_gates = sorted(gate for gate, status in gates.items() if status == "fail")
    if failed_gates:
        blockers.extend(f"gate_failed:{gate}" for gate in failed_gates)
    missing_must_pass = sorted(
        gate for gate in must_pass_gates if gates.get(gate, "unknown") != "pass"
    )
    blockers.extend(f"must_pass_gate_not_passed:{gate}" for gate in missing_must_pass)

    if metrics.coverage < min_coverage:
        blockers.append("coverage_below_minimum")
    if metrics.fit_floor < min_fit_floor:
        blockers.append("fit_floor_below_minimum")

    for dimension in sorted(required_dimensions):
        assessment = assessments.get(dimension)
        if assessment is None or assessment.grade is None:
            blockers.append(f"required_dimension_ungraded:{dimension}")
    for dimension, minimum in sorted(minimum_strengths.items()):
        assessment = assessments.get(dimension)
        if assessment is None or assessment.grade is None:
            continue
        if _strength_rank(assessment.strength) < _strength_rank(minimum):
            blockers.append(f"dimension_strength_below_minimum:{dimension}")

    if failed_gates:
        outcome: CandidateOutcome = "rejected"
    elif metrics.fit_ceiling < min_fit_floor:
        outcome = "below_bar"
    elif (
        missing_must_pass
        or metrics.coverage < min_coverage
        or any(
            blocker.startswith(
                ("required_dimension_ungraded:", "dimension_strength_below_minimum:")
            )
            for blocker in blockers
        )
    ):
        outcome = "needs_evidence"
    elif metrics.fit_floor >= min_fit_floor:
        outcome = "recommended"
    else:
        outcome = "not_recommended"

    return RecommendationResult(
        **metrics.model_dump(),
        outcome=outcome,
        blockers=blockers,
    )


def recommendation_sort_key(
    name: str, result: RecommendationResult
) -> tuple[float, float, float, str]:
    """Return the configured deterministic recommendation ordering key."""
    return (
        -result.fit_floor,
        result.weak_share if result.weak_share is not None else 0.0,
        -result.coverage,
        name.casefold(),
    )


def _strength_rank(strength: Strength | None) -> int:
    return {None: 0, "weak": 1, "moderate": 2, "strong": 3}[strength]
