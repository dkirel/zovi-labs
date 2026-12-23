"""Deterministic score and recommendation calculations."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from prospector.config import FocusConfig, RecommendationPolicy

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


@dataclass(frozen=True)
class ScoringRules:
    """What a focus and the policy ask of a recommendation."""

    weights: Mapping[str, float]
    min_coverage: float
    min_fit_floor: float
    required_dimensions: Collection[str] = ()
    minimum_strengths: Mapping[str, Strength] = field(default_factory=dict)
    must_pass_gates: Collection[str] = ()

    @classmethod
    def from_config(cls, focus: FocusConfig, policy: RecommendationPolicy) -> ScoringRules:
        dimensions = focus.dimensions
        return cls(
            weights={key: item.weight for key, item in dimensions.items()},
            min_coverage=policy.min_coverage,
            min_fit_floor=policy.min_fit_floor,
            required_dimensions=[key for key, item in dimensions.items() if item.required],
            minimum_strengths={
                key: item.min_strength for key, item in dimensions.items() if item.min_strength
            },
            must_pass_gates=[key for key, gate in focus.gates.items() if gate.must_pass],
        )


def evaluate_candidate(
    rules: ScoringRules,
    gates: Mapping[str, GateStatus],
    assessments: Mapping[str, DimensionAssessment],
) -> RecommendationResult:
    """Apply the configured recommendation rules without model judgment."""
    metrics = calculate_score(rules.weights, assessments)
    failed = [f"gate_failed:{gate}" for gate, status in sorted(gates.items()) if status == "fail"]
    gaps = _evidence_gaps(rules, metrics, gates, assessments)
    below_floor = metrics.fit_floor < rules.min_fit_floor
    outcome: CandidateOutcome
    if failed:
        outcome = "rejected"
    elif metrics.fit_ceiling < rules.min_fit_floor:
        outcome = "below_bar"
    elif gaps:
        outcome = "needs_evidence"
    elif below_floor:
        outcome = "not_recommended"
    else:
        outcome = "recommended"
    return RecommendationResult(
        **metrics.model_dump(),
        outcome=outcome,
        blockers=[*failed, *gaps, *(["fit_floor_below_minimum"] if below_floor else [])],
    )


def _evidence_gaps(
    rules: ScoringRules,
    metrics: ScoreMetrics,
    gates: Mapping[str, GateStatus],
    assessments: Mapping[str, DimensionAssessment],
) -> list[str]:
    """Everything that more research could still settle."""
    gaps = [
        f"must_pass_gate_not_passed:{gate}"
        for gate in sorted(rules.must_pass_gates)
        if gates.get(gate) != "pass"
    ]
    if metrics.coverage < rules.min_coverage:
        gaps.append("coverage_below_minimum")
    graded = {key: item for key, item in assessments.items() if item.grade is not None}
    gaps += [
        f"required_dimension_ungraded:{dimension}"
        for dimension in sorted(rules.required_dimensions)
        if dimension not in graded
    ]
    gaps += [
        f"dimension_strength_below_minimum:{dimension}"
        for dimension, minimum in sorted(rules.minimum_strengths.items())
        if dimension in graded
        and _strength_rank(graded[dimension].strength) < _strength_rank(minimum)
    ]
    return gaps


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
