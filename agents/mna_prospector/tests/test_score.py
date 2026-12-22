"""Deterministic score and recommendation tests."""

import pytest
from pydantic import ValidationError

from prospector.steps.score import DimensionAssessment, GateStatus, evaluate_candidate

WEIGHTS: dict[str, float] = {
    "demand": 30,
    "community": 25,
    "platform": 25,
    "technology": 20,
}
MUST_PASS = {"sector_fit", "physical_presence"}
GATES: dict[str, GateStatus] = {
    "sector_fit": "pass",
    "physical_presence": "pass",
    "capital": "unknown",
    "control": "unknown",
}


@pytest.mark.parametrize(
    ("assessments", "fit", "coverage", "floor", "ceiling", "outcome"),
    [
        (
            {
                "demand": DimensionAssessment(grade=3, strength="moderate"),
                "community": DimensionAssessment(grade=4, strength="moderate"),
                "platform": DimensionAssessment(grade=2, strength="moderate"),
            },
            75.0,
            0.80,
            60.0,
            80.0,
            "recommended",
        ),
        (
            {"demand": DimensionAssessment(grade=4, strength="strong")},
            100.0,
            0.30,
            30.0,
            100.0,
            "needs_evidence",
        ),
        (
            {
                "demand": DimensionAssessment(grade=3, strength="moderate"),
                "community": DimensionAssessment(grade=4, strength="strong"),
                "platform": DimensionAssessment(grade=2, strength="moderate"),
                "technology": DimensionAssessment(grade=1, strength="weak"),
            },
            65.0,
            1.00,
            65.0,
            65.0,
            "recommended",
        ),
        (
            {
                "demand": DimensionAssessment(grade=1, strength="moderate"),
                "community": DimensionAssessment(grade=1, strength="moderate"),
                "platform": DimensionAssessment(grade=2, strength="moderate"),
            },
            32.8125,
            0.80,
            26.25,
            46.25,
            "below_bar",
        ),
    ],
)
def test_worked_examples(
    assessments: dict[str, DimensionAssessment],
    fit: float,
    coverage: float,
    floor: float,
    ceiling: float,
    outcome: str,
) -> None:
    result = evaluate_candidate(
        weights=WEIGHTS,
        assessments=assessments,
        required_dimensions={"demand"},
        minimum_strengths={"demand": "moderate"},
        gates=GATES,
        must_pass_gates=MUST_PASS,
        min_coverage=0.75,
        min_fit_floor=50,
    )

    assert result.fit == pytest.approx(fit)
    assert result.coverage == pytest.approx(coverage)
    assert result.fit_floor == pytest.approx(floor)
    assert result.fit_ceiling == pytest.approx(ceiling)
    assert result.outcome == outcome


def test_no_evidence_has_zero_floor_and_full_ceiling() -> None:
    result = evaluate_candidate(
        weights=WEIGHTS,
        assessments={},
        required_dimensions=set(),
        minimum_strengths={},
        gates=GATES,
        must_pass_gates=MUST_PASS,
        min_coverage=0.75,
        min_fit_floor=50,
    )

    assert result.fit is None
    assert result.weak_share is None
    assert result.coverage == 0
    assert result.fit_floor == 0
    assert result.fit_ceiling == 100


def test_grade_requires_a_strength() -> None:
    with pytest.raises(ValidationError, match="grade and strength must both be set"):
        DimensionAssessment(grade=2)


@pytest.mark.parametrize(
    ("known_weight", "expected"), [(74, "needs_evidence"), (75, "recommended")]
)
def test_coverage_threshold(known_weight: int, expected: str) -> None:
    weights = {"known": float(known_weight), "unknown": float(100 - known_weight)}
    result = evaluate_candidate(
        weights=weights,
        assessments={"known": DimensionAssessment(grade=4, strength="strong")},
        required_dimensions=set(),
        minimum_strengths={},
        gates={"gate": "pass"},
        must_pass_gates={"gate"},
        min_coverage=0.75,
        min_fit_floor=50,
    )
    assert result.outcome == expected


def test_gate_failure_rejects_candidate() -> None:
    gates: dict[str, GateStatus] = {**GATES, "sector_fit": "fail"}
    result = evaluate_candidate(
        weights=WEIGHTS,
        assessments={},
        required_dimensions=set(),
        minimum_strengths={},
        gates=gates,
        must_pass_gates=MUST_PASS,
        min_coverage=0.75,
        min_fit_floor=50,
    )
    assert result.outcome == "rejected"
    assert "gate_failed:sector_fit" in result.blockers


def test_adding_evidence_never_lowers_floor_and_removing_never_raises_it() -> None:
    for weight in range(1, 100):
        weights = {"known": float(weight), "unknown": float(100 - weight)}
        for grade in range(5):
            known = {"known": DimensionAssessment(grade=grade, strength="moderate")}
            without = evaluate_candidate(
                weights=weights,
                assessments={},
                required_dimensions=set(),
                minimum_strengths={},
                gates={"gate": "pass"},
                must_pass_gates={"gate"},
                min_coverage=0.75,
                min_fit_floor=0,
            )
            with_grade = evaluate_candidate(
                weights=weights,
                assessments=known,
                required_dimensions=set(),
                minimum_strengths={},
                gates={"gate": "pass"},
                must_pass_gates={"gate"},
                min_coverage=0.75,
                min_fit_floor=0,
            )
            assert with_grade.fit_floor >= without.fit_floor
