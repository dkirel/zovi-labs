"""Campaign configuration validation tests."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from prospector.config import (
    CampaignConfig,
    FocusConfig,
    PolicyConfig,
    _validate_policy_tightening,
    load_config,
)

CONFIG_DIR = Path(__file__).parents[1] / "config"


def test_v1_config_loads_and_has_stable_hash() -> None:
    first = load_config("v1", CONFIG_DIR)
    second = load_config("v1", CONFIG_DIR)

    assert first.focus.name == "boutique_wellness"
    assert first.geography.region == "FL"
    assert first.config_hash == second.config_hash
    assert len(first.config_hash) == 64


def test_campaign_rejects_non_positive_limits() -> None:
    with pytest.raises(ValidationError):
        CampaignConfig.model_validate(
            {
                "version": 1,
                "name": "test",
                "focus": "focus",
                "geography": "place",
                "max_recommendations": 0,
                "max_investigations": 1,
            }
        )


def test_focus_rejects_weights_not_summing_to_one_hundred() -> None:
    focus = _focus_dict()
    focus["dimensions"]["community"]["weight"] = 24
    with pytest.raises(ValidationError, match="weights must sum to 100"):
        FocusConfig.model_validate(focus)


def test_focus_requires_both_ownership_scopes_exactly_once() -> None:
    focus = _focus_dict()
    del focus["gates"]["control"]
    with pytest.raises(ValidationError, match="ownership gate with scope 'control'"):
        FocusConfig.model_validate(focus)


def test_focus_rejects_dimensions_without_questions() -> None:
    focus = _focus_dict()
    focus["questions"] = [
        question for question in focus["questions"] if "community" not in question["serves"]
    ]
    with pytest.raises(ValidationError, match="must be served by a question"):
        FocusConfig.model_validate(focus)


def test_focus_rejects_low_anchors_based_on_missing_evidence() -> None:
    focus = _focus_dict()
    focus["dimensions"]["demand"]["anchors"][0] = "No evidence of demand"
    with pytest.raises(ValidationError, match="must describe evidence"):
        FocusConfig.model_validate(focus)


def test_focus_policy_override_cannot_lower_global_floor() -> None:
    focus_data = _focus_dict()
    focus_data["policy_overrides"] = {"recommendation": {"min_coverage": 0.5}}
    focus = FocusConfig.model_validate(focus_data)
    policy = PolicyConfig.model_validate(
        {
            "version": 1,
            "recommendation": {"min_coverage": 0.75, "min_fit_floor": 50},
            "evidence": {
                "independent_origins_for_strong": 2,
                "near_duplicate_similarity": 0.85,
                "max_age_days": {"default": 730},
            },
            "budgets": {
                "disqualifiers": {"tool_calls": 1, "fetches": 1, "usd": 1},
                "investigate": {"tool_calls": 1, "fetches": 1, "usd": 1},
                "follow_up": {"tool_calls": 1, "fetches": 1, "usd": 1},
                "candidate_total_usd": 1,
                "max_calls_without_new_claim": 1,
            },
        }
    )
    with pytest.raises(ValueError, match="cannot lower recommendation.min_coverage"):
        _validate_policy_tightening(focus, policy)


def _focus_dict() -> dict[str, Any]:
    return {
        "version": 1,
        "name": "fixture_focus",
        "thesis": "A test focus.",
        "include": [],
        "exclude": [],
        "discovery": {
            "overture_taxonomy": [],
            "search_templates": ["{term} {place}"],
            "search_terms": ["sample"],
            "max_searches": 1,
        },
        "gates": {
            "capital": {
                "kind": "ownership",
                "ownership_scope": "capital",
                "question": "Capital?",
            },
            "control": {
                "kind": "ownership",
                "ownership_scope": "control",
                "question": "Control?",
            },
        },
        "dimensions": {
            dimension: {
                "weight": weight,
                "question": f"{dimension}?",
                "anchors": {grade: f"Evidence at level {grade}" for grade in range(5)},
            }
            for dimension, weight in (("demand", 60), ("community", 40))
        },
        "questions": [
            {"id": "demand", "serves": ["demand"], "ask": "Demand?"},
            {"id": "community", "serves": ["community"], "ask": "Community?"},
        ],
    }
