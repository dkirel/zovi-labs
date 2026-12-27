"""Campaign configuration validation tests."""

import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml
from prospector_world import BASE_CONFIG
from pydantic import ValidationError

from agents_common.config import ConfigFolder
from prospector.config import (
    CampaignConfig,
    FocusConfig,
    PolicyConfig,
    _effective_policy,
    load_config,
)

CONFIG_DIR = BASE_CONFIG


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


def test_focus_rejects_gates_without_questions() -> None:
    focus = _focus_dict()
    focus["questions"][0]["serves"] = ["capital"]
    with pytest.raises(ValidationError, match="served by a question; missing: control"):
        FocusConfig.model_validate(focus)


def test_focus_rejects_questions_serving_unknown_ids() -> None:
    focus = _focus_dict()
    focus["questions"][0]["serves"].append("captial")
    with pytest.raises(ValidationError, match="unknown gates or dimensions: captial"):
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
        _effective_policy(focus, policy)


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"min_coverage": 0.9, "min_fit_floor": 70}, (0.9, 70)),
        ({"min_fit_floor": 70}, (0.75, 70)),
    ],
)
def test_tighter_focus_override_changes_effective_policy(
    tmp_path: Path, overrides: dict[str, float], expected: tuple[float, float]
) -> None:
    root = tmp_path / "config"
    shutil.copytree(CONFIG_DIR, root)
    focus_path = root / "focuses" / "boutique_wellness.yaml"
    focus = yaml.safe_load(focus_path.read_text(encoding="utf-8"))
    focus["policy_overrides"] = {"recommendation": overrides}
    focus_path.write_text(yaml.safe_dump(focus), encoding="utf-8")

    recommendation = load_config("v1", root).policy.recommendation

    assert (recommendation.min_coverage, recommendation.min_fit_floor) == expected


def test_config_dir_is_read_from_the_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "custom"
    shutil.copytree(CONFIG_DIR, root)
    campaign_path = root / "campaigns" / "v1.yaml"
    campaign_path.rename(root / "campaigns" / "custom.yaml")
    campaign = yaml.safe_load((root / "campaigns" / "custom.yaml").read_text(encoding="utf-8"))
    campaign["name"] = "custom"
    (root / "campaigns" / "custom.yaml").write_text(yaml.safe_dump(campaign), encoding="utf-8")
    settings = {"observability": {}, "prospector": {"paths": {"config_dir": str(root)}}}
    base = tmp_path / "agents/conf/base"
    base.mkdir(parents=True)
    (base / "settings.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
    monkeypatch.delenv("PROSPECTOR_CONFIG_DIR", raising=False)
    monkeypatch.chdir(tmp_path)

    assert load_config("custom").campaign.name == "custom"


def test_empty_config_dir_uses_default(
    clean_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROSPECTOR_CONFIG_DIR", "")

    assert load_config("v1").campaign.name == "v1"


def test_local_files_change_or_add_to_the_base_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = ConfigFolder(CONFIG_DIR, tmp_path)
    monkeypatch.setattr("prospector.config.config_folder", lambda: folder)
    before = load_config("v1")
    (tmp_path / "policy.yaml").write_text("recommendation: {min_fit_floor: 65}\n", encoding="utf-8")
    (tmp_path / "campaigns").mkdir()
    campaign = yaml.safe_load((CONFIG_DIR / "campaigns/v1.yaml").read_text(encoding="utf-8"))
    (tmp_path / "campaigns/mine.yaml").write_text(
        yaml.safe_dump(campaign | {"name": "mine"}), encoding="utf-8"
    )

    mine = load_config("mine")
    assert mine.campaign.name == "mine"
    assert mine.policy.recommendation.min_fit_floor == 65
    assert mine.policy.recommendation.min_coverage == before.policy.recommendation.min_coverage
    assert mine.policy.budgets == before.policy.budgets
    # A folder that is named explicitly is read on its own.
    assert load_config("v1", CONFIG_DIR).policy == before.policy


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
            {"id": "ownership", "serves": ["capital", "control"], "ask": "Who owns it?"},
            {"id": "demand", "serves": ["demand"], "ask": "Demand?"},
            {"id": "community", "serves": ["community"], "ask": "Community?"},
        ],
    }
