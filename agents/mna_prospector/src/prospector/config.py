"""Typed campaign configuration loading and validation."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from prospector.settings import ProspectorSettings

Effort = Literal["low", "medium", "high", "xhigh", "max"]

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


class StrictModel(BaseModel):
    """Base for validated configuration records."""

    model_config = ConfigDict(extra="forbid")


class RecommendationPolicy(StrictModel):
    min_coverage: float = Field(ge=0, le=1)
    min_fit_floor: float = Field(ge=0, le=100)


class EvidencePolicy(StrictModel):
    independent_origins_for_strong: int = Field(ge=1)
    near_duplicate_similarity: float = Field(ge=0, le=1)
    max_age_days: dict[str, int] = Field(min_length=1)


class Budget(StrictModel):
    tool_calls: int = Field(ge=0)
    fetches: int = Field(ge=0)
    usd: float = Field(ge=0)


class Budgets(StrictModel):
    disqualifiers: Budget
    investigate: Budget
    follow_up: Budget
    candidate_total_usd: float = Field(gt=0)
    max_calls_without_new_claim: int = Field(ge=1)


class PolicyConfig(StrictModel):
    version: int = Field(ge=1)
    recommendation: RecommendationPolicy
    evidence: EvidencePolicy
    budgets: Budgets


class CampaignConfig(StrictModel):
    version: int = Field(ge=1)
    name: str = Field(min_length=1)
    focus: str = Field(min_length=1)
    geography: str = Field(min_length=1)
    max_recommendations: int = Field(ge=1)
    max_investigations: int = Field(ge=1)
    max_screened: int = Field(default=300, ge=1)
    exploration_share: float = Field(default=0.2, ge=0, le=1)
    sample_seed: int = 7


class GateConfig(StrictModel):
    kind: str = Field(min_length=1)
    question: str = Field(min_length=1)
    must_pass: bool = False
    ownership_scope: str | None = None

    @model_validator(mode="after")
    def ownership_has_scope(self) -> GateConfig:
        if self.kind == "ownership" and not self.ownership_scope:
            raise ValueError("ownership gates require ownership_scope")
        if self.kind != "ownership" and self.ownership_scope is not None:
            raise ValueError("ownership_scope is only valid for ownership gates")
        return self


class DimensionConfig(StrictModel):
    weight: float = Field(gt=0)
    required: bool = False
    independent_from_grade: int | None = Field(default=None, ge=0, le=4)
    min_strength: Literal["strong", "moderate", "weak"] | None = None
    question: str = Field(min_length=1)
    anchors: dict[int, str]

    @model_validator(mode="after")
    def has_five_anchors(self) -> DimensionConfig:
        if set(self.anchors) != set(range(5)):
            raise ValueError("each dimension must define anchors 0 through 4")
        if any(not anchor.strip() for anchor in self.anchors.values()):
            raise ValueError("dimension anchors must not be empty")
        low_anchor_text = " ".join(self.anchors[grade].casefold() for grade in (0, 1))
        silence_indicators = ("no evidence", "no sign", "unknown", "not found", "absence of")
        if any(indicator in low_anchor_text for indicator in silence_indicators):
            raise ValueError(
                "low anchors must describe evidence, not silence or missing information"
            )
        return self


class QuestionConfig(StrictModel):
    id: str = Field(min_length=1)
    serves: list[str] = Field(min_length=1)
    ask: str = Field(min_length=1)


class RecommendationOverrides(StrictModel):
    min_coverage: float | None = Field(default=None, ge=0, le=1)
    min_fit_floor: float | None = Field(default=None, ge=0, le=100)


class FocusPolicyOverrides(StrictModel):
    recommendation: RecommendationOverrides | None = None


class DiscoveryConfig(StrictModel):
    overture_taxonomy: list[str]
    search_templates: list[str] = Field(min_length=1)
    search_terms: list[str] = Field(min_length=1)
    max_searches: int = Field(ge=1)


class FocusConfig(StrictModel):
    version: int = Field(ge=1)
    name: str = Field(min_length=1)
    thesis: str = Field(min_length=1)
    include: list[str]
    exclude: list[str]
    discovery: DiscoveryConfig
    gates: dict[str, GateConfig]
    dimensions: dict[str, DimensionConfig]
    questions: list[QuestionConfig]
    triggers: list[str] = Field(default_factory=list)
    policy_overrides: FocusPolicyOverrides | None = None

    @model_validator(mode="after")
    def validate_focus_rules(self) -> FocusConfig:
        if not self.gates:
            raise ValueError("focus must define at least one gate")
        ownership_scopes = [
            gate.ownership_scope for gate in self.gates.values() if gate.kind == "ownership"
        ]
        if ownership_scopes.count("capital") != 1:
            raise ValueError("focus must define exactly one ownership gate with scope 'capital'")
        if ownership_scopes.count("control") != 1:
            raise ValueError("focus must define exactly one ownership gate with scope 'control'")
        if len(ownership_scopes) != 2:
            raise ValueError("focus must define exactly two ownership gates")
        if not self.dimensions:
            raise ValueError("focus must define at least one scoring dimension")
        total_weight = sum(dimension.weight for dimension in self.dimensions.values())
        if abs(total_weight - 100) > 1e-8:
            raise ValueError(f"dimension weights must sum to 100 (got {total_weight:g})")
        targets = set(self.gates) | set(self.dimensions)
        served = {target for question in self.questions for target in question.serves}
        unknown = sorted(served - targets)
        if unknown:
            raise ValueError(f"questions serve unknown gates or dimensions: {', '.join(unknown)}")
        missing = sorted(targets - served)
        if missing:
            raise ValueError(
                "every gate and dimension must be served by a question; "
                f"missing: {', '.join(missing)}"
            )
        return self


class BoundingBox(StrictModel):
    west: float = Field(ge=-180, le=180)
    south: float = Field(ge=-90, le=90)
    east: float = Field(ge=-180, le=180)
    north: float = Field(ge=-90, le=90)

    @model_validator(mode="after")
    def ordered_bounds(self) -> BoundingBox:
        if self.west >= self.east or self.south >= self.north:
            raise ValueError("bounding box must have west < east and south < north")
        return self


class BoundarySource(StrictModel):
    publisher: str = Field(min_length=1)
    version_or_date: str = Field(min_length=1)
    url: str = Field(min_length=1)
    license: str = Field(min_length=1)


class GeographyConfig(StrictModel):
    version: int = Field(ge=1)
    name: str = Field(min_length=1)
    country: str = Field(min_length=2, max_length=2)
    region: str = Field(min_length=1)
    place_names: list[str]
    bbox: BoundingBox
    boundary_file: str | None = None
    boundary_source: BoundarySource | None = None
    boundary_tolerance_km: float = Field(default=0, ge=0)
    registries: list[str]


class ModelPrice(StrictModel):
    as_of: date | None = None
    source_url: str | None = None
    input_usd_per_million: float | None = Field(default=None, ge=0)
    output_usd_per_million: float | None = Field(default=None, ge=0)
    cache_read_usd_per_million: float | None = Field(default=None, ge=0)
    cache_write_usd_per_million: float | None = Field(default=None, ge=0)
    max_prompt_tokens: int | None = Field(default=None, ge=1)


class SearchToolPrice(StrictModel):
    version: str | None = None
    price_usd_per_request: float | None = Field(default=None, ge=0)
    as_of: date | None = None
    source_url: str = Field(min_length=1)


class ModelConfig(StrictModel):
    version: int = Field(ge=1)
    pricing_review_days: int = Field(ge=1)
    roles: dict[str, str] = Field(min_length=1)
    efforts: dict[str, Effort] = Field(default_factory=dict)
    max_output_tokens: dict[str, int] = Field(default_factory=dict)
    prices: dict[str, ModelPrice]
    search_tool: SearchToolPrice


class FetchConfig(StrictModel):
    blocked_domains: list[str]
    requests_per_second_per_domain: float = Field(gt=0, le=1)
    timeout_seconds: float = Field(gt=0)
    max_bytes: int = Field(ge=1)
    cache_days: int = Field(ge=0)


class OvertureConfig(StrictModel):
    release: str = Field(min_length=1)
    path: str = Field(min_length=1)
    min_confidence: float = Field(ge=0, le=1)
    excluded_operating_status: list[str]


class MatchingConfig(StrictModel):
    merge_threshold: float = Field(ge=0, le=100)
    review_threshold: float = Field(ge=0, le=100)
    max_model_calls: int = Field(ge=0)


class FranchiseConfig(StrictModel):
    names: list[str] = Field(default_factory=list)
    domains: list[str] = Field(default_factory=list)


class SourcesConfig(StrictModel):
    version: int = Field(ge=1)
    fetch: FetchConfig
    overture: OvertureConfig
    matching: MatchingConfig
    shared_hosts: list[str]
    franchises: FranchiseConfig


class ResolvedConfig(StrictModel):
    campaign: CampaignConfig
    focus: FocusConfig
    geography: GeographyConfig
    policy: PolicyConfig
    models: ModelConfig
    sources: SourcesConfig
    config_dir: Path
    config_hash: str


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as file:
            value = yaml.safe_load(file)
    except FileNotFoundError as error:
        raise ValueError(f"missing Prospector config file: {path}") from error
    except yaml.YAMLError as error:
        raise ValueError(f"invalid YAML in {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"configuration file must contain a YAML mapping: {path}")
    return value


def load_config(campaign_name: str, config_dir: Path | None = None) -> ResolvedConfig:
    """Load and validate one campaign and its referenced configuration files.

    The returned policy is the effective one, with any focus overrides applied.
    """
    root = config_dir or ProspectorSettings().config_dir or DEFAULT_CONFIG_DIR
    campaign_data = CampaignConfig.model_validate(
        _read_yaml(root / "campaigns" / f"{campaign_name}.yaml")
    )
    if campaign_data.name != campaign_name:
        raise ValueError(
            f"campaign file name {campaign_name!r} does not match configured name "
            f"{campaign_data.name!r}"
        )
    focus_data = FocusConfig.model_validate(
        _read_yaml(root / "focuses" / f"{campaign_data.focus}.yaml")
    )
    geography_data = GeographyConfig.model_validate(
        _read_yaml(root / "geographies" / f"{campaign_data.geography}.yaml")
    )
    policy_data = PolicyConfig.model_validate(_read_yaml(root / "policy.yaml"))
    models_data = ModelConfig.model_validate(_read_yaml(root / "models.yaml"))
    sources_data = SourcesConfig.model_validate(_read_yaml(root / "sources.yaml"))
    _validate_policy_tightening(focus_data, policy_data)
    policy_data = _apply_policy_overrides(focus_data, policy_data)

    canonical = {
        "campaign": campaign_data.model_dump(mode="json"),
        "focus": focus_data.model_dump(mode="json"),
        "geography": geography_data.model_dump(mode="json"),
        "policy": policy_data.model_dump(mode="json"),
        "models": models_data.model_dump(mode="json"),
        "sources": sources_data.model_dump(mode="json"),
    }
    digest = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return ResolvedConfig(
        campaign=campaign_data,
        focus=focus_data,
        geography=geography_data,
        policy=policy_data,
        models=models_data,
        sources=sources_data,
        config_dir=root,
        config_hash=digest,
    )


def _apply_policy_overrides(focus: FocusConfig, policy: PolicyConfig) -> PolicyConfig:
    """Return the policy with the focus's already validated overrides merged in."""
    overrides = focus.policy_overrides
    if overrides is None or overrides.recommendation is None:
        return policy
    recommendation = policy.recommendation.model_copy(
        update=overrides.recommendation.model_dump(exclude_none=True)
    )
    return policy.model_copy(update={"recommendation": recommendation})


def _validate_policy_tightening(focus: FocusConfig, policy: PolicyConfig) -> None:
    """Reject focus-level overrides that would weaken global policy floors."""
    overrides = focus.policy_overrides
    if overrides is None or overrides.recommendation is None:
        return
    recommendation = overrides.recommendation
    if (
        recommendation.min_coverage is not None
        and recommendation.min_coverage < policy.recommendation.min_coverage
    ):
        raise ValueError("focus policy override cannot lower recommendation.min_coverage")
    if (
        recommendation.min_fit_floor is not None
        and recommendation.min_fit_floor < policy.recommendation.min_fit_floor
    ):
        raise ValueError("focus policy override cannot lower recommendation.min_fit_floor")
