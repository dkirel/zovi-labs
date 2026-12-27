"""Typed campaign configuration loading and validation."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar

import yaml
from pydantic import Field, model_validator

from prospector.schemas import StrictModel
from prospector.settings import ProspectorSettings
from prospector.state import Stage
from prospector.utils.text import sha256_hex

Effort = Literal["low", "medium", "high", "xhigh", "max"]
Strength = Literal["strong", "moderate", "weak"]
NonEmptyStr = Annotated[str, Field(min_length=1)]

CONF_DIR = Path(__file__).resolve().parents[3] / "conf"
DEFAULT_CONFIG_DIR = CONF_DIR / "base" / "mna_prospector"
# Git-ignored. Its files add to those in `base`, or change some of their values.
LOCAL_CONFIG_DIR = CONF_DIR / "local" / "mna_prospector"


class ConfigFile(StrictModel):
    """One YAML file."""

    version: int = Field(ge=1)


ConfigFileT = TypeVar("ConfigFileT", bound=ConfigFile)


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

    def of_stage(self, stage: Stage) -> Budget:
        return getattr(self, stage)


class PolicyConfig(ConfigFile):
    recommendation: RecommendationPolicy
    evidence: EvidencePolicy
    budgets: Budgets


class CampaignConfig(ConfigFile):
    name: NonEmptyStr
    focus: NonEmptyStr
    geography: NonEmptyStr
    max_recommendations: int = Field(ge=1)
    max_investigations: int = Field(ge=1)
    max_screened: int = Field(default=300, ge=1)
    exploration_share: float = Field(default=0.2, ge=0, le=1)
    sample_seed: int = 7


class GateConfig(StrictModel):
    kind: NonEmptyStr
    question: NonEmptyStr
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
    min_strength: Strength | None = None
    question: NonEmptyStr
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
    id: NonEmptyStr
    serves: list[str] = Field(min_length=1)
    ask: NonEmptyStr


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


class FocusConfig(ConfigFile):
    name: NonEmptyStr
    thesis: NonEmptyStr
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

    def target(self) -> dict[str, Any]:
        """What to look for, as models are told it."""
        return self.model_dump(include={"thesis", "include", "exclude"})


class GeographyConfig(ConfigFile):
    name: NonEmptyStr
    country: str = Field(min_length=2, max_length=2)
    region: NonEmptyStr
    place_names: list[str]
    registries: list[str]


class ModelPrice(StrictModel):
    as_of: date | None = None
    source_url: str | None = None
    input_usd_per_million: float | None = Field(default=None, ge=0)
    output_usd_per_million: float | None = Field(default=None, ge=0)
    cache_read_usd_per_million: float | None = Field(default=None, ge=0)
    cache_write_usd_per_million: float | None = Field(default=None, ge=0)
    max_prompt_tokens: int | None = Field(default=None, ge=1)


class SearchToolConfig(StrictModel):
    """How to search the web, and what a search costs."""

    # A name from `prospector.llm.providers.SEARCH_PROVIDERS`, in the files of `search/`.
    # Without one, the model provider searches with its own tool.
    provider: NonEmptyStr | None = None
    # The version of the model provider's tool, or the search depth of a search provider.
    version: str | None = None
    # What a search provider calls each country code. A country that is not listed is not favoured.
    country_names: dict[str, str] = Field(default_factory=dict)
    price_usd_per_request: float | None = Field(default=None, ge=0)
    as_of: date | None = None
    source_url: NonEmptyStr


class SearchConfig(ConfigFile):
    """A search provider that works with every model profile."""

    search_tool: SearchToolConfig


class ModelConfig(ConfigFile):
    """One model profile: a provider, and which of its models does what."""

    # A name from `prospector.llm.providers.PROVIDERS`.
    provider: NonEmptyStr
    pricing_review_days: int = Field(ge=1)
    roles: dict[str, str] = Field(min_length=1)
    efforts: dict[str, Effort] = Field(default_factory=dict)
    max_output_tokens: dict[str, int] = Field(default_factory=dict)
    prices: dict[str, ModelPrice]
    # In a profile, the model provider's own search. `load_config` replaces it with the search that
    # `prospector.web_search.provider` picks, or with None when web search is off.
    search_tool: SearchToolConfig | None = None
    # Whether `discover` searches too. Each page it finds costs a model call, which a low daily
    # quota may not allow.
    search_in_discovery: bool = True
    # Paces calls to each model, for accounts with a low quota.
    requests_per_minute: float | None = Field(default=None, gt=0)


class FetchConfig(StrictModel):
    blocked_domains: list[str]
    requests_per_second_per_domain: float = Field(gt=0, le=1)
    timeout_seconds: float = Field(gt=0)
    max_bytes: int = Field(ge=1)
    cache_days: int = Field(ge=0)


class OvertureConfig(StrictModel):
    release: NonEmptyStr
    path: NonEmptyStr
    min_confidence: float = Field(ge=0, le=1)
    excluded_operating_status: list[str]


class MatchingConfig(StrictModel):
    merge_threshold: float = Field(ge=0, le=100)
    review_threshold: float = Field(ge=0, le=100)
    max_model_calls: int = Field(ge=0)


class ChainsConfig(StrictModel):
    margin_degrees: float = Field(ge=0)
    min_locations: int = Field(ge=2)
    min_name_share: float = Field(gt=0, le=1)


class TechnologiesConfig(StrictModel):
    url: NonEmptyStr
    categories: list[str] = Field(min_length=1)


class SourcesConfig(ConfigFile):
    fetch: FetchConfig
    overture: OvertureConfig
    matching: MatchingConfig
    chains: ChainsConfig
    technologies: TechnologiesConfig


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


def _merge(base: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    """Change only the values given, in nested mappings too. A list is replaced as a whole."""
    merged = base | changes
    for key in base.keys() & changes.keys():
        if isinstance(base[key], dict) and isinstance(changes[key], dict):
            merged[key] = _merge(base[key], changes[key])
    return merged


def load_config(campaign_name: str, config_dir: Path | None = None) -> ResolvedConfig:
    """Load and validate one campaign and its referenced configuration files.

    The returned policy is the effective one, with any focus overrides applied. The model profile
    and its search tool are the ones chosen in `settings.yaml`.
    Files in `conf/local/` change those in `conf/base/`, unless another folder is given.
    """
    settings = ProspectorSettings()
    chosen = config_dir or settings.config_dir
    root = chosen or DEFAULT_CONFIG_DIR

    def load(model: type[ConfigFileT], path: str) -> ConfigFileT:
        file, local = root / f"{path}.yaml", LOCAL_CONFIG_DIR / f"{path}.yaml"
        if chosen or not local.is_file():
            return model.model_validate(_read_yaml(file))
        base = _read_yaml(file) if file.is_file() else {}
        return model.model_validate(_merge(base, _read_yaml(local)))

    campaign = load(CampaignConfig, f"campaigns/{campaign_name}")
    if campaign.name != campaign_name:
        raise ValueError(
            f"campaign file name {campaign_name!r} does not match configured name {campaign.name!r}"
        )
    focus = load(FocusConfig, f"focuses/{campaign.focus}")
    models = load(ModelConfig, f"models/{settings.model_profile}")
    if settings.web_search == "off":
        search_tool = None
    elif settings.web_search == "native":
        search_tool = models.search_tool
        if search_tool is None:
            raise ValueError(
                f"model profile {settings.model_profile!r} has no web search of its own: "
                "set prospector.web_search.provider to tavily or off in settings.yaml"
            )
    else:
        search_tool = load(SearchConfig, f"search/{settings.web_search}").search_tool
    files: dict[str, Any] = {
        "campaign": campaign,
        "focus": focus,
        "geography": load(GeographyConfig, f"geographies/{campaign.geography}"),
        "policy": _effective_policy(focus, load(PolicyConfig, "policy")),
        "models": models.model_copy(update={"search_tool": search_tool}),
        "sources": load(SourcesConfig, "sources"),
    }
    canonical = {name: file.model_dump(mode="json") for name, file in files.items()}
    digest = sha256_hex(json.dumps(canonical, sort_keys=True, separators=(",", ":")))
    return ResolvedConfig(**files, config_dir=root, config_hash=digest)


def _effective_policy(focus: FocusConfig, policy: PolicyConfig) -> PolicyConfig:
    """Merge the focus's overrides into the policy. They may raise a floor, never lower it."""
    overrides = focus.policy_overrides
    if overrides is None or overrides.recommendation is None:
        return policy
    changes = overrides.recommendation.model_dump(exclude_none=True)
    for name, value in changes.items():
        if value < getattr(policy.recommendation, name):
            raise ValueError(f"focus policy override cannot lower recommendation.{name}")
    recommendation = policy.recommendation.model_copy(update=changes)
    return policy.model_copy(update={"recommendation": recommendation})
