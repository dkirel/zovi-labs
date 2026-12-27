"""Model profiles: which provider and models an agent uses, with their prices and limits."""

from __future__ import annotations

from datetime import date
from typing import Literal, TypeVar

from pydantic import Field

from agents_common.config import ConfigFile, ConfigFolder
from agents_common.schemas import NonEmptyStr, StrictModel

Effort = Literal["low", "medium", "high", "xhigh", "max"]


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

    # A name from `agents_common.llm.providers.SEARCH_PROVIDERS`, in the files of `search/`.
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

    # A name from `agents_common.llm.providers.PROVIDERS`.
    provider: NonEmptyStr
    pricing_review_days: int = Field(ge=1)
    roles: dict[str, str] = Field(min_length=1)
    efforts: dict[str, Effort] = Field(default_factory=dict)
    max_output_tokens: dict[str, int] = Field(default_factory=dict)
    prices: dict[str, ModelPrice]
    # In a profile, the model provider's own search. `load_models` replaces it with the search that
    # the settings pick, or with None when web search is off.
    search_tool: SearchToolConfig | None = None
    # Paces calls to each model, for accounts with a low quota.
    requests_per_minute: float | None = Field(default=None, gt=0)


ModelConfigT = TypeVar("ModelConfigT", bound=ModelConfig)


def load_models(
    folder: ConfigFolder, model: type[ModelConfigT], profile: str, web_search: str
) -> ModelConfigT:
    """Read `models/<profile>.yaml`, with the web search that the agent's settings pick.

    `model` is `ModelConfig`, or an agent's subclass with more options.
    """
    models = folder.load(model, f"models/{profile}")
    if web_search == "off":
        search_tool = None
    elif web_search == "native":
        search_tool = models.search_tool
        if search_tool is None:
            raise ValueError(
                f"model profile {profile!r} has no web search of its own: "
                "set web_search.provider to tavily or off in the agent's settings.yaml"
            )
    else:
        search_tool = folder.load(SearchConfig, f"search/{web_search}").search_tool
    return models.model_copy(update={"search_tool": search_tool})
