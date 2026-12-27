"""Every model API that a model profile, `conf/base/<agent>/models/*.yaml`, can name.

This is the only place that lists providers. A provider is the company or API behind the models, and
a client is the code that calls it. Providers can share a client, as those behind LangChain do.

To add a provider that LangChain supports:

1. Add its LangChain package to `agents/common/pyproject.toml`.
2. Add its key to `AgentSettings` and the root `.env.example`.
3. Describe what is special about it in an `Integration`, in a module next to `gemini.py`.
4. Add it to `PROVIDERS` below.
5. Add a profile to the `models/` folder of each agent that uses it, with a model for each role and
   their prices.
6. Run `make test-live` with `<agent>.models.profile` in `settings.yaml` set to it.

A client sends a request once, and raises `ProviderBusyError` if it may be sent again.

A search provider only runs web searches, and works with every model provider. To add one, write a
client like `tavily.py`, add its key as above, add it to `SEARCH_PROVIDERS`, and add a file to
`conf/base/<agent>/search/`. `<agent>.web_search.provider` picks the file.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from agents_common.llm.config import ModelConfig
from agents_common.llm.errors import ProviderSetupError
from agents_common.llm.provider import Provider
from agents_common.llm.providers.anthropic import AnthropicClient
from agents_common.llm.providers.gemini import GEMINI
from agents_common.llm.providers.langchain import Integration, LangChainClient
from agents_common.llm.providers.pacing import PacedClient
from agents_common.llm.providers.retrying import RetryingClient
from agents_common.llm.providers.tavily import TavilyClient
from agents_common.settings import AgentSettings


@dataclass(frozen=True)
class ProviderSpec:
    # The field of `AgentSettings` that holds the key.
    key_setting: str
    open: Callable[[str | None], Provider]
    # Whether the client can run web searches (`ProviderRequest.search`).
    can_search: bool = False


def _through_langchain(key_setting: str, integration: Integration) -> ProviderSpec:
    return ProviderSpec(key_setting, lambda key: LangChainClient(integration, key))


PROVIDERS: dict[str, ProviderSpec] = {
    "anthropic": ProviderSpec("anthropic_api_key", AnthropicClient, can_search=True),
    "gemini": _through_langchain("google_api_key", GEMINI),
}

SEARCH_PROVIDERS: dict[str, ProviderSpec] = {
    "tavily": ProviderSpec("tavily_api_key", TavilyClient, can_search=True),
}


def api_key(provider: str, settings: AgentSettings) -> str | None:
    """The key of a model or search provider, or None if it is not set."""
    spec = SEARCH_PROVIDERS.get(provider) or _spec(provider)
    key = getattr(settings, spec.key_setting)
    return key.get_secret_value() or None if key else None


def make_provider(models: ModelConfig, settings: AgentSettings) -> Provider:
    """The client that the model profile asks for."""
    spec = _spec(models.provider)
    if models.search_tool and models.search_tool.provider is None and not spec.can_search:
        raise ValueError(f"provider {models.provider!r} cannot search: remove `search_tool`")
    provider = spec.open(api_key(models.provider, settings))
    if models.requests_per_minute:
        provider = PacedClient(provider, models.requests_per_minute)
    return RetryingClient(provider)


def make_search_provider(models: ModelConfig, settings: AgentSettings) -> Provider | None:
    """The separate search client, or None if the model provider searches or search is off."""
    name = models.search_tool.provider if models.search_tool else None
    if name is None:
        return None
    if name not in SEARCH_PROVIDERS:
        raise ValueError(f"unknown search provider {name!r}; use one of {sorted(SEARCH_PROVIDERS)}")
    return RetryingClient(SEARCH_PROVIDERS[name].open(api_key(name, settings)))


def require_search_key(models: ModelConfig, settings: AgentSettings) -> None:
    """Refuse to start work that would stop at its first web search."""
    name = models.search_tool.provider if models.search_tool else None
    if name is not None and api_key(name, settings) is None:
        variable = SEARCH_PROVIDERS[name].key_setting.upper()
        raise ProviderSetupError(
            f"no API key for web search: set {variable} in .env, or "
            "web_search.provider: off in the agent's settings.yaml"
        )


def _spec(provider: str) -> ProviderSpec:
    if provider not in PROVIDERS:
        raise ValueError(f"unknown model provider {provider!r}; use one of {sorted(PROVIDERS)}")
    return PROVIDERS[provider]
