"""Every model API that a profile in `config/models/` can name.

This is the only place that lists providers. A provider is the company or API behind the models, and
a client is the code that calls it. Providers can share a client, as those behind LangChain do.

To add a provider that LangChain supports:

1. Add its LangChain package to `pyproject.toml`.
2. Add its key to `settings.py` and the root `.env.example`.
3. Describe what is special about it in an `Integration`, in a module next to `gemini.py`.
4. Add it to `PROVIDERS` below.
5. Add a profile to `config/models/`, with a model for each role and their prices.
6. Run `make test-live` with `PROSPECTOR_MODEL_PROFILE` set to that profile.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from prospector.config import ModelConfig
from prospector.llm.provider import Provider
from prospector.llm.providers.anthropic import AnthropicClient
from prospector.llm.providers.gemini import GEMINI
from prospector.llm.providers.langchain import Integration, LangChainClient
from prospector.llm.providers.pacing import PacedClient
from prospector.settings import ProspectorSettings


@dataclass(frozen=True)
class ProviderSpec:
    # The field of `ProspectorSettings` that holds the key.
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


def api_key(provider: str, settings: ProspectorSettings) -> str | None:
    """The provider's key, or None if it is not set."""
    key = getattr(settings, _spec(provider).key_setting)
    return key.get_secret_value() or None if key else None


def make_provider(models: ModelConfig, settings: ProspectorSettings) -> Provider:
    """The client that the model profile asks for."""
    spec = _spec(models.provider)
    if models.search_tool and not spec.can_search:
        raise ValueError(f"provider {models.provider!r} cannot search: remove `search_tool`")
    provider = spec.open(api_key(models.provider, settings))
    if models.requests_per_minute:
        provider = PacedClient(provider, models.requests_per_minute)
    return provider


def _spec(provider: str) -> ProviderSpec:
    if provider not in PROVIDERS:
        raise ValueError(f"unknown model provider {provider!r}; use one of {sorted(PROVIDERS)}")
    return PROVIDERS[provider]
