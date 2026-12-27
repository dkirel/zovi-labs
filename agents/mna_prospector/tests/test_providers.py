"""The provider registry and the model profiles that ship with the project."""

from __future__ import annotations

from pathlib import Path

import pytest
from prospector_world import BASE_CONFIG

from agents_common.llm.errors import ProviderSetupError
from agents_common.llm.provider import ProviderReply, ProviderRequest
from agents_common.llm.providers import (
    PROVIDERS,
    SEARCH_PROVIDERS,
    api_key,
    make_provider,
    make_search_provider,
    require_search_key,
)
from agents_common.llm.providers.anthropic import AnthropicClient
from agents_common.llm.providers.pacing import PacedClient
from agents_common.llm.providers.retrying import RetryingClient
from agents_common.llm.providers.tavily import TavilyClient
from prospector.config import ModelProfile, load_config
from prospector.settings import ProspectorSettings

CONFIG_DIR = BASE_CONFIG
PROFILES = sorted(path.stem for path in (CONFIG_DIR / "models").glob("*.yaml"))
REQUEST = ProviderRequest("grade", "m", "v1", "system", [{"role": "user", "content": "x"}], 10)


def load_models(
    profile: str, monkeypatch: pytest.MonkeyPatch, web_search: str | None = None
) -> ModelProfile:
    """Load a profile, by default with the search of its provider if it has one."""
    can_search = PROVIDERS[profile].can_search
    monkeypatch.setenv("PROSPECTOR_MODEL_PROFILE", profile)
    monkeypatch.setenv("PROSPECTOR_WEB_SEARCH", web_search or ("native" if can_search else "off"))
    return load_config("v1", CONFIG_DIR).models


@pytest.mark.parametrize("profile", PROFILES)
def test_every_profile_can_be_opened_and_covers_every_role(
    profile: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = load_models(profile, monkeypatch)
    make_provider(models, ProspectorSettings())
    prompts = Path(__file__).parents[1] / "src/prospector/prompts"
    roles = {path.stem for path in prompts.glob("*.md")}
    assert set(models.roles) == (roles if models.search_tool else roles - {"search"})
    assert set(models.roles.values()) <= set(models.prices)


def test_the_profile_setting_picks_the_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    settings = ProspectorSettings()
    claude = make_provider(load_models("anthropic", monkeypatch), settings)
    assert isinstance(claude, RetryingClient)
    assert isinstance(claude._provider, AnthropicClient)
    gemini = make_provider(load_models("gemini", monkeypatch), settings)
    # Retries go through the pacing, and not around it.
    assert isinstance(gemini, RetryingClient)
    assert isinstance(gemini._provider, PacedClient)
    with pytest.raises(ProviderSetupError, match="no API key"):
        gemini.send(REQUEST)


def test_every_provider_has_a_key_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, spec in (PROVIDERS | SEARCH_PROVIDERS).items():
        monkeypatch.setenv(spec.key_setting.upper(), f"{name}-key")
        assert api_key(name, ProspectorSettings()) == f"{name}-key"


def test_profiles_that_cannot_work_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    models = load_models("anthropic", monkeypatch)
    settings = ProspectorSettings()
    with pytest.raises(ValueError, match="unknown model provider"):
        make_provider(models.model_copy(update={"provider": "other"}), settings)
    with pytest.raises(ValueError, match="cannot search"):
        make_provider(models.model_copy(update={"provider": "gemini"}), settings)


@pytest.mark.parametrize("profile", PROFILES)
def test_tavily_works_with_every_profile(profile: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "")
    models = load_models(profile, monkeypatch, "tavily")
    assert models.search_tool and models.search_tool.provider == "tavily"
    make_provider(models, ProspectorSettings())
    searcher = make_search_provider(models, ProspectorSettings())
    assert isinstance(searcher, RetryingClient)
    assert isinstance(searcher._provider, TavilyClient)
    with pytest.raises(ProviderSetupError, match="TAVILY_API_KEY"):
        require_search_key(models, ProspectorSettings())
    monkeypatch.setenv("TAVILY_API_KEY", "key")
    require_search_key(models, ProspectorSettings())


@pytest.mark.parametrize("profile", PROFILES)
def test_web_search_can_be_off_with_every_profile(
    profile: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = load_models(profile, monkeypatch, "off")
    assert models.search_tool is None
    assert make_search_provider(models, ProspectorSettings()) is None
    require_search_key(models, ProspectorSettings())


def test_native_search_needs_a_provider_that_has_it(monkeypatch: pytest.MonkeyPatch) -> None:
    claude = load_models("anthropic", monkeypatch, "native")
    assert claude.search_tool and claude.search_tool.provider is None
    assert make_search_provider(claude, ProspectorSettings()) is None
    with pytest.raises(ValueError, match="no web search of its own"):
        load_models("gemini", monkeypatch, "native")
    with pytest.raises(ValueError, match="missing config file"):
        load_models("gemini", monkeypatch, "other")


def test_tavily_is_the_default(clean_project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PROSPECTOR_WEB_SEARCH")
    assert ProspectorSettings().web_search == "tavily"


def test_pacing_is_shared_by_the_roles_of_one_model() -> None:
    class Echo:
        def send(self, request: ProviderRequest) -> ProviderReply:
            return ProviderReply([], "end_turn")

    paced = PacedClient(Echo(), 60)
    paced.send(REQUEST)
    paced.send(REQUEST)
    assert len(paced._limiters) == 1
