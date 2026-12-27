"""The provider registry and the model profiles that ship with the project."""

from __future__ import annotations

from pathlib import Path

import pytest

from prospector.config import ModelConfig, load_config
from prospector.llm.errors import ProviderSetupError
from prospector.llm.provider import ProviderReply, ProviderRequest
from prospector.llm.providers import (
    PROVIDERS,
    SEARCH_PROVIDERS,
    api_key,
    make_provider,
    make_search_provider,
)
from prospector.llm.providers.anthropic import AnthropicClient
from prospector.llm.providers.pacing import PacedClient
from prospector.settings import ProspectorSettings

CONFIG_DIR = Path(__file__).parents[1] / "config"
PROFILES = sorted(path.stem for path in (CONFIG_DIR / "models").glob("*.yaml"))
REQUEST = ProviderRequest("grade", "m", "v1", "system", [{"role": "user", "content": "x"}], 10)


def load_models(profile: str, monkeypatch: pytest.MonkeyPatch) -> ModelConfig:
    monkeypatch.setenv("PROSPECTOR_MODEL_PROFILE", profile)
    return load_config("v1", CONFIG_DIR).models


@pytest.mark.parametrize("profile", PROFILES)
def test_every_profile_can_be_opened_and_covers_every_role(
    profile: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = load_models(profile, monkeypatch)
    make_provider(models, ProspectorSettings())
    make_search_provider(models, ProspectorSettings())
    prompts = CONFIG_DIR.parent / "src/prospector/prompts"
    roles = {path.stem for path in prompts.glob("*.md")}
    model_searches = models.search_tool is not None and models.search_tool.provider is None
    assert set(models.roles) == (roles if model_searches else roles - {"search"})
    assert set(models.roles.values()) <= set(models.prices)


def test_the_profile_setting_picks_the_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    settings = ProspectorSettings()
    claude = make_provider(load_models("anthropic", monkeypatch), settings)
    assert isinstance(claude, AnthropicClient)
    gemini = make_provider(load_models("gemini", monkeypatch), settings)
    assert isinstance(gemini, PacedClient)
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


def test_pacing_is_shared_by_the_roles_of_one_model() -> None:
    class Echo:
        def send(self, request: ProviderRequest) -> ProviderReply:
            return ProviderReply([], "end_turn")

    paced = PacedClient(Echo(), 60)
    paced.send(REQUEST)
    paced.send(REQUEST)
    assert len(paced._limiters) == 1
