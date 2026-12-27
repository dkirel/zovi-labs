"""Settings that every agent has, on top of the workspace ones."""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal

from pydantic import BeforeValidator, SecretStr

from workflows_shared.settings import Settings


def _yaml_off_is_a_word(value: object) -> object:
    """YAML reads an unquoted `off` as false."""
    return "off" if value is False else value


# `off`, `native` for the model provider's own search, or a file in the agent's `search/` folder.
WebSearchChoice = Annotated[str, BeforeValidator(_yaml_off_is_a_word)]
CheckpointBackend = Literal["sqlite", "postgres"]


class AgentSettings(Settings):
    """The keys of every model and search provider. Each agent subclasses it for its own settings.

    `anthropic_api_key` and the Langfuse settings come from `Settings`.
    """

    # An agent on defaults alone could use another model than the one that was chosen.
    conf_required: ClassVar[bool] = True

    google_api_key: SecretStr | None = None
    tavily_api_key: SecretStr | None = None
