"""Prospector settings layered over the shared workspace settings."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator

from workflows_shared.settings import ConfigKey, Settings


class ProspectorSettings(Settings):
    """Secrets from `.env`, and the `prospector` section of the files in `agents/conf/`.

    Each `validation_alias` is the environment variable that overrides the setting.
    """

    google_api_key: SecretStr | None = None
    tavily_api_key: SecretStr | None = None
    # Kept with the secrets because a proxy URL can contain a password.
    fetch_proxy: str | None = Field(default=None, validation_alias="PROSPECTOR_FETCH_PROXY")

    model_profile: Annotated[str, ConfigKey("prospector.models.profile")] = Field(
        default="anthropic", min_length=1, validation_alias="PROSPECTOR_MODEL_PROFILE"
    )
    pricing_review_days: Annotated[int, ConfigKey("prospector.models.pricing_review_days")] = Field(
        default=90, ge=1, validation_alias="PROSPECTOR_PRICING_REVIEW_DAYS"
    )
    # `off`, `native` for the model provider's own search, or a file in `search/`.
    web_search: Annotated[str, ConfigKey("prospector.web_search.provider")] = Field(
        default="tavily", min_length=1, validation_alias="PROSPECTOR_WEB_SEARCH"
    )
    operator_contact: Annotated[str | None, ConfigKey("prospector.identity.operator_contact")] = (
        Field(default=None, validation_alias="PROSPECTOR_OPERATOR_CONTACT")
    )
    sec_user_agent: Annotated[str | None, ConfigKey("prospector.identity.sec_user_agent")] = Field(
        default=None, validation_alias="PROSPECTOR_SEC_USER_AGENT"
    )
    checkpointer: Annotated[
        Literal["sqlite", "postgres"], ConfigKey("prospector.checkpoints.backend")
    ] = Field(default="sqlite", validation_alias="PROSPECTOR_CHECKPOINTER")
    sqlite_checkpoint_path: Annotated[Path, ConfigKey("prospector.checkpoints.sqlite_path")] = (
        Field(
            default=Path("agents/mna_prospector/data/checkpoints.sqlite"),
            validation_alias="PROSPECTOR_SQLITE_CHECKPOINT_PATH",
        )
    )
    config_dir: Annotated[Path | None, ConfigKey("prospector.paths.config_dir")] = Field(
        default=None, validation_alias="PROSPECTOR_CONFIG_DIR"
    )
    output_dir: Annotated[Path, ConfigKey("prospector.paths.output_dir")] = Field(
        default=Path("agents/mna_prospector/data/reports"),
        validation_alias="PROSPECTOR_OUTPUT_DIR",
    )

    @field_validator("config_dir", "fetch_proxy", "operator_contact", mode="before")
    @classmethod
    def empty_string_is_unset(cls, value: object) -> object:
        """Treat an empty value as unset; `Path("")` would mean the current directory."""
        return None if value == "" else value

    @field_validator("web_search", mode="before")
    @classmethod
    def yaml_off_is_a_word(cls, value: object) -> object:
        """YAML reads an unquoted `off` as false."""
        return "off" if value is False else value
