"""Prospector settings layered over the shared workspace settings."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import SettingsConfigDict

from workflows_shared.settings import Settings


class ProspectorSettings(Settings):
    """Environment-backed configuration for the Prospector application."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    config_dir: Path | None = Field(default=None, validation_alias="PROSPECTOR_CONFIG_DIR")
    model_profile: str = Field(
        default="anthropic", min_length=1, validation_alias="PROSPECTOR_MODEL_PROFILE"
    )
    # `off`, `native` for the model provider's own search, or a file in `config/search/`.
    web_search: str = Field(
        default="tavily", min_length=1, validation_alias="PROSPECTOR_WEB_SEARCH"
    )
    google_api_key: SecretStr | None = None
    tavily_api_key: SecretStr | None = None
    checkpointer: Literal["sqlite", "postgres"] = Field(
        default="sqlite", validation_alias="PROSPECTOR_CHECKPOINTER"
    )
    sqlite_checkpoint_path: Path = Field(
        default=Path("agents/mna_prospector/data/checkpoints.sqlite"),
        validation_alias="PROSPECTOR_SQLITE_CHECKPOINT_PATH",
    )
    pricing_review_days: int = Field(
        default=90, ge=1, validation_alias="PROSPECTOR_PRICING_REVIEW_DAYS"
    )
    sec_user_agent: str | None = Field(default=None, validation_alias="PROSPECTOR_SEC_USER_AGENT")
    operator_contact: str | None = Field(
        default=None, validation_alias="PROSPECTOR_OPERATOR_CONTACT"
    )
    output_dir: Path = Field(
        default=Path("agents/mna_prospector/data/reports"),
        validation_alias="PROSPECTOR_OUTPUT_DIR",
    )
    fetch_proxy: str | None = Field(default=None, validation_alias="PROSPECTOR_FETCH_PROXY")

    @field_validator("config_dir", "fetch_proxy", "operator_contact", mode="before")
    @classmethod
    def empty_string_is_unset(cls, value: object) -> object:
        """Treat an empty value as unset; `Path("")` would mean the current directory."""
        return None if value == "" else value
