"""Application settings: secrets from `.env`, everything else from `config.yaml`."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import SecretStr
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    InitSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    SettingsError,
)

CONFIG_FILE = Path("config.yaml")


@dataclass(frozen=True)
class ConfigKey:
    """Marks a setting that is not a secret, with its place in `config.yaml`: `section.name`."""

    path: str


class Settings(BaseSettings):
    """Settings shared by every project.

    Environment variables come first, then `.env` for secrets and `config.yaml` for fields with a
    `ConfigKey`. Both files are read from the current working directory. Keep `.env.example` and
    `config.yaml` in sync with these fields.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    anthropic_api_key: SecretStr | None = None
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    database_url: str | None = None

    langfuse_base_url: Annotated[str, ConfigKey("observability.langfuse_base_url")] = (
        "https://cloud.langfuse.com"
    )
    mlflow_tracking_uri: Annotated[str, ConfigKey("observability.mlflow_tracking_uri")] = (
        "http://localhost:5000"
    )
    log_level: Annotated[str, ConfigKey("observability.log_level")] = "INFO"

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        keys = config_keys(settings_cls)
        if isinstance(dotenv_settings, DotEnvSettingsSource):
            _refuse_config_in_dotenv(keys, dotenv_settings)
        config = InitSettingsSource(settings_cls, _read_config(keys))
        return init_settings, env_settings, dotenv_settings, config, file_secret_settings


def config_keys(settings_cls: type[BaseSettings]) -> dict[str, str]:
    """The settings kept in `config.yaml`: each place in the file, and its environment variable."""
    return {
        marker.path: str(field.validation_alias or name)
        for name, field in settings_cls.model_fields.items()
        for marker in field.metadata
        if isinstance(marker, ConfigKey)
    }


def flatten(config: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Turn nested sections into `section.name` keys."""
    values: dict[str, Any] = {}
    for name, value in config.items():
        if isinstance(value, dict):
            values |= flatten(value, f"{prefix}{name}.")
        else:
            values[f"{prefix}{name}"] = value
    return values


def _refuse_config_in_dotenv(keys: dict[str, str], dotenv: DotEnvSettingsSource) -> None:
    """Otherwise a line left in `.env` would silently win over `config.yaml`, or be ignored."""
    moved = [
        f"{variable.upper()} (now {path})"
        for path, variable in keys.items()
        if variable.lower() in dotenv.env_vars
    ]
    if moved:
        raise SettingsError(
            f".env is for secrets only; move these settings to {CONFIG_FILE}: {', '.join(moved)}"
        )


def _read_config(keys: dict[str, str]) -> dict[str, Any]:
    """Read the values in `config.yaml`, by environment variable name. Null means the default."""
    if not CONFIG_FILE.is_file():
        return {}
    try:
        config = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as error:
        raise SettingsError(f"invalid YAML in {CONFIG_FILE}: {error}") from error
    if not isinstance(config, dict):
        raise SettingsError(f"{CONFIG_FILE} must contain a YAML mapping")
    # Other projects' sections are not known here, so only check the sections of these settings.
    sections = {path.split(".")[0] for path in keys}
    values = {
        path: value for path, value in flatten(config).items() if path.split(".")[0] in sections
    }
    unknown = [
        path
        for path, value in values.items()
        # A section with nothing in it reads as null.
        if path not in keys
        and not (value is None and any(key.startswith(f"{path}.") for key in keys))
    ]
    if unknown:
        raise SettingsError(f"unknown settings in {CONFIG_FILE}: {', '.join(unknown)}")
    return {keys[path]: value for path, value in values.items() if value is not None}


@lru_cache
def get_settings() -> Settings:
    """Return a cached `Settings` instance."""
    return Settings()
