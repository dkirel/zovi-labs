"""Application settings: secrets from `.env`, everything else from a Kedro-style conf folder."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, ClassVar

import yaml
from pydantic import SecretStr, field_validator
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    InitSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    SettingsError,
)


@dataclass(frozen=True)
class ConfigKey:
    """Marks a setting that is not a secret. Its place in the files is `section.name`."""

    path: str


class Settings(BaseSettings):
    """Settings shared by every project.

    Environment variables come first. Then secrets come from `.env`, and fields with a `ConfigKey`
    from the `settings*.yaml` files in `conf_dir`: `local/` (git-ignored) wins over `base/`. Keep
    `.env.example` and `base/` in sync with these fields.

    All are read from the project root: the closest folder, from the current one upwards, that has
    `conf_dir`. Relative paths in settings start there too. So a command does the same in any
    subfolder.
    """

    conf_dir: ClassVar[Path] = Path("agents/conf")
    # Whether to stop without a conf folder. Otherwise defaults apply, and `.env` is read from the
    # current folder.
    conf_required: ClassVar[bool] = False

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
        "https://us.cloud.langfuse.com"
    )
    mlflow_tracking_uri: Annotated[str, ConfigKey("observability.mlflow_tracking_uri")] = (
        "http://localhost:5000"
    )
    log_level: Annotated[str, ConfigKey("observability.log_level")] = "INFO"

    @field_validator("*", mode="after")
    @classmethod
    def paths_start_at_the_root(cls, value: Any) -> Any:
        return cls.root() / value if isinstance(value, Path) else value

    @classmethod
    def root(cls) -> Path:
        """The project root. See the class's docstring."""
        here = Path.cwd()
        for folder in (here, *here.parents):
            if (folder / cls.conf_dir / "base").is_dir():
                return folder
        if cls.conf_required:
            raise SettingsError(
                f"no {cls.conf_dir / 'base'} in {here} or above it; "
                "run this from inside the project"
            )
        return here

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
        root = cls.root()
        if isinstance(dotenv_settings, DotEnvSettingsSource):
            if dotenv_settings.env_file == cls.model_config.get("env_file"):
                dotenv_settings = DotEnvSettingsSource(settings_cls, env_file=root / ".env")
            _refuse_config_in_dotenv(keys, dotenv_settings, cls.conf_dir)
        config = InitSettingsSource(settings_cls, _read_conf(keys, root / cls.conf_dir))
        return init_settings, env_settings, dotenv_settings, config, file_secret_settings


def config_keys(settings_cls: type[BaseSettings]) -> dict[str, str]:
    """The settings that are not secrets: each place in the files, and its environment variable."""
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


def _refuse_config_in_dotenv(
    keys: dict[str, str], dotenv: DotEnvSettingsSource, conf_dir: Path
) -> None:
    """Otherwise a line left in `.env` would silently win over the conf folder, or be ignored."""
    moved = [
        f"{variable.upper()} (now {path})"
        for path, variable in keys.items()
        if variable.lower() in dotenv.env_vars
    ]
    if moved:
        raise SettingsError(
            f".env is for secrets only; move these to a settings.yaml in {conf_dir / 'local'}, or "
            f"in {conf_dir / 'base'} to change them for everyone: {', '.join(moved)}"
        )


def _read_conf(keys: dict[str, str], conf_dir: Path) -> dict[str, Any]:
    """Read `base` and then `local`, by environment variable name. Null means the default.

    A mistake is an error, so that a mistyped name does not silently leave a default in place.
    """
    base_dir, local_dir = conf_dir / "base", conf_dir / "local"
    base, local = _read_settings_files(base_dir), _read_settings_files(local_dir)
    # Other projects' sections are not known here. So this project's have to be in `base`, and
    # `local` can only use sections that `base` has.
    sections = {path.split(".")[0] for path in keys}
    if base is not None and (missing := sorted(sections - base.keys())):
        raise SettingsError(f"missing sections in {base_dir}: {', '.join(missing)}")
    if base is not None:
        _refuse_misplaced_files(base_dir, local_dir)
    base, local = base or {}, local or {}
    if other := sorted(map(str, local.keys() - base.keys() - sections)):
        raise SettingsError(f"unknown sections in {local_dir}: {', '.join(other)}")
    return _known_values(base, keys, base_dir) | _known_values(local, keys, local_dir)


def _refuse_misplaced_files(base_dir: Path, local_dir: Path) -> None:
    """A mistyped file or folder name in `local` would be ignored, and git would not show it.

    A file in `local/` or `local/<project>/` changes the same file in `base`. Deeper folders hold
    collections, such as campaigns, so a file there can be new but its folder cannot.
    """
    misplaced = []
    for file in sorted(local_dir.rglob("*")):
        path = file.relative_to(local_dir)
        if file.is_dir() or any(part.startswith(".") for part in path.parts):
            continue
        if not (base_dir / (path if len(path.parts) <= 2 else path.parent)).exists():
            misplaced.append(str(path))
    if misplaced:
        raise SettingsError(
            f"files in {local_dir} that match nothing in {base_dir}: {', '.join(misplaced)}"
        )


def _read_settings_files(folder: Path) -> dict[str, Any] | None:
    """Join the `settings*` files in a folder and its subfolders, or None if there are none."""
    files = [file for file in folder.rglob("settings*") if file.suffix in (".yaml", ".yml")]
    if not files:
        return None
    joined: dict[str, Any] = {}
    for file in sorted(files):
        try:
            config = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as error:
            raise SettingsError(f"invalid YAML in {file}: {error}") from error
        if not isinstance(config, dict):
            raise SettingsError(f"{file} must contain a YAML mapping")
        if repeated := sorted(map(str, config.keys() & joined.keys())):
            raise SettingsError(f"{file} repeats sections of another file: {', '.join(repeated)}")
        joined |= config
    return joined


def _known_values(config: dict[str, Any], keys: dict[str, str], folder: Path) -> dict[str, Any]:
    """The values in the sections that `keys` covers, by environment variable name."""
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
        raise SettingsError(f"unknown settings in {folder}: {', '.join(unknown)}")
    return {keys[path]: value for path, value in values.items() if value is not None}


@lru_cache
def get_settings() -> Settings:
    """Return a cached `Settings` instance."""
    return Settings()
