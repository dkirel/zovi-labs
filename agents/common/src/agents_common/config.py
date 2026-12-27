"""Typed YAML files from an agent's folder in `agents/conf/`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import Field

from agents_common.schemas import StrictModel


class ConfigFile(StrictModel):
    """One YAML file."""

    version: int = Field(ge=1)


ConfigFileT = TypeVar("ConfigFileT", bound=ConfigFile)


@dataclass(frozen=True)
class ConfigFolder:
    """An agent's committed config, and the personal files that add to it or change its values."""

    base: Path
    local: Path | None = None

    def load(self, model: type[ConfigFileT], name: str) -> ConfigFileT:
        """Read and validate `<name>.yaml`, such as `models/anthropic`."""
        file = self.base / f"{name}.yaml"
        local = self.local / f"{name}.yaml" if self.local else None
        if local is None or not local.is_file():
            return model.model_validate(_read_yaml(file))
        base = _read_yaml(file) if file.is_file() else {}
        return model.model_validate(_merge(base, _read_yaml(local)))


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as file:
            value = yaml.safe_load(file)
    except FileNotFoundError as error:
        raise ValueError(f"missing config file: {path}") from error
    except yaml.YAMLError as error:
        raise ValueError(f"invalid YAML in {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"configuration file must contain a YAML mapping: {path}")
    return value


def _merge(base: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    """Change only the values given, in nested mappings too. A list is replaced as a whole."""
    merged = base | changes
    for key in base.keys() & changes.keys():
        if isinstance(base[key], dict) and isinstance(changes[key], dict):
            merged[key] = _merge(base[key], changes[key])
    return merged
