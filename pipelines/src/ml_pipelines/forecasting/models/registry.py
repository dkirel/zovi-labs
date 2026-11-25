"""Backend registry, model instantiation and ``auto`` parameter resolution.

``parameters_models.yml`` names a ``backend`` per model. Models are grouped by backend so each
library runs once per pipeline stage. Any param set to ``auto`` is resolved here, at runtime, from
the active frequency config (never through Kedro interpolation).
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

from ml_pipelines.forecasting.config import FrequencyConfig, ModelSpec, RunConfig
from ml_pipelines.forecasting.models.base import ForecastBackend

AUTO = "auto"

#: Params that may be set to ``auto``, and how each is derived from the active frequency.
AUTO_RESOLVERS: dict[str, Callable[[FrequencyConfig], Any]] = {
    "season_length": lambda f: f.season_length,
    "seasonality": lambda f: f.season_length,
    "season_lengths": lambda f: [f.season_length],
    "h": lambda f: f.horizon,
}

_BACKENDS: dict[str, type[ForecastBackend]] = {}


def register_backend(cls: type[ForecastBackend]) -> type[ForecastBackend]:
    """Class decorator: make an adapter available under ``cls.name``."""
    _BACKENDS[cls.name] = cls
    return cls


def available_backends() -> dict[str, type[ForecastBackend]]:
    _load_builtin_backends()
    return dict(_BACKENDS)


def _load_builtin_backends() -> None:
    # Imported lazily so that importing the registry does not pull in every library.
    from ml_pipelines.forecasting.models import mlforecast_backend, statsforecast_backend  # noqa: F401


def resolve_params(spec: ModelSpec, frequency: FrequencyConfig) -> dict[str, Any]:
    """Return ``spec.params`` with every ``auto`` value resolved for ``frequency``."""
    resolved: dict[str, Any] = {}
    for key, value in spec.params.items():
        if isinstance(value, str) and value == AUTO:
            if key not in AUTO_RESOLVERS:
                raise ValueError(
                    f"model {spec.name!r}: param {key!r} is set to 'auto' but has no resolver; "
                    f"resolvable params: {sorted(AUTO_RESOLVERS)}"
                )
            resolved[key] = AUTO_RESOLVERS[key](frequency)
        else:
            resolved[key] = value
    return resolved


def import_object(path: str) -> Any:
    """Import ``package.module.Name``."""
    module, _, attr = path.rpartition(".")
    if not module:
        raise ValueError(f"expected a dotted import path, got {path!r}")
    return getattr(importlib.import_module(module), attr)


def group_by_backend(specs: list[ModelSpec]) -> dict[str, list[ModelSpec]]:
    """Group model specs by backend, preserving config order."""
    groups: dict[str, list[ModelSpec]] = {}
    for spec in specs:
        groups.setdefault(spec.backend, []).append(spec)
    return groups


def build_backends(run: RunConfig) -> list[ForecastBackend]:
    """One backend instance per library, holding all of that library's active models."""
    backends = available_backends()
    specs = run.active_models
    if not specs:
        raise ValueError(f"no models are enabled for frequency {run.frequency.name!r}")
    out: list[ForecastBackend] = []
    for backend_name, group in group_by_backend(specs).items():
        if backend_name not in backends:
            raise ValueError(
                f"unknown backend {backend_name!r} for models {[s.name for s in group]}; "
                f"registered: {sorted(backends)}"
            )
        for spec in group:  # fail fast on unresolvable params
            resolve_params(spec, run.frequency)
        out.append(backends[backend_name](group, run, n_jobs=run.n_jobs))
    return out
