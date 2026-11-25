"""Dataset source registry.

A source turns a dataset name into three frames:

- ``target``: ``unique_id, ds, y`` (history only)
- ``features``: ``unique_id, ds`` + feature columns, covering history and the forecast horizon
  (only ``unique_id, ds`` when the dataset has no features)
- ``series_meta``: ``unique_id`` + hierarchy columns (one row per bottom-level series)

Bottom-level ids are the hierarchy values joined with ``/`` (e.g. ``CA/CA_1/FOODS_1/FOODS_1_001``),
matching the ids ``hierarchicalforecast.aggregate`` builds for the bottom level.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ml_pipelines.forecasting.config import RunConfig


@dataclass(frozen=True)
class SourceData:
    target: pd.DataFrame
    features: pd.DataFrame
    series_meta: pd.DataFrame


# loader(dataset_params, run_config, raw_dir) -> SourceData
SourceLoader = Callable[[dict[str, Any], RunConfig, Path], SourceData]

_SOURCES: dict[str, SourceLoader] = {}


def register_source(name: str) -> Callable[[SourceLoader], SourceLoader]:
    def wrap(fn: SourceLoader) -> SourceLoader:
        _SOURCES[name] = fn
        return fn

    return wrap


def get_source(name: str) -> SourceLoader:
    from ml_pipelines.forecasting.datasets import sources  # noqa: F401  (registers built-in sources)

    if name not in _SOURCES:
        raise ValueError(f"unknown dataset {name!r}; registered: {sorted(_SOURCES)}")
    return _SOURCES[name]
