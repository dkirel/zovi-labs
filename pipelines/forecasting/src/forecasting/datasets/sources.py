"""Built-in dataset sources: synthetic, m5, and a favorita stub."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from forecasting.config import RunConfig
from forecasting.datasets.base import SourceData, register_source
from forecasting.datasets.m5 import M5Config, load_m5
from forecasting.datasets.synthetic import SyntheticConfig, generate_synthetic


@register_source("synthetic")
def synthetic_source(params: dict[str, Any], run: RunConfig, raw_dir: Path) -> SourceData:
    return generate_synthetic(
        SyntheticConfig(**params),
        freq=run.source_frequency.freq,
        season_length=run.source_frequency.season_length,
        horizon=run.source_frequency.horizon,
    )


@register_source("m5")
def m5_source(params: dict[str, Any], run: RunConfig, raw_dir: Path) -> SourceData:
    return load_m5(M5Config(**params), raw_dir / "m5", horizon=run.source_frequency.horizon)


@register_source("favorita")
def favorita_source(params: dict[str, Any], run: RunConfig, raw_dir: Path) -> SourceData:
    raise NotImplementedError(
        "Favorita is a stubbed catalog entry. To wire it up: add a loader that returns "
        "SourceData (target, features covering the horizon, series_meta) and register it here "
        "with @register_source('favorita'). See README > Plugging in a real dataset."
    )
