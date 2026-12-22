"""Built-in dataset sources: synthetic, m5, tourism, and a favorita stub.

Features must cover the forecast horizon in *source* periods (``RunConfig.source_future_periods``),
so a daily source still covers a monthly horizon after resampling.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ml_pipelines.forecasting.config import RunConfig
from ml_pipelines.forecasting.datasets.base import SourceData, register_source
from ml_pipelines.forecasting.datasets.food_demand import FoodDemandConfig, load_food_demand
from ml_pipelines.forecasting.datasets.m5 import M5Config, load_m5
from ml_pipelines.forecasting.datasets.synthetic import SyntheticConfig, generate_synthetic
from ml_pipelines.forecasting.datasets.tourism import TourismConfig, load_tourism


@register_source("synthetic")
def synthetic_source(params: dict[str, Any], run: RunConfig, raw_dir: Path) -> SourceData:
    return generate_synthetic(
        SyntheticConfig(**params),
        freq=run.source_frequency.freq,
        season_length=run.source_frequency.season_length,
        horizon=run.source_future_periods,
    )


@register_source("m5")
def m5_source(params: dict[str, Any], run: RunConfig, raw_dir: Path) -> SourceData:
    return load_m5(M5Config(**params), raw_dir / "m5", horizon=run.source_future_periods)


@register_source("tourism")
def tourism_source(params: dict[str, Any], run: RunConfig, raw_dir: Path) -> SourceData:
    return load_tourism(TourismConfig(**params), raw_dir / "tourism")


@register_source("food_demand")
def food_demand_source(params: dict[str, Any], run: RunConfig, raw_dir: Path) -> SourceData:
    return load_food_demand(FoodDemandConfig(**params), raw_dir, horizon=run.source_future_periods)


@register_source("favorita")
def favorita_source(params: dict[str, Any], run: RunConfig, raw_dir: Path) -> SourceData:
    raise NotImplementedError(
        "Favorita is a stubbed catalog entry. To wire it up: add a loader that returns "
        "SourceData (target, features covering the horizon, series_meta) and register it here "
        "with @register_source('favorita'). See README > Plugging in a real dataset."
    )
