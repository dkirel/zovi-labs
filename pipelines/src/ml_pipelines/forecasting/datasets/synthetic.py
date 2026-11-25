"""Synthetic hierarchical demand generator (used by tests and ``dataset=synthetic`` runs).

Fully vectorized over a (series × periods) grid: trend, multiple seasonalities, noise,
optional intermittency, optional leading zeros (pre-launch) and an optional known-future
``promo`` feature with a multiplicative lift. Values are Poisson counts, like retail demand.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from ml_pipelines.forecasting.datasets.base import SourceData

HIERARCHY_COLUMNS = ["state_id", "store_id", "dept_id", "item_id"]


class Seasonality(BaseModel):
    model_config = ConfigDict(extra="forbid")
    period: float | Literal["auto"] = "auto"
    amplitude: float = Field(default=0.3, ge=0)


class SyntheticConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_states: int = Field(default=2, ge=1)
    stores_per_state: int = Field(default=2, ge=1)
    n_depts: int = Field(default=2, ge=1)
    items_per_dept: int = Field(default=3, ge=1)
    n_periods: int = Field(default=400, ge=1)
    start: str = "2023-01-01"
    base_level: tuple[float, float] = (5.0, 40.0)
    trend: float = Field(default=0.3, description="max abs total drift over the series, relative")
    seasonalities: list[Seasonality] = Field(default_factory=lambda: [Seasonality()])
    noise: float = Field(default=0.1, ge=0)
    intermittent_share: float = Field(default=0.2, ge=0, le=1)
    intermittent_occurrence: float = Field(default=0.3, gt=0, le=1)
    leading_zeros_share: float = Field(default=0.2, ge=0, le=1)
    leading_zeros_max: int = Field(default=60, ge=0)
    with_promo: bool = True
    promo_probability: float = Field(default=0.1, ge=0, le=1)
    promo_lift: float = Field(default=0.6, ge=0)
    missing_rate: float = Field(default=0.0, ge=0, lt=1)
    seed: int = 42


def generate_synthetic(
    cfg: SyntheticConfig | dict[str, Any],
    *,
    freq: str,
    season_length: int,
    horizon: int,
) -> SourceData:
    """Generate target history plus features covering history and ``horizon`` future periods."""
    cfg = cfg if isinstance(cfg, SyntheticConfig) else SyntheticConfig(**cfg)
    rng = np.random.default_rng(cfg.seed)

    meta = _hierarchy(cfg)
    n, t_hist = len(meta), cfg.n_periods
    t_all = t_hist + horizon
    ds = pd.date_range(cfg.start, periods=t_all, freq=freq)
    t = np.arange(t_all)[None, :]

    level = rng.uniform(*cfg.base_level, size=(n, 1))
    slope = rng.uniform(-cfg.trend, cfg.trend, size=(n, 1)) / max(t_hist, 1)
    signal = level * (1 + slope * t)
    for s in cfg.seasonalities:
        period = season_length if s.period == "auto" else float(s.period)
        phase = rng.uniform(0, 2 * np.pi, size=(n, 1))
        amp = s.amplitude * rng.uniform(0.5, 1.0, size=(n, 1))
        signal = signal * (1 + amp * np.sin(2 * np.pi * t / period + phase))
    signal = signal * np.exp(rng.normal(0, cfg.noise, size=(n, t_all)))

    promo = np.zeros((n, t_all))
    if cfg.with_promo:
        promo = (rng.random((n, t_all)) < cfg.promo_probability).astype(float)
        signal = signal * (1 + cfg.promo_lift * promo)

    y = rng.poisson(np.clip(signal, 0, None)).astype(float)

    intermittent = rng.random(n) < cfg.intermittent_share
    occurs = rng.random((n, t_all)) < cfg.intermittent_occurrence
    y = np.where(intermittent[:, None] & ~occurs, 0.0, y)

    launch = np.where(
        rng.random(n) < cfg.leading_zeros_share,
        rng.integers(1, cfg.leading_zeros_max + 1, size=n) if cfg.leading_zeros_max else 0,
        0,
    )
    y = np.where(t < launch[:, None], 0.0, y)
    # Make sure each series has at least one non-zero value after launch.
    first_after = np.minimum(launch, t_hist - 1)
    y[np.arange(n), first_after] = np.maximum(y[np.arange(n), first_after], 1.0)

    ids = meta["unique_id"].to_numpy()
    long = pd.DataFrame(
        {
            "unique_id": np.repeat(ids, t_all),
            "ds": np.tile(ds.to_numpy(), n),
            "y": y.ravel(),
            "promo": promo.ravel(),
        }
    )
    hist_mask = np.tile(np.arange(t_all) < t_hist, n)
    target = long.loc[hist_mask, ["unique_id", "ds", "y"]]
    if cfg.missing_rate > 0:
        target = target[rng.random(len(target)) >= cfg.missing_rate]
    features = long[["unique_id", "ds", "promo"]] if cfg.with_promo else long[["unique_id", "ds"]]
    return SourceData(
        target=target.reset_index(drop=True),
        features=features.reset_index(drop=True),
        series_meta=meta,
    )


def _hierarchy(cfg: SyntheticConfig) -> pd.DataFrame:
    states = [f"S{i + 1}" for i in range(cfg.n_states)]
    idx = pd.MultiIndex.from_product(
        [
            states,
            range(cfg.stores_per_state),
            range(cfg.n_depts),
            range(cfg.items_per_dept),
        ],
        names=["state_id", "store", "dept", "item"],
    ).to_frame(index=False)
    meta = pd.DataFrame(
        {
            "state_id": idx["state_id"],
            "store_id": idx["state_id"] + "_" + (idx["store"] + 1).astype(str),
            "dept_id": "D" + (idx["dept"] + 1).astype(str),
        }
    )
    meta["item_id"] = meta["dept_id"] + "_" + (idx["item"] + 1).astype(str).str.zfill(3)
    meta.insert(0, "unique_id", meta[HIERARCHY_COLUMNS].agg("/".join, axis=1))
    return meta
