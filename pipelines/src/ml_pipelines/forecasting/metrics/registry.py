"""Metric registry.

Metrics consume only the standard backtest frame (``unique_id, ds, cutoff, model, y, yhat`` +
quantile/interval columns), never a forecasting library. Every metric is vectorized over
``(unique_id, model, cutoff)`` groups via a composite integer key, using ``utilsforecast.losses``
where it fits.

Adding a metric: write ``fn(df, ctx) -> DataFrame`` indexed by ``KEY`` with one or more value
columns, decorate it with ``@register_metric(...)``, and list it in ``parameters_metrics.yml``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from utilsforecast import losses

from ml_pipelines.forecasting.columns import (
    CUTOFF,
    DS,
    ID,
    MODEL,
    YHAT,
    Y,
    hi_col,
    lo_col,
    quantile_col,
)
from ml_pipelines.forecasting.config import OutputConfig

KEY = "_key"
GROUP = [ID, MODEL, CUTOFF]
Direction = Literal["min", "abs_min", "info"]


@dataclass(frozen=True)
class MetricContext:
    output: OutputConfig
    #: in-sample seasonal-naive MAE per (unique_id, cutoff), for scaled metrics
    scale: pd.Series | None = None


@dataclass(frozen=True)
class Metric:
    name: str
    fn: Callable[[pd.DataFrame, MetricContext], pd.DataFrame]
    #: how to rank models: "min" (lower is better), "abs_min" (closer to 0), "info" (not rankable)
    direction: Direction
    description: str


METRICS: dict[str, Metric] = {}


def register_metric(
    name: str, direction: Direction, description: str
) -> Callable[[Callable[[pd.DataFrame, MetricContext], pd.DataFrame]], Metric]:
    def wrap(fn: Callable[[pd.DataFrame, MetricContext], pd.DataFrame]) -> Metric:
        metric = Metric(name=name, fn=fn, direction=direction, description=description)
        METRICS[name] = metric
        return metric

    return wrap


def get_metric(name: str) -> Metric:
    if name not in METRICS:
        raise ValueError(f"unknown metric {name!r}; registered: {sorted(METRICS)}")
    return METRICS[name]


# ----------------------------------------------------------------------------- helpers
def _ufl(fn: Callable[..., pd.DataFrame], df: pd.DataFrame, **kwargs: object) -> pd.Series:
    """Run a ``utilsforecast.losses`` function per composite key."""
    res = fn(df, id_col=KEY, cutoff_col="_nocut", **kwargs)
    return res.set_index(KEY)[YHAT if YHAT in res.columns else res.columns[-1]]


def _with_nocut(df: pd.DataFrame) -> pd.DataFrame:
    # The composite key already encodes the cutoff; give utilsforecast a constant cutoff column.
    return df.assign(_nocut=0)


# ----------------------------------------------------------------------------- metrics
@register_metric("mae", "min", "mean absolute error")
def _mae(df: pd.DataFrame, ctx: MetricContext) -> pd.DataFrame:
    return _ufl(losses.mae, _with_nocut(df), models=[YHAT]).to_frame("mae")


@register_metric("rmse", "min", "root mean squared error")
def _rmse(df: pd.DataFrame, ctx: MetricContext) -> pd.DataFrame:
    return _ufl(losses.rmse, _with_nocut(df), models=[YHAT]).to_frame("rmse")


@register_metric("smape", "min", "symmetric MAPE, 0-1 scale (utilsforecast definition)")
def _smape(df: pd.DataFrame, ctx: MetricContext) -> pd.DataFrame:
    return _ufl(losses.smape, _with_nocut(df), models=[YHAT]).to_frame("smape")


@register_metric("wape", "min", "sum |error| / sum |actual|")
def _wape(df: pd.DataFrame, ctx: MetricContext) -> pd.DataFrame:
    g = df.assign(_ae=(df[Y] - df[YHAT]).abs(), _ay=df[Y].abs()).groupby(KEY)
    num, den = g["_ae"].sum(), g["_ay"].sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        wape = np.where(den > 0, num / den, np.where(num > 0, np.inf, np.nan))
    return pd.DataFrame({"wape": wape}, index=num.index)


@register_metric("mase", "min", "MAE / in-sample seasonal-naive MAE up to the cutoff")
def _mase(df: pd.DataFrame, ctx: MetricContext) -> pd.DataFrame:
    if ctx.scale is None:
        raise ValueError("mase needs the in-sample scale; pass history to compute_metrics")
    mae = _mae.fn(df, ctx)["mae"]
    keys = df.drop_duplicates(KEY).set_index(KEY)[[ID, CUTOFF]]
    scale = keys.join(ctx.scale.rename("_scale"), on=[ID, CUTOFF])["_scale"]
    with np.errstate(divide="ignore", invalid="ignore"):
        mase = mae / scale.reindex(mae.index)
    return mase.replace(-np.inf, np.inf).to_frame("mase")


@register_metric("bias", "abs_min", "mean(yhat - y); positive = over-forecast")
def _bias(df: pd.DataFrame, ctx: MetricContext) -> pd.DataFrame:
    return (df[YHAT] - df[Y]).groupby(df[KEY]).mean().to_frame("bias")


@register_metric("coverage", "info", "share of actuals inside each interval (coverage_<level>)")
def _coverage(df: pd.DataFrame, ctx: MetricContext) -> pd.DataFrame:
    out = {}
    for lv in ctx.output.interval_levels:
        inside = (df[Y] >= df[lo_col(lv)]) & (df[Y] <= df[hi_col(lv)])
        out[f"coverage_{lv:g}"] = inside.astype(float).groupby(df[KEY]).mean()
    return pd.DataFrame(out)


@register_metric("pinball", "min", "pinball loss averaged over configured quantiles")
def _pinball(df: pd.DataFrame, ctx: MetricContext) -> pd.DataFrame:
    if not ctx.output.quantiles:
        return pd.DataFrame({"pinball": np.nan}, index=df[KEY].unique())
    base = _with_nocut(df)
    per_q = [
        _ufl(losses.quantile_loss, base, models={YHAT: quantile_col(q)}, q=q)
        for q in ctx.output.quantiles
    ]
    return pd.concat(per_q, axis=1).mean(axis=1).to_frame("pinball")


# ----------------------------------------------------------------------------- API
def seasonal_naive_scale(
    history: pd.DataFrame, cutoffs: pd.DataFrame, season_length: int
) -> pd.Series:
    """In-sample seasonal-naive MAE per ``(unique_id, cutoff)`` using history up to the cutoff.

    Vectorized via per-series cumulative sums of ``|y_t - y_{t-m}|``.
    """
    h = history[[ID, DS, Y]].sort_values([ID, DS])
    diff = (h[Y] - h.groupby(ID)[Y].shift(season_length)).abs()
    h = h.assign(_d=diff.fillna(0.0), _n=diff.notna().astype(float))
    h["_cs"] = h.groupby(ID)["_d"].cumsum()
    h["_cn"] = h.groupby(ID)["_n"].cumsum()
    c = cutoffs[[ID, CUTOFF]].drop_duplicates()
    merged = c.merge(h[[ID, DS, "_cs", "_cn"]], left_on=[ID, CUTOFF], right_on=[ID, DS], how="left")
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = merged["_cs"] / merged["_cn"]
    return pd.Series(scale.to_numpy(), index=pd.MultiIndex.from_frame(merged[[ID, CUTOFF]]))


def compute_metric_table(
    backtest: pd.DataFrame,
    metric_names: list[str],
    ctx: MetricContext,
) -> pd.DataFrame:
    """One row per ``(unique_id, model, cutoff)`` with every requested metric column."""
    keys = backtest[GROUP].drop_duplicates().reset_index(drop=True)
    keys[KEY] = np.arange(len(keys))
    df = backtest.merge(keys, on=GROUP, how="left")
    tables = [get_metric(name).fn(df, ctx) for name in metric_names]
    values = pd.concat(tables, axis=1)
    values.index.name = KEY
    return keys.merge(values, left_on=KEY, right_index=True, how="left").drop(columns=KEY)
