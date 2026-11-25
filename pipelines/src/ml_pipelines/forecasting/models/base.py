"""The ``ForecastBackend`` protocol and helpers that build the standard long frame.

Adapters wrap one forecasting library each (not one model each). They fit every series in one
vectorized call and return the standard frame:

    unique_id, ds, cutoff, model, y, yhat, <quantile columns>, <interval columns>

``cutoff`` and ``y`` are null for forecasts. Quantile/interval columns come from
``OutputConfig`` (see :mod:`ml_pipelines.forecasting.columns`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from ml_pipelines.forecasting.columns import (
    CUTOFF,
    DS,
    FAILURE_COLUMNS,
    ID,
    MODEL,
    STANDARD_KEYS,
    YHAT,
    Y,
    hi_col,
    level_for_quantile,
    lo_col,
    quantile_col,
    required_levels,
    standard_columns,
)
from ml_pipelines.forecasting.config import ModelSpec, OutputConfig, RunConfig

FITTED_COLUMNS = [ID, DS, CUTOFF, MODEL, Y, YHAT]


@runtime_checkable
class ForecastBackend(Protocol):
    """One adapter per forecasting library."""

    name: ClassVar[str]

    def __init__(self, models: Sequence[ModelSpec], run: RunConfig, n_jobs: int = -1) -> None: ...

    def cross_validate(
        self,
        df: pd.DataFrame,
        h: int,
        n_windows: int,
        X: pd.DataFrame | None = None,
        *,
        step_size: int | None = None,
        fitted: bool = False,
    ) -> pd.DataFrame:
        """Rolling-origin backtest. ``X`` holds known features over the same timestamps as
        ``df``; pass ``None`` for univariate runs."""
        ...

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        X_future: pd.DataFrame | None = None,
        *,
        fitted: bool = False,
    ) -> pd.DataFrame:
        """Fit on all of ``df`` and forecast ``h`` steps. ``X_future`` must cover the horizon
        when features are used."""
        ...

    def fitted_values(self) -> pd.DataFrame:
        """In-sample predictions (``FITTED_COLUMNS``) from the last call with ``fitted=True``."""
        ...

    @property
    def failures(self) -> pd.DataFrame:
        """Series × model failures from the last call (``FAILURE_COLUMNS``)."""
        ...


def merge_exog(df: pd.DataFrame, X: pd.DataFrame | None) -> pd.DataFrame:
    """Attach exogenous columns to the target frame (no-op when ``X`` is ``None``)."""
    base = df[[ID, DS, Y]]
    if X is None:
        return base
    merged = base.merge(X, on=[ID, DS], how="left", validate="one_to_one")
    feature_cols = [c for c in X.columns if c not in (ID, DS)]
    if merged[feature_cols].isna().any().any():
        raise ValueError("exogenous features have missing values over the training history")
    return merged


def wide_to_standard(
    wide: pd.DataFrame,
    model_names: Sequence[str],
    output: OutputConfig,
    *,
    sep: str = "-",
) -> pd.DataFrame:
    """Convert a Nixtla-style wide frame (``model``, ``model-lo-80`` …) to the standard frame.

    Missing ``cutoff``/``y`` columns (forecasts) are added as nulls. Quantiles are derived from
    interval bounds; outputs are made monotone and optionally clipped at zero.
    """
    levels = required_levels(output)
    base = wide[[c for c in (ID, DS, CUTOFF, Y) if c in wide.columns]]
    parts = []
    for name in model_names:  # loop over models (a handful), never over series
        part = base.copy()
        part[MODEL] = name
        part[YHAT] = wide[name].to_numpy(dtype=float)
        for lv in levels:
            part[lo_col(lv)] = wide[f"{name}{sep}lo{sep}{lv:g}"].to_numpy(dtype=float)
            part[hi_col(lv)] = wide[f"{name}{sep}hi{sep}{lv:g}"].to_numpy(dtype=float)
        parts.append(part)
    long = pd.concat(parts, ignore_index=True)
    if CUTOFF not in long:
        long[CUTOFF] = pd.Series(pd.NaT, index=long.index, dtype="datetime64[ns]")
    if Y not in long:
        long[Y] = np.nan
    return finalize_standard(long, output)


def finalize_standard(long: pd.DataFrame, output: OutputConfig) -> pd.DataFrame:
    """Enforce ordering of bounds, derive quantiles, clip, and select contract columns."""
    levels = required_levels(output)
    ordered = [lo_col(lv) for lv in reversed(levels)] + [YHAT] + [hi_col(lv) for lv in levels]
    values = long[ordered].to_numpy(dtype=float)
    if output.clip_negative:
        values = np.clip(values, 0, None)
    # Sort only rows that are fully finite; NaN rows are flagged as failures upstream.
    finite = np.isfinite(values).all(axis=1)
    values[finite] = np.sort(values[finite], axis=1)
    long[ordered] = values

    for q in output.quantiles:
        mapped = level_for_quantile(q)
        if mapped is None:
            long[quantile_col(q)] = long[YHAT]
        else:
            side, lv = mapped
            long[quantile_col(q)] = long[lo_col(lv) if side == "lo" else hi_col(lv)]

    long[ID] = long[ID].astype(str)
    long[DS] = pd.to_datetime(long[DS]).astype("datetime64[ns]")
    long[CUTOFF] = pd.to_datetime(long[CUTOFF]).astype("datetime64[ns]")
    long[Y] = long[Y].astype(float)
    cols = standard_columns(output)
    return long[cols].sort_values([ID, MODEL, CUTOFF, DS], ignore_index=True)


def split_invalid(frame: pd.DataFrame, stage: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop rows whose point forecast is not finite and record them as failures."""
    bad = ~np.isfinite(frame[YHAT].to_numpy(dtype=float))
    if not bad.any():
        return frame, pd.DataFrame(columns=FAILURE_COLUMNS)
    failed = (
        frame.loc[bad, [ID, MODEL]]
        .drop_duplicates()
        .assign(stage=stage, error="non-finite forecast")
    )
    # Drop every row of a failed series × model so downstream frames stay rectangular.
    key = frame[ID] + "\x1f" + frame[MODEL]
    failed_keys = set(failed[ID] + "\x1f" + failed[MODEL])
    return frame[~key.isin(failed_keys)].reset_index(drop=True), failed[FAILURE_COLUMNS]


def empty_standard(output: OutputConfig) -> pd.DataFrame:
    cols = standard_columns(output)
    frame = pd.DataFrame({c: pd.Series(dtype=float) for c in cols})
    frame[ID] = frame[ID].astype(str)
    frame[MODEL] = frame[MODEL].astype(str)
    frame[DS] = frame[DS].astype("datetime64[ns]")
    frame[CUTOFF] = frame[CUTOFF].astype("datetime64[ns]")
    return frame


def empty_fitted() -> pd.DataFrame:
    """A typed, empty ``FITTED_COLUMNS`` frame (runs without in-sample values)."""
    return pd.DataFrame(
        {
            ID: pd.Series(dtype=str),
            DS: pd.Series(dtype="datetime64[ns]"),
            CUTOFF: pd.Series(dtype="datetime64[ns]"),
            MODEL: pd.Series(dtype=str),
            Y: pd.Series(dtype=float),
            YHAT: pd.Series(dtype=float),
        }
    )


__all__ = [
    "FITTED_COLUMNS",
    "STANDARD_KEYS",
    "ForecastBackend",
    "empty_fitted",
    "empty_standard",
    "finalize_standard",
    "merge_exog",
    "split_invalid",
    "wide_to_standard",
]
