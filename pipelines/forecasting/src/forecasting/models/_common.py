"""Bookkeeping shared by adapters: interval levels, exog handling, result assembly."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from forecasting.columns import CUTOFF, DS, ID, MODEL, YHAT, Y, empty_failures, required_levels
from forecasting.config import ModelSpec, RunConfig
from forecasting.models.base import FITTED_COLUMNS, empty_standard, split_invalid
from forecasting.models.failures import IsolatedResult


def as_pandas(frame: Any) -> pd.DataFrame:
    """Nixtla libraries type their outputs as a pandas/polars union; we always pass pandas."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"expected a pandas DataFrame from the library, got {type(frame)}")
    return frame


def lib_levels(levels: list[float]) -> list[Any]:
    """Integral levels as ints so library column names read ``-lo-80`` (not ``-lo-80.0``)."""
    return [int(lv) if float(lv).is_integer() else lv for lv in levels]


def fitted_to_standard(wide: pd.DataFrame, model_names: Sequence[str]) -> pd.DataFrame:
    """Nixtla wide fitted values -> long ``FITTED_COLUMNS`` frame."""
    keys = [c for c in (ID, DS, CUTOFF, Y) if c in wide.columns]
    long = wide[keys + list(model_names)].melt(
        id_vars=keys, value_vars=list(model_names), var_name=MODEL, value_name=YHAT
    )
    if CUTOFF not in long:
        long[CUTOFF] = pd.Series(pd.NaT, index=long.index, dtype="datetime64[ns]")
    long[ID] = long[ID].astype(str)
    return long[FITTED_COLUMNS].reset_index(drop=True)


def history_exog(df: pd.DataFrame, X_future: pd.DataFrame | None) -> pd.DataFrame | None:
    """For ``forecast``, history values of the exog columns travel inside ``df`` itself."""
    if X_future is None:
        return None
    exog_cols = [c for c in X_future.columns if c not in (ID, DS)]
    missing = [c for c in exog_cols if c not in df.columns]
    if missing:
        raise ValueError(f"history is missing exogenous columns {missing} present in X_future")
    return df[[ID, DS, *exog_cols]]


def subset(frame: pd.DataFrame | None, ids: Sequence[str] | None) -> pd.DataFrame | None:
    if frame is None or ids is None:
        return frame
    return frame[frame[ID].isin(ids)]


class BackendBase:
    """State and result handling common to every adapter."""

    def __init__(self, models: Sequence[ModelSpec], run: RunConfig, n_jobs: int = -1) -> None:
        self.specs = list(models)
        self.run = run
        self.n_jobs = n_jobs
        self._fitted = pd.DataFrame(columns=FITTED_COLUMNS)
        self._failures = empty_failures()

    def _levels(self) -> list[Any] | None:
        levels = required_levels(self.run.output)
        return lib_levels(levels) if levels else None

    def _finish(self, result: IsolatedResult, stage: str, fitted: bool) -> pd.DataFrame:
        preds = (
            pd.concat(result.predictions, ignore_index=True)
            if result.predictions
            else empty_standard(self.run.output)
        )
        preds, invalid = split_invalid(preds, stage)
        frames = [f for f in (result.failures_frame(), invalid) if not f.empty]
        self._failures = pd.concat(frames, ignore_index=True) if frames else empty_failures()
        if fitted:
            self._fitted = (
                pd.concat(result.fitted, ignore_index=True)
                if result.fitted
                else pd.DataFrame(columns=FITTED_COLUMNS)
            )
        return preds

    def fitted_values(self) -> pd.DataFrame:
        return self._fitted

    @property
    def failures(self) -> pd.DataFrame:
        return self._failures
