"""Adapter for Nixtla mlforecast (global ML models such as LightGBM)."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from typing import ClassVar

import pandas as pd
from mlforecast import MLForecast
from mlforecast.utils import PredictionIntervals

from ml_pipelines.forecasting.columns import CUTOFF
from ml_pipelines.forecasting.config import ModelSpec, RunConfig
from ml_pipelines.forecasting.models._common import (
    BackendBase,
    as_pandas,
    fitted_to_standard,
    history_exog,
)
from ml_pipelines.forecasting.models.base import merge_exog, wide_to_standard
from ml_pipelines.forecasting.models.failures import CallResult
from ml_pipelines.forecasting.models.registry import import_object, register_backend, resolve_params

#: Keys allowed in a model's ``features:`` block, passed straight to ``MLForecast``.
FEATURE_KEYS = {"lags", "date_features"}


def _feature_key(spec: ModelSpec) -> str:
    features = spec.features or {}
    unknown = set(features) - FEATURE_KEYS
    if unknown:
        raise ValueError(
            f"model {spec.name!r}: unsupported features keys {sorted(unknown)}; "
            f"allowed: {sorted(FEATURE_KEYS)}"
        )
    return json.dumps(features, sort_keys=True)


@register_backend
class MLForecastBackend(BackendBase):
    """Runs mlforecast models; one ``MLForecast`` per distinct ``features`` spec.

    Known-future features are passed as dynamic exogenous columns (and as ``X_df`` when
    predicting) only when features exist. Intervals are conformal (``PredictionIntervals``).
    """

    name: ClassVar[str] = "mlforecast"

    def __init__(self, models: Sequence[ModelSpec], run: RunConfig, n_jobs: int = -1) -> None:
        super().__init__(models, run, n_jobs if n_jobs > 0 else (os.cpu_count() or 1))
        for spec in self.specs:
            _feature_key(spec)

    def _intervals(self, h: int) -> PredictionIntervals | None:
        if self._levels() is None:
            return None
        return PredictionIntervals(n_windows=self.run.intervals.conformal_windows, h=h)

    def _mlf(self, specs: Sequence[ModelSpec]) -> MLForecast:
        features = specs[0].features or {}
        models = {
            s.name: import_object(s.class_)(**resolve_params(s, self.run.frequency)) for s in specs
        }
        return MLForecast(
            models=models,
            freq=self.run.frequency.freq,
            lags=features.get("lags"),
            date_features=features.get("date_features"),
            num_threads=self.n_jobs,
        )

    def group_key(self, spec: ModelSpec) -> str:
        return f"{super().group_key(spec)}|{_feature_key(spec)}"

    def min_train_length(self, spec: ModelSpec, h: int) -> int:
        """Lags need ``max_lag + 1`` rows; conformal intervals add ``conformal_windows × h``."""
        lags = (spec.features or {}).get("lags") or [0]
        need = max(int(lag) for lag in lags) + 1
        if self._levels() is not None:
            need += self.run.intervals.conformal_windows * h
        return need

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
        data = merge_exog(df, X)
        levels = self._levels()

        def call(specs: Sequence[ModelSpec], ids: Sequence[str] | None) -> CallResult:
            mlf = self._mlf(specs)
            part, _ = self.exog_view(data, None, specs, ids)
            wide = mlf.cross_validation(
                df=part,
                h=h,
                n_windows=n_windows,
                step_size=step_size or h,
                static_features=[],
                level=levels,
                prediction_intervals=self._intervals(h),
                fitted=fitted,
            )
            names = [s.name for s in specs]
            fv = None
            if fitted:
                raw = mlf.cross_validation_fitted_values()
                cutoffs = sorted(pd.to_datetime(wide[CUTOFF].unique()))
                raw[CUTOFF] = raw["fold"].map(dict(enumerate(cutoffs)))
                fv = fitted_to_standard(raw, names)
            return CallResult(wide_to_standard(as_pandas(wide), names, self.run.output), fv)

        span = h + (step_size or h) * (n_windows - 1)
        return self._execute(call, data, h, span, "cross_validate", fitted)

    def forecast(
        self,
        df: pd.DataFrame,
        h: int,
        X_future: pd.DataFrame | None = None,
        *,
        fitted: bool = False,
    ) -> pd.DataFrame:
        data = merge_exog(df, history_exog(df, X_future))
        levels = self._levels()

        def call(specs: Sequence[ModelSpec], ids: Sequence[str] | None) -> CallResult:
            mlf = self._mlf(specs)
            part, xf = self.exog_view(data, X_future, specs, ids)
            mlf.fit(
                part,
                static_features=[],
                prediction_intervals=self._intervals(h),
                fitted=fitted,
            )
            wide = mlf.predict(h=h, X_df=xf, level=levels)
            names = [s.name for s in specs]
            fv = (
                fitted_to_standard(as_pandas(mlf.forecast_fitted_values()), names)
                if fitted
                else None
            )
            return CallResult(wide_to_standard(as_pandas(wide), names, self.run.output), fv)

        return self._execute(call, data, h, 0, "forecast", fitted)
