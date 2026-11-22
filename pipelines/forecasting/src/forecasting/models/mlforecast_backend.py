"""Adapter for Nixtla mlforecast (global ML models such as LightGBM)."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from typing import ClassVar

import pandas as pd
from mlforecast import MLForecast
from mlforecast.utils import PredictionIntervals

from forecasting.columns import CUTOFF, ID
from forecasting.config import ModelSpec, RunConfig
from forecasting.models._common import (
    BackendBase,
    as_pandas,
    fitted_to_standard,
    history_exog,
    subset,
)
from forecasting.models.base import merge_exog, wide_to_standard
from forecasting.models.failures import CallResult, IsolatedResult, LibraryCall, run_isolated
from forecasting.models.registry import import_object, register_backend, resolve_params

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

    def _run_groups(
        self, call: LibraryCall, stage: str, ids: list[str], fitted: bool
    ) -> pd.DataFrame:
        groups: dict[str, list[ModelSpec]] = {}
        for spec in self.specs:
            groups.setdefault(_feature_key(spec), []).append(spec)
        merged = IsolatedResult()
        for group in groups.values():  # one per distinct feature spec (usually one)
            res = run_isolated(
                call, group, ids, stage=stage, enabled=self.run.failure_isolation.enabled
            )
            merged.predictions += res.predictions
            merged.fitted += res.fitted
            merged.failures += res.failures
        return self._finish(merged, stage, fitted)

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
            wide = mlf.cross_validation(
                df=subset(data, ids),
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

        return self._run_groups(call, "cross_validate", sorted(data[ID].unique()), fitted)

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
            mlf.fit(
                subset(data, ids),
                static_features=[],
                prediction_intervals=self._intervals(h),
                fitted=fitted,
            )
            wide = mlf.predict(h=h, X_df=subset(X_future, ids), level=levels)
            names = [s.name for s in specs]
            fv = (
                fitted_to_standard(as_pandas(mlf.forecast_fitted_values()), names)
                if fitted
                else None
            )
            return CallResult(wide_to_standard(as_pandas(wide), names, self.run.output), fv)

        return self._run_groups(call, "forecast", sorted(data[ID].unique()), fitted)
