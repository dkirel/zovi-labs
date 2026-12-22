"""Adapter for Nixtla statsforecast (all its models in one vectorized call)."""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from functools import lru_cache
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import statsforecast.models as sf_models
from statsforecast import StatsForecast
from statsforecast.utils import ConformalIntervals
from statsmodels.tools.sm_exceptions import SingularMatrixWarning

from ml_pipelines.forecasting.config import ModelSpec
from ml_pipelines.forecasting.models._common import (
    BackendBase,
    as_pandas,
    fitted_to_standard,
    history_exog,
)
from ml_pipelines.forecasting.models.base import merge_exog, wide_to_standard
from ml_pipelines.forecasting.models.failures import CallResult
from ml_pipelines.forecasting.models.registry import import_object, register_backend, resolve_params


def _model_class(class_path: str) -> type:
    if "." in class_path:
        return import_object(class_path)
    return _QUIET_MODELS.get(class_path) or getattr(sf_models, class_path)


@lru_cache(maxsize=256)
def _has_native_intervals(class_path: str, params_json: str) -> bool:
    """Probe once per (class, params) whether the model computes intervals natively.

    Models like TSB/Croston/ADIDA raise unless constructed with ``prediction_intervals``.
    """
    params = json.loads(params_json)
    season = int(params.get("season_length", 1) or 1)
    y = np.abs(np.random.default_rng(0).normal(10, 2, max(60, 4 * season + 10)))
    try:
        with warnings.catch_warnings():  # a throwaway fit on dummy data: its warnings are noise
            warnings.simplefilter("ignore")
            _model_class(class_path)(**params).forecast(y=y, h=2, level=[80])
    except Exception as exc:  # library raises bare Exception
        if "prediction_intervals" in str(exc):
            return False
    return True


@contextmanager
def _quiet_known_warnings() -> Iterator[None]:
    """Silence three per-fit warnings that carry no actionable information.

    - statsmodels' ``SingularMatrixWarning`` from ARIMA's OLS initialisation: fires when an exog
      column is constant (or collinear with the drift) inside a training window, e.g. an
      unchanged price. The fit continues; the coefficient just isn't identified.
    - statsforecast's "possible convergence problem" ``UserWarning`` from the optimiser, raised
      for some candidate orders during the AutoARIMA search, which then picks another order.
    - statsforecast's "Computing fitted values for CrostonOptimized is very expensive", once per
      series when in-sample values are requested (hierarchical runs need them for MinTrace).

    On 100 M5 series they produced ~2,000 and ~10,000 warnings per run (each expanded to
    several log lines by Kedro). Real failures still raise and are recorded in ``failures``.
    The ``_QUIET_MODELS`` subclasses apply these filters around the noisy model calls so they
    also work in StatsForecast's spawned worker processes on Windows.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SingularMatrixWarning)
        warnings.filterwarnings(
            "ignore",
            message="possible convergence problem",
            category=UserWarning,
            module=r"statsforecast\.arima",
        )
        warnings.filterwarnings(
            "ignore", message="Computing fitted values for", category=UserWarning
        )
        yield


class _QuietAutoARIMA(sf_models.AutoARIMA):
    """Apply targeted ARIMA warning filters in whichever process runs the model."""

    def fit(self, y: np.ndarray, X: np.ndarray | None = None) -> _QuietAutoARIMA:
        with _quiet_known_warnings():
            return super().fit(y=y, X=X)

    def forecast(
        self,
        y: np.ndarray,
        h: int,
        X: np.ndarray | None = None,
        X_future: np.ndarray | None = None,
        level: list[int] | None = None,
        fitted: bool = False,
    ) -> dict[str, Any]:
        with _quiet_known_warnings():
            return super().forecast(y=y, h=h, X=X, X_future=X_future, level=level, fitted=fitted)


class _QuietCrostonOptimized(sf_models.CrostonOptimized):
    """Same for CrostonOptimized, which only warns when ``forecast`` computes fitted values."""

    def forecast(
        self,
        y: np.ndarray,
        h: int,
        X: np.ndarray | None = None,
        X_future: np.ndarray | None = None,
        level: list[int] | None = None,
        fitted: bool = False,
    ) -> dict[str, Any]:
        with _quiet_known_warnings():
            return super().forecast(y=y, h=h, X=X, X_future=X_future, level=level, fitted=fitted)


# StatsForecast uses spawned worker processes on Windows, which do not inherit temporary warning
# filters set by the calling process, so noisy models must filter their own warnings.
_QUIET_MODELS: dict[str, type] = {
    "AutoARIMA": _QuietAutoARIMA,
    "CrostonOptimized": _QuietCrostonOptimized,
}


@register_backend
class StatsForecastBackend(BackendBase):
    """Runs every statsforecast model over every series with one ``StatsForecast`` call.

    Exogenous columns are passed only when features exist; models that support exog
    (e.g. AutoARIMA) use them, the rest ignore them. Models without native intervals get
    conformal intervals.
    """

    name: ClassVar[str] = "statsforecast"

    def _uses_conformal(self, spec: ModelSpec, params: dict[str, Any]) -> bool:
        if self._levels() is None:
            return False
        return self.run.intervals.method == "conformal" or not _has_native_intervals(
            spec.class_, json.dumps(params, sort_keys=True, default=str)
        )

    def min_train_length(self, spec: ModelSpec, h: int) -> int:
        """Conformal intervals need ``conformal_windows × h + 1`` points; seasonal models need
        at least one full season (e.g. AutoETS)."""
        params = resolve_params(spec, self.run.frequency)
        need = 1
        season = params.get("season_length")
        if isinstance(season, int):
            need = max(need, season)
        if self._uses_conformal(spec, params):
            need = max(need, self.run.intervals.conformal_windows * h + 1)
        return need

    def _instantiate(self, specs: Sequence[ModelSpec], h: int) -> list[Any]:
        models = []
        for spec in specs:
            params = resolve_params(spec, self.run.frequency)
            if self._uses_conformal(spec, params):
                params["prediction_intervals"] = ConformalIntervals(
                    h=h, n_windows=self.run.intervals.conformal_windows
                )
            models.append(_model_class(spec.class_)(**params, alias=spec.name))
        return models

    def _sf(self, specs: Sequence[ModelSpec], h: int) -> StatsForecast:
        return StatsForecast(
            models=self._instantiate(specs, h), freq=self.run.frequency.freq, n_jobs=self.n_jobs
        )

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
            sf = self._sf(specs, h)
            part, _ = self.exog_view(data, None, specs, ids)
            with _quiet_known_warnings():
                wide = sf.cross_validation(
                    df=part,
                    h=h,
                    n_windows=n_windows,
                    step_size=step_size or h,
                    level=levels,
                    fitted=fitted,
                )
            names = [s.name for s in specs]
            fv = (
                fitted_to_standard(as_pandas(sf.cross_validation_fitted_values()), names)
                if fitted
                else None
            )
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
            sf = self._sf(specs, h)
            part, xf = self.exog_view(data, X_future, specs, ids)
            with _quiet_known_warnings():
                wide = sf.forecast(df=part, h=h, X_df=xf, level=levels, fitted=fitted)
            names = [s.name for s in specs]
            fv = (
                fitted_to_standard(as_pandas(sf.forecast_fitted_values()), names)
                if fitted
                else None
            )
            return CallResult(wide_to_standard(as_pandas(wide), names, self.run.output), fv)

        return self._execute(call, data, h, 0, "forecast", fitted)
