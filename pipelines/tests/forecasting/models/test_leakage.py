"""No future leakage: backtests only see data up to each cutoff."""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from ml_pipelines.forecasting.config import RunConfig
from ml_pipelines.forecasting.models.registry import available_backends, group_by_backend

H = 7
DETERMINISTIC = {"naive", "seasonal_naive", "auto_arima", "lgbm_global"}


def _backend(name: str, run: RunConfig) -> Any:
    specs = [s for s in group_by_backend(run.active_models)[name] if s.name in DETERMINISTIC]
    return available_backends()[name](specs, run, n_jobs=1)


@pytest.mark.parametrize("backend_name", sorted(available_backends()))
@pytest.mark.parametrize("use_features", [True, False], ids=["features", "univariate"])
def test_backtest_windows_and_no_leakage(
    backend_name: str, use_features: bool, make_params_fn: Any, history: pd.DataFrame
) -> None:
    run = RunConfig.from_params(make_params_fn(use_features=use_features))
    backend = _backend(backend_name, run)
    df = history[["unique_id", "ds", "y"]]
    X = history[["unique_id", "ds", "promo"]] if use_features else None

    cv = backend.cross_validate(df, H, 1, X=X, step_size=H)
    # every prediction lies strictly after its cutoff and within the horizon
    assert (cv["ds"] > cv["cutoff"]).all()
    assert (cv["ds"] <= cv["cutoff"] + pd.Timedelta(days=H)).all()
    cutoff = cv["cutoff"].iloc[0]

    # 1) perturbing actuals after the cutoff doesn't change backtest predictions
    noisy = df.copy()
    after = noisy["ds"] > cutoff
    noisy.loc[after, "y"] = np.random.default_rng(0).uniform(0, 1000, after.sum())
    cv_noisy = backend.cross_validate(noisy, H, 1, X=X, step_size=H)
    pd.testing.assert_series_equal(cv["yhat"], cv_noisy["yhat"])

    # 2) the backtest equals a forecast fitted on history truncated at the cutoff
    truncated = history[history["ds"] <= cutoff]
    cols = ["unique_id", "ds", "y", *run.feature_names]
    x_future = None
    if use_features:
        x_future = history.loc[history["ds"] > cutoff, ["unique_id", "ds", "promo"]]
    fc = backend.forecast(truncated[cols], H, X_future=x_future)
    merged = cv.merge(fc, on=["unique_id", "ds", "model"], suffixes=("_cv", "_fc"))
    assert len(merged) == len(cv)
    np.testing.assert_allclose(merged["yhat_cv"], merged["yhat_fc"], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("backend_name", sorted(available_backends()))
def test_forecast_dates_follow_history(
    backend_name: str, make_params_fn: Any, history: pd.DataFrame, future_features: pd.DataFrame
) -> None:
    run = RunConfig.from_params(make_params_fn())
    backend = _backend(backend_name, run)
    fc = backend.forecast(history[["unique_id", "ds", "y", "promo"]], H, X_future=future_features)
    last = history.groupby("unique_id")["ds"].max()
    assert (fc["ds"] > fc["unique_id"].map(last)).all()
