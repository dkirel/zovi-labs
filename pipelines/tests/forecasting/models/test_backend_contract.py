"""Contract test: every registered adapter, with and without features.

Adding a library = one adapter file + registry entry + passing this test.
"""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from ml_pipelines.forecasting.columns import FAILURE_COLUMNS, hi_col, lo_col, quantile_col
from ml_pipelines.forecasting.config import RunConfig
from ml_pipelines.forecasting.models.base import FITTED_COLUMNS
from ml_pipelines.forecasting.models.registry import available_backends, group_by_backend
from ml_pipelines.forecasting.schemas import standard_frame_schema

BACKENDS = sorted(available_backends())
H, N_WINDOWS = 7, 2


def _backend(name: str, run: RunConfig) -> Any:
    specs = group_by_backend(run.active_models)[name]
    return available_backends()[name](specs, run, n_jobs=1), [s.name for s in specs]


def _inputs(history: pd.DataFrame, run: RunConfig) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    if run.has_features:
        return history[["unique_id", "ds", "y"]], history[["unique_id", "ds", "promo"]]
    return history[["unique_id", "ds", "y"]], None


def _check_ordering(frame: pd.DataFrame, run: RunConfig) -> None:
    out = run.output
    q = [quantile_col(x) for x in out.quantiles]
    vals = frame[q].to_numpy()
    assert (np.diff(vals, axis=1) >= -1e-9).all(), "quantiles must be non-decreasing"
    levels = sorted(out.interval_levels)
    for lv in levels:
        assert (frame[lo_col(lv)] <= frame["yhat"] + 1e-9).all()
        assert (frame[hi_col(lv)] >= frame["yhat"] - 1e-9).all()
    for narrow, wide in zip(levels, levels[1:], strict=False):
        assert (frame[lo_col(wide)] <= frame[lo_col(narrow)] + 1e-9).all(), "nested intervals"
        assert (frame[hi_col(wide)] >= frame[hi_col(narrow)] - 1e-9).all(), "nested intervals"
    if out.clip_negative:
        assert (frame[["yhat", *q]] >= 0).all().all()


@pytest.fixture(params=[True, False], ids=["features", "univariate"])
def contract_run(request: pytest.FixtureRequest, make_params_fn: Any) -> RunConfig:
    return RunConfig.from_params(make_params_fn(use_features=request.param))


@pytest.mark.parametrize("backend_name", BACKENDS)
def test_cross_validate_contract(
    backend_name: str, contract_run: RunConfig, history: pd.DataFrame
) -> None:
    backend, names = _backend(backend_name, contract_run)
    df, X = _inputs(history, contract_run)
    out = backend.cross_validate(df, H, N_WINDOWS, X=X, step_size=H, fitted=True)

    standard_frame_schema(contract_run.output, forecast=False).validate(out)
    n_series = df["unique_id"].nunique()
    assert len(out) == n_series * H * N_WINDOWS * len(names)
    assert sorted(out["model"].unique()) == sorted(names)
    assert out["cutoff"].notna().all() and out["y"].notna().all()
    _check_ordering(out, contract_run)
    assert list(backend.failures.columns) == FAILURE_COLUMNS
    assert backend.failures.empty

    fitted = backend.fitted_values()
    assert list(fitted.columns) == FITTED_COLUMNS
    assert set(fitted["model"]) == set(names)
    assert fitted["cutoff"].notna().all()


@pytest.mark.parametrize("backend_name", BACKENDS)
def test_forecast_contract(
    backend_name: str,
    contract_run: RunConfig,
    history: pd.DataFrame,
    future_features: pd.DataFrame,
) -> None:
    backend, names = _backend(backend_name, contract_run)
    cols = ["unique_id", "ds", "y", *contract_run.feature_names]
    x_future = future_features if contract_run.has_features else None
    out = backend.forecast(history[cols], H, X_future=x_future, fitted=True)

    standard_frame_schema(contract_run.output, forecast=True).validate(out)
    n_series = history["unique_id"].nunique()
    assert len(out) == n_series * H * len(names)
    assert out["cutoff"].isna().all() and out["y"].isna().all()
    per_series = out.groupby(["unique_id", "model"]).size()
    assert (per_series == H).all()
    _check_ordering(out, contract_run)

    fitted = backend.fitted_values()
    assert list(fitted.columns) == FITTED_COLUMNS
    assert fitted["cutoff"].isna().all()
    assert set(fitted["model"]) == set(names)


@pytest.mark.parametrize("backend_name", BACKENDS)
def test_forecast_uses_exog_when_present(
    backend_name: str, make_params_fn: Any, history: pd.DataFrame, future_features: pd.DataFrame
) -> None:
    """Changing future promo values changes exog-aware forecasts (AutoARIMA, LightGBM)."""
    run = RunConfig.from_params(make_params_fn())
    backend, _ = _backend(backend_name, run)
    hist = history[["unique_id", "ds", "y", "promo"]]
    base = backend.forecast(hist, H, X_future=future_features.assign(promo=0.0))
    lifted = backend.forecast(hist, H, X_future=future_features.assign(promo=1.0))
    exog_model = {"statsforecast": "auto_arima", "mlforecast": "lgbm_global"}[backend_name]
    a = base[base["model"] == exog_model]["yhat"].to_numpy()
    b = lifted[lifted["model"] == exog_model]["yhat"].to_numpy()
    assert not np.allclose(a, b)
    # models that ignore exog give identical forecasts
    if backend_name == "statsforecast":
        n0 = base[base["model"] == "naive"]["yhat"].to_numpy()
        n1 = lifted[lifted["model"] == "naive"]["yhat"].to_numpy()
        np.testing.assert_allclose(n0, n1)
