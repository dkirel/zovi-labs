"""Per-model exog opt-out and quiet ARIMA initialisation on degenerate exog."""

import multiprocessing
import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
import pytest
from statsmodels.tools.sm_exceptions import SingularMatrixWarning

from ml_pipelines.forecasting.config import RunConfig
from ml_pipelines.forecasting.models import _common
from ml_pipelines.forecasting.models.registry import build_backends

H = 7


def _arima_pair(params: dict[str, Any]) -> dict[str, Any]:
    arima = next(m for m in params["models"] if m["name"] == "auto_arima")
    lgbm = next(m for m in params["models"] if m["name"] == "lgbm_global")
    params["models"] = [
        arima,
        {**arima, "name": "auto_arima_uni", "use_exog": False},
        lgbm,
        {**lgbm, "name": "lgbm_uni", "use_exog": False},
    ]
    return params


def test_use_exog_false_keeps_a_model_univariate(
    make_params_fn: Any,
    history: pd.DataFrame,
    future_features: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batches: list[list[str]] = []
    original = _common.run_isolated

    def spy(call: Any, specs: Any, *args: Any, **kwargs: Any) -> Any:
        batches.append(sorted(s.name for s in specs))
        return original(call, specs, *args, **kwargs)

    monkeypatch.setattr(_common, "run_isolated", spy)
    run = RunConfig.from_params(_arima_pair(make_params_fn()))
    hist = history[["unique_id", "ds", "y", "promo"]]
    low, high = {}, {}
    for backend in build_backends(run):
        low[backend.name] = backend.forecast(hist, H, X_future=future_features.assign(promo=0.0))
        high[backend.name] = backend.forecast(hist, H, X_future=future_features.assign(promo=1.0))
    out_low = pd.concat(low.values()).set_index(["unique_id", "ds", "model"])["yhat"]
    out_high = pd.concat(high.values()).set_index(["unique_id", "ds", "model"])["yhat"]

    for exog_model, uni_model in [("auto_arima", "auto_arima_uni"), ("lgbm_global", "lgbm_uni")]:
        lo = out_low.xs(exog_model, level="model")
        hi = out_high.xs(exog_model, level="model")
        assert not np.allclose(lo, hi), f"{exog_model} should react to future promo"
        np.testing.assert_allclose(
            out_low.xs(uni_model, level="model"), out_high.xs(uni_model, level="model")
        )
    # exog and no-exog models can't share a library call (two forecasts × two groups each)
    assert ["auto_arima_uni"] in batches and ["auto_arima"] in batches
    assert ["lgbm_uni"] in batches and ["lgbm_global"] in batches


def test_constant_exog_does_not_flood_warnings(make_params_fn: Any) -> None:
    params = make_params_fn()
    params["models"] = [m for m in params["models"] if m["name"] == "auto_arima"]
    (backend,) = build_backends(RunConfig.from_params(params))
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2024-01-01", periods=120, freq="D"),
            "y": rng.poisson(8, 120).astype(float),
        }
    )
    X = df[["unique_id", "ds"]].assign(price=2.5)  # constant: collinear with the intercept
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = backend.cross_validate(df, H, 2, X=X, step_size=H)
    assert not out.empty and backend.failures.empty
    assert not [w for w in caught if issubclass(w.category, SingularMatrixWarning)]


def test_quiet_known_warnings_filters_only_known_noise() -> None:
    from ml_pipelines.forecasting.models.statsforecast_backend import _quiet_known_warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with _quiet_known_warnings():
            warnings.warn("rank-deficient", SingularMatrixWarning, stacklevel=1)
            warnings.warn_explicit(
                "possible convergence problem: minimize gave code 2]",
                UserWarning,
                "arima.py",
                673,
                module="statsforecast.arima",
            )
            warnings.warn_explicit(
                "something else", UserWarning, "arima.py", 1, module="statsforecast.arima"
            )
            warnings.warn("possible convergence problem", UserWarning, stacklevel=1)
    assert [str(w.message) for w in caught] == ["something else", "possible convergence problem"]


def test_auto_arima_filters_warnings_inside_model_methods(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inspect

    import statsforecast.models as sf_models

    from ml_pipelines.forecasting.models.statsforecast_backend import _QuietAutoARIMA

    def noisy_fit(self: Any, y: np.ndarray, X: np.ndarray | None = None) -> Any:
        warnings.warn_explicit(
            "possible convergence problem: minimize gave code 2]",
            UserWarning,
            "arima.py",
            673,
            module="statsforecast.arima",
        )
        return self

    def noisy_forecast(
        self: Any,
        y: np.ndarray,
        h: int,
        X: np.ndarray | None = None,
        X_future: np.ndarray | None = None,
        level: list[int] | None = None,
        fitted: bool = False,
    ) -> dict[str, Any]:
        warnings.warn_explicit(
            "possible convergence problem: minimize gave code 2]",
            UserWarning,
            "arima.py",
            673,
            module="statsforecast.arima",
        )
        return {"mean": np.zeros(h)}

    monkeypatch.setattr(sf_models.AutoARIMA, "fit", noisy_fit)
    monkeypatch.setattr(sf_models.AutoARIMA, "forecast", noisy_forecast)
    model = _QuietAutoARIMA(alias="test")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(np.array([1.0, 2.0, 3.0]))
        model.forecast(np.array([1.0, 2.0, 3.0]), h=2)

    assert caught == []
    assert "level" in inspect.signature(_QuietAutoARIMA.forecast).parameters


@pytest.fixture
def spawn_workers(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Start worker processes as on Windows: they don't inherit the caller's warning filters."""
    previous = multiprocessing.get_start_method(allow_none=True)
    monkeypatch.setenv("PYTHONWARNINGS", "always")  # workers print every unfiltered warning
    multiprocessing.set_start_method("spawn", force=True)
    yield
    multiprocessing.set_start_method(previous, force=True)


def test_known_warnings_stay_quiet_in_spawned_workers(
    make_params_fn: Any,
    spawn_workers: None,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    from ml_pipelines.forecasting.models import statsforecast_backend

    params = make_params_fn()
    params["models"] = [
        next(m for m in params["models"] if m["name"] == "auto_arima"),
        {"name": "croston", "backend": "statsforecast", "class": "CrostonOptimized"},
    ]
    params["compute"] = {"n_jobs": 2}
    rng = np.random.default_rng(0)
    ds = pd.date_range("2024-01-01", periods=120, freq="D")
    df = pd.concat(
        pd.DataFrame({"unique_id": uid, "ds": ds, "y": rng.poisson(8, 120).astype(float)})
        for uid in ("a", "b")  # one series per worker
    )
    X = df[["unique_id", "ds"]].assign(price=2.5)  # constant: collinear with the intercept

    def worker_stderr() -> str:
        (backend,) = build_backends(RunConfig.from_params(params))
        capfd.readouterr()
        out = backend.cross_validate(df, H, 2, X=X, step_size=H, fitted=True)
        assert set(out["model"]) == {"auto_arima", "croston"} and backend.failures.empty
        return capfd.readouterr().err

    noise = ("SingularMatrixWarning", "Computing fitted values for CrostonOptimized")
    quiet = worker_stderr()
    assert not [n for n in noise if n in quiet]
    # control: the stock classes do warn in this setup, so the assertion above means something
    monkeypatch.setattr(statsforecast_backend, "_QUIET_MODELS", {})
    noisy = worker_stderr()
    assert [n for n in noise if n in noisy] == list(noise)


def test_interval_probe_is_silent() -> None:
    from ml_pipelines.forecasting.models.statsforecast_backend import _has_native_intervals

    _has_native_intervals.cache_clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert _has_native_intervals("AutoARIMA", '{"season_length": 7}') is True
        assert _has_native_intervals("TSB", '{"alpha_d": 0.2, "alpha_p": 0.2}') is False
    assert caught == []
