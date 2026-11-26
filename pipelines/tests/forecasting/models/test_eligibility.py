"""Up-front (series, model) eligibility: short series never send a batch down the error path."""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from ml_pipelines.forecasting.config import RunConfig
from ml_pipelines.forecasting.models import _common
from ml_pipelines.forecasting.models.registry import build_backends

H = 7


def _series(uid: str, n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "unique_id": uid,
            "ds": pd.date_range("2024-01-01", periods=n, freq="D"),
            "y": rng.poisson(8, n).astype(float),
        }
    )


def _backends(params: dict[str, Any]) -> dict[str, Any]:
    return {b.name: b for b in build_backends(RunConfig.from_params(params))}


@pytest.fixture
def call_counter(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Count library batches per backend. Without failures, each batch is one library call
    (counting the libraries directly would include their internal conformal-calibration calls).
    """
    counts = {"statsforecast": 0, "mlforecast": 0}
    original = _common.run_isolated

    def spy(call: Any, specs: Any, *args: Any, **kwargs: Any) -> Any:
        counts[specs[0].backend] += 1
        return original(call, specs, *args, **kwargs)

    monkeypatch.setattr(_common, "run_isolated", spy)
    return counts


def test_backtest_span_and_min_history(make_params_fn: Any) -> None:
    params = make_params_fn()
    params["frequencies"]["daily"]["backtest"] = {"n_windows": 3, "step_size": 2}
    f = RunConfig.from_params(params).frequency
    assert f.backtest_span == 7 + 2 * 2
    assert f.min_history == f.backtest_span + 2 * 7
    # step == horizon reproduces the spec formula horizon × n_windows + 2 × season_length
    f2 = RunConfig.from_params(make_params_fn()).frequency
    assert f2.min_history == f2.horizon * f2.backtest.n_windows + 2 * f2.season_length


def test_min_train_length_per_model(make_params_fn: Any) -> None:
    b = _backends(make_params_fn())
    sf, mlf = b["statsforecast"], b["mlforecast"]
    specs = {s.name: s for s in sf.specs + mlf.specs}
    cw = RunConfig.from_params(make_params_fn()).intervals.conformal_windows
    assert sf.min_train_length(specs["croston_tsb"], H) == cw * H + 1  # conformal
    assert sf.min_train_length(specs["naive"], H) == 1  # native intervals
    assert sf.min_train_length(specs["seasonal_naive"], H) == 7  # one season
    assert mlf.min_train_length(specs["lgbm_global"], H) == cw * H + 7 + 1  # max lag 7

    params = make_params_fn()
    params["output"] = {"quantiles": [], "interval_levels": []}
    b = _backends(params)
    assert b["statsforecast"].min_train_length(specs["croston_tsb"], H) == 1
    assert b["mlforecast"].min_train_length(specs["lgbm_global"], H) == 8


@pytest.mark.parametrize("model", ["croston_tsb", "lgbm_global", "seasonal_naive"])
def test_min_train_length_matches_the_library(
    model: str, make_params_fn: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """A series exactly at the computed minimum works; one shorter is skipped, not an error."""
    params = make_params_fn(use_features=False)
    params["models"] = [m for m in params["models"] if m["name"] == model]
    (backend,) = build_backends(RunConfig.from_params(params))
    assert isinstance(backend, _common.BackendBase)
    need = backend.min_train_length(backend.specs[0], H)
    df = pd.concat([_series("at_min", need), _series("below", need - 1, seed=1)])

    out = backend.forecast(df, H)

    assert set(out["unique_id"]) == {"at_min"}
    assert backend.failures[["unique_id", "model"]].values.tolist() == [["below", model]]
    assert backend.failures["error"].str.startswith("insufficient history").all()
    assert "retrying per model" not in caplog.text


def test_series_at_min_history_skips_only_models_that_need_more(
    params: dict[str, Any], caplog: pytest.LogCaptureFixture, call_counter: dict[str, int]
) -> None:
    """Regression: a series that just passes min_history used to make TSB/LightGBM fail in the
    earliest fold and push the whole batch through retry-and-bisect."""
    run = RunConfig.from_params(make_univariate(params))
    min_len = run.frequency.min_history
    df = pd.concat(
        [_series(f"long{i}", 120, seed=i) for i in range(4)] + [_series("short", min_len, 9)]
    )
    frames, failures = [], []
    for backend in build_backends(run):
        frames.append(backend.cross_validate(df, H, 2, step_size=H))
        failures.append(backend.failures)
    out, fails = pd.concat(frames), pd.concat(failures)

    assert "retrying per model" not in caplog.text  # never hit the error path
    short_fails = fails[fails["unique_id"] == "short"]
    assert set(short_fails["model"]) == {"croston_tsb", "lgbm_global"}
    assert short_fails["error"].str.contains("earliest backtest fold").all()
    short_models = set(out.loc[out["unique_id"] == "short", "model"])
    assert short_models == {"naive", "seasonal_naive", "auto_arima"}
    assert set(out.loc[out["unique_id"] == "long0", "model"]) == {s.name for s in run.active_models}
    # statsforecast: one call for models that fit every series, one for the conformal model
    assert call_counter == {"statsforecast": 2, "mlforecast": 1}


def test_normal_case_is_one_call_per_library(
    params: dict[str, Any], history: pd.DataFrame, call_counter: dict[str, int]
) -> None:
    run = RunConfig.from_params(make_univariate(params))
    for backend in build_backends(run):
        backend.cross_validate(history[["unique_id", "ds", "y"]], H, 2, step_size=H)
        assert backend.failures.empty
    assert call_counter == {"statsforecast": 1, "mlforecast": 1}


def test_model_with_no_eligible_series_is_skipped_entirely(make_params_fn: Any) -> None:
    params = make_params_fn(use_features=False)
    params["models"] = [m for m in params["models"] if m["name"] in {"naive", "croston_tsb"}]
    (backend,) = build_backends(RunConfig.from_params(params))
    out = backend.forecast(pd.concat([_series("a", 10), _series("b", 12, 1)]), H)
    assert set(out["model"]) == {"naive"}
    assert set(backend.failures["model"]) == {"croston_tsb"}
    assert set(backend.failures["unique_id"]) == {"a", "b"}


def make_univariate(params: dict[str, Any]) -> dict[str, Any]:
    return {**params, "use_features": False}
