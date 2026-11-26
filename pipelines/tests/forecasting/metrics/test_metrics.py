import numpy as np
import pandas as pd
import pytest

from ml_pipelines.forecasting.config import OutputConfig
from ml_pipelines.forecasting.metrics.registry import (
    METRICS,
    MetricContext,
    compute_metric_table,
    get_metric,
    register_metric,
    seasonal_naive_scale,
)

OUT = OutputConfig(quantiles=[0.1, 0.5, 0.9], interval_levels=[80])
CUT = pd.Timestamp("2024-01-04")


def _backtest(y: list[float], yhat: list[float], uid: str = "a", model: str = "m") -> pd.DataFrame:
    n = len(y)
    yhat_arr = np.asarray(yhat, dtype=float)
    return pd.DataFrame(
        {
            "unique_id": uid,
            "ds": pd.date_range(CUT + pd.Timedelta(days=1), periods=n, freq="D"),
            "cutoff": CUT,
            "model": model,
            "y": np.asarray(y, dtype=float),
            "yhat": yhat_arr,
            "q10": yhat_arr - 1,
            "q50": yhat_arr,
            "q90": yhat_arr + 1,
            "lo_80": yhat_arr - 1,
            "hi_80": yhat_arr + 1,
        }
    )


def _history(values: list[float], uid: str = "a") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unique_id": uid,
            "ds": pd.date_range("2024-01-01", periods=len(values), freq="D"),
            "y": np.asarray(values, dtype=float),
        }
    )


def _table(bt: pd.DataFrame, names: list[str], scale: pd.Series | None = None) -> pd.Series:
    t = compute_metric_table(bt, names, MetricContext(output=OUT, scale=scale))
    assert len(t) == 1
    return t.iloc[0]


def test_point_metrics_hand_computed() -> None:
    bt = _backtest([10, 20, 0], [12, 16, 1])
    row = _table(bt, ["mae", "rmse", "wape", "bias", "smape"])
    errors = np.array([2.0, -4.0, 1.0])  # yhat - y
    assert row["mae"] == pytest.approx(np.abs(errors).mean())
    assert row["rmse"] == pytest.approx(np.sqrt((errors**2).mean()))
    assert row["wape"] == pytest.approx(7 / 30)
    assert row["bias"] == pytest.approx(errors.mean())
    expected_smape = np.mean([2 / 22, 4 / 36, 1 / 1])
    assert row["smape"] == pytest.approx(expected_smape)


def test_coverage_and_pinball() -> None:
    bt = _backtest([10, 20, 30, 40], [10, 22, 30.5, 45])
    row = _table(bt, ["coverage", "pinball"])
    assert row["coverage_80"] == pytest.approx(0.5)  # 10 and 30 inside ±1
    y = bt["y"].to_numpy()

    def pinball(q: float, f: np.ndarray) -> float:
        d = y - f
        return float(np.mean(np.maximum(q * d, (q - 1) * d)))

    expected = np.mean(
        [pinball(0.1, bt["q10"].to_numpy()), pinball(0.5, bt["q50"].to_numpy()),
         pinball(0.9, bt["q90"].to_numpy())]
    )  # fmt: skip
    assert row["pinball"] == pytest.approx(expected)


def test_seasonal_naive_scale_uses_history_up_to_cutoff() -> None:
    hist = _history([1, 2, 4, 7, 100, 200])  # values after the cutoff must not count
    cutoffs = pd.DataFrame({"unique_id": ["a"], "cutoff": [CUT]})
    scale = seasonal_naive_scale(hist, cutoffs, season_length=1)
    assert scale.loc[("a", CUT)] == pytest.approx(np.mean([1, 2, 3]))


def test_mase_matches_definition() -> None:
    hist = _history([1, 2, 4, 7])
    bt = _backtest([8, 9], [9, 11])
    scale = seasonal_naive_scale(hist, bt, season_length=1)
    row = _table(bt, ["mase"], scale)
    assert row["mase"] == pytest.approx(1.5 / 2.0)


def test_mase_infinite_when_naive_error_is_zero() -> None:
    hist = _history([5, 5, 5, 5])
    bt = _backtest([5, 6], [5, 5])
    row = _table(bt, ["mase"], seasonal_naive_scale(hist, bt, season_length=1))
    assert np.isinf(row["mase"])


def test_wape_zero_actuals() -> None:
    assert np.isinf(_table(_backtest([0, 0], [1, 0]), ["wape"])["wape"])
    assert np.isnan(_table(_backtest([0, 0], [0, 0]), ["wape"])["wape"])


def test_metric_table_is_per_series_model_window() -> None:
    bt = pd.concat(
        [
            _backtest([1, 2], [1, 2], uid="a", model="m1"),
            _backtest([1, 2], [2, 3], uid="a", model="m2"),
            _backtest([3, 4], [3, 3], uid="b", model="m1"),
        ]
    )
    t = compute_metric_table(bt, ["mae"], MetricContext(output=OUT))
    lookup = t.set_index(["unique_id", "model"])["mae"]
    assert lookup[("a", "m1")] == 0 and lookup[("a", "m2")] == 1 and lookup[("b", "m1")] == 0.5


def test_registry_lookup_and_extension() -> None:
    assert {"mae", "rmse", "smape", "wape", "mase", "bias", "coverage", "pinball"} <= set(METRICS)
    with pytest.raises(ValueError, match="unknown metric"):
        get_metric("nope")

    @register_metric("max_error", "min", "largest absolute error")
    def _max_error(df: pd.DataFrame, ctx: MetricContext) -> pd.DataFrame:
        return (df["y"] - df["yhat"]).abs().groupby(df["_key"]).max().to_frame("max_error")

    try:
        row = _table(_backtest([1, 5], [1, 2]), ["max_error"])
        assert row["max_error"] == 3
    finally:
        METRICS.pop("max_error")
