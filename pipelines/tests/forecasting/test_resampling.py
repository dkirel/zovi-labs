"""Daily -> monthly resampling of history and known-future features."""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from ml_pipelines.forecasting.config import RunConfig, loader_params
from ml_pipelines.forecasting.datasets.synthetic import generate_synthetic
from ml_pipelines.forecasting.pipelines.data_ingestion import nodes as n
from ml_pipelines.forecasting.resampling import expected_counts, resample_features, resample_history


def _daily(uid: str, start: str, end: str, value: float = 1.0) -> pd.DataFrame:
    ds = pd.date_range(start, end, freq="D")
    return pd.DataFrame({"unique_id": uid, "ds": ds, "y": value, "promo": 1.0})


def test_expected_counts_month_and_week() -> None:
    months = expected_counts(pd.Timestamp("2024-01-20"), pd.Timestamp("2024-03-02"), "D", "MS")
    assert months.to_dict() == {
        pd.Timestamp("2024-01-01"): 31,
        pd.Timestamp("2024-02-01"): 29,
        pd.Timestamp("2024-03-01"): 31,
    }
    weeks = expected_counts(pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-10"), "D", "W-MON")
    assert set(weeks) == {7}
    with pytest.raises(ValueError, match="coarser"):
        expected_counts(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-06-01"), "MS", "D")


def test_history_sums_and_drops_partial_edges() -> None:
    # "full" covers the whole window (starts Jan 15 = window start -> partial Jan is an artifact)
    # "late" launches mid-February (partial Feb is real demand); both end mid-April.
    hist = pd.concat(
        [_daily("full", "2024-01-15", "2024-04-10"), _daily("late", "2024-02-10", "2024-04-10")]
    )
    out, report = resample_history(hist, "y", {"promo": "max"}, "D", "MS")
    full = out[out["unique_id"] == "full"].set_index("ds")["y"]
    late = out[out["unique_id"] == "late"].set_index("ds")["y"]
    assert full.to_dict() == {pd.Timestamp("2024-02-01"): 29.0, pd.Timestamp("2024-03-01"): 31.0}
    assert late.to_dict() == {pd.Timestamp("2024-02-01"): 20.0, pd.Timestamp("2024-03-01"): 31.0}
    assert (out["promo"] == 1.0).all()
    assert report.set_index("unique_id")["partial_periods_dropped"].to_dict() == {
        "full": 2,  # Jan (window start) + Apr (data ends mid-month)
        "late": 1,  # Apr only
    }


def test_all_missing_period_stays_missing() -> None:
    hist = _daily("a", "2024-01-01", "2024-02-29")
    hist.loc[hist["ds"].dt.month == 2, "y"] = np.nan
    out, _ = resample_history(hist, "y", {}, "D", "MS")
    assert out["y"].tolist()[0] == 31.0 and np.isnan(out["y"].tolist()[1])


def test_features_incomplete_periods_become_nan() -> None:
    feats = _daily("a", "2024-01-01", "2024-03-15")[["unique_id", "ds", "promo"]]
    feats.loc[feats["ds"] == "2024-02-10", "promo"] = np.nan
    out = resample_features(feats, {"promo": "sum"}, "D", "MS").set_index("ds")["promo"]
    assert out[pd.Timestamp("2024-01-01")] == 31.0
    assert np.isnan(out[pd.Timestamp("2024-02-01")])  # one missing day
    assert np.isnan(out[pd.Timestamp("2024-03-01")])  # ends mid-month
    assert resample_features(feats, {}, "D", "MS").empty


def test_resample_node_and_monthly_future_features(make_params_fn: Any) -> None:
    params = make_params_fn(frequency="monthly")
    run = RunConfig.from_params(params)
    assert run.source_frequency.name == "daily"
    cfg = {**loader_params(params, run), "leading_zeros_share": 0.0}
    data = generate_synthetic(cfg, freq="D", season_length=7, horizon=run.source_future_periods)
    hist = data.target.merge(data.features, on=["unique_id", "ds"])
    out, feats, report = n.resample_to_frequency(hist, data.features, params)
    assert (out["ds"].dt.day == 1).all()
    month_sum = (
        hist.assign(m=hist["ds"].dt.to_period("M").dt.start_time)
        .groupby(["unique_id", "m"])["y"]
        .sum()
    )
    got = out.set_index(["unique_id", "ds"])["y"]
    pd.testing.assert_series_equal(got, month_sum.loc[got.index], check_names=False)
    assert (report["partial_periods_dropped"] >= 1).all()  # data ends mid-month

    out["hier_level"] = "bottom"
    future = n.build_future_features(out, feats, data.series_meta, pd.DataFrame(), params)
    assert (future.groupby("unique_id").size() == 3).all()
    assert (future["ds"] > out["ds"].max()).all()

    # features stop 10 days into the last forecast month -> that month is incomplete
    cut = out["ds"].max() + pd.DateOffset(months=3) + pd.Timedelta(days=10)
    short = data.features[data.features["ds"] < cut]
    _, short_feats, _ = n.resample_to_frequency(hist, short, params)
    with pytest.raises(ValueError, match="missing or incomplete"):
        n.build_future_features(out, short_feats, data.series_meta, pd.DataFrame(), params)
