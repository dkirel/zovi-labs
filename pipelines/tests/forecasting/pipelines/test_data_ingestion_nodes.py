from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pandera.pandas as pa
import pytest

from ml_pipelines.forecasting.pipelines.data_ingestion import nodes as n
from ml_pipelines.forecasting.pipelines.data_preparation.nodes import load_source


def _frame(uid: str, values: list[float], start: str = "2024-01-01") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unique_id": uid,
            "ds": pd.date_range(start, periods=len(values), freq="D"),
            "y": np.asarray(values, dtype=float),
        }
    )


# ----------------------------------------------------------------------------- preparation
def test_load_source_synthetic(
    params: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    target, features, meta = load_source(params)
    assert set(target.columns) == {"unique_id", "ds", "y"}
    assert "promo" in features.columns
    assert target["unique_id"].nunique() == len(meta)


# ----------------------------------------------------------------------------- validation
def test_validate_inputs_with_and_without_features(
    params: dict[str, Any], params_univariate: dict[str, Any], synthetic_fn: Any
) -> None:
    data = synthetic_fn()
    target, features = n.validate_inputs(data.target, data.features, params)
    assert list(features.columns) == ["unique_id", "ds", "promo"]
    assert target["ds"].dtype == "datetime64[ns]"
    _, uni = n.validate_inputs(data.target, data.features, params_univariate)
    assert list(uni.columns) == ["unique_id", "ds"]


def test_validate_inputs_fails_on_duplicates(params: dict[str, Any], synthetic_fn: Any) -> None:
    data = synthetic_fn()
    dup = pd.concat([data.target, data.target.head(1)])
    with pytest.raises(pa.errors.SchemaErrors):
        n.validate_inputs(dup, data.features, params)


def test_validate_inputs_fails_on_missing_declared_feature(
    params: dict[str, Any], synthetic_fn: Any
) -> None:
    data = synthetic_fn()
    with pytest.raises(ValueError, match="declares features"):
        n.validate_inputs(data.target, data.features.drop(columns="promo"), params)


# ----------------------------------------------------------------------------- trimming
def test_trim_leading_zeros_counts_per_series(params: dict[str, Any]) -> None:
    target = pd.concat(
        [_frame("a", [0, 0, 0, 1, 0, 2]), _frame("b", [3, 0, 1]), _frame("z", [0, 0])]
    )
    out, report = n.trim_leading_zeros(target, params)
    counts = report.set_index("unique_id")["leading_zeros_trimmed"].to_dict()
    assert counts == {"a": 3, "b": 0, "z": 2}
    assert out.loc[out["unique_id"] == "a", "y"].tolist() == [1, 0, 2]  # inner zeros kept
    assert "z" not in set(out["unique_id"])  # all-zero series removed


def test_trim_leading_zeros_can_be_disabled(make_params_fn: Any) -> None:
    params = make_params_fn()
    params["ingestion"]["trim_leading_zeros"] = False
    out, report = n.trim_leading_zeros(_frame("a", [0, 0, 1]), params)
    assert len(out) == 3
    assert report["leading_zeros_trimmed"].tolist() == [0]


# ----------------------------------------------------------------------------- gaps
@pytest.mark.parametrize(("strategy", "expected"), [("zero", 0.0), ("ffill", 2.0), ("nan", np.nan)])
def test_fill_gaps_strategies(make_params_fn: Any, strategy: str, expected: float) -> None:
    params = make_params_fn(use_features=False)
    params["ingestion"]["gap_fill"]["target"] = strategy
    target = _frame("a", [1, 2, 3, 4]).drop(index=2)  # 2024-01-03 missing
    features = target[["unique_id", "ds"]]
    out, report = n.fill_gaps(target, features, params)
    assert len(out) == 4
    assert report.set_index("unique_id").loc["a", "gaps_filled"] == 1
    val = out.loc[out["ds"] == pd.Timestamp("2024-01-03"), "y"].item()
    assert (np.isnan(val) and np.isnan(expected)) or val == expected


@pytest.mark.parametrize("strategy", ["zero", "ffill", "nan"])
def test_hierarchy_end_extension_is_always_zero(make_params_fn: Any, strategy: str) -> None:
    """With the hierarchy, a series that ends early is padded to the common end with zeros
    ("not sold"), whatever the gap-fill strategy; inner gaps still use the strategy."""
    params = make_params_fn(hierarchical=True)
    params["ingestion"]["gap_fill"]["target"] = strategy
    early = _frame("early", [5.0, 6.0, 7.0]).iloc[[0, 2]]  # inner gap on day 2
    target = pd.concat([early, _frame("long", [1.0, 2.0, 3.0, 4.0, 5.0])])
    features = target[["unique_id", "ds"]].assign(promo=1.0)
    out, report = n.fill_gaps(target, features, params)
    series = out[out["unique_id"] == "early"].set_index("ds")["y"]
    assert len(series) == 5
    assert series.iloc[-2:].tolist() == [0.0, 0.0]  # padded tail
    inner = series.iloc[1]
    assert {"zero": inner == 0.0, "ffill": inner == 5.0, "nan": np.isnan(inner)}[strategy]
    rep = report.set_index("unique_id")
    assert rep.loc["early", "end_padded"] == 2 and rep.loc["early", "gaps_filled"] == 1
    assert rep.loc["long", "end_padded"] == 0


def test_discontinued_item_in_hierarchical_run_with_features(
    make_params_fn: Any, hierarchical_source_fn: Any
) -> None:
    """A bottom series that stops early (no more sales, no future price/promo rows) is padded
    with zeros and gets its last feature values over the horizon instead of failing the run;
    other series with incomplete future features still fail loudly."""
    params = make_params_fn(hierarchical=True)
    src = hierarchical_source_fn()
    gone = src.series_meta["unique_id"].iloc[0]
    stop = src.target["ds"].max() - pd.Timedelta(days=20)
    target = src.target[(src.target["unique_id"] != gone) | (src.target["ds"] <= stop)]
    feats = src.features[(src.features["unique_id"] != gone) | (src.features["ds"] <= stop)]
    last_promo = feats.loc[feats["unique_id"] == gone].sort_values("ds")["promo"].iloc[-1]

    filled, gap_report = n.fill_gaps(target, feats, params)
    assert gap_report.set_index("unique_id").loc[gone, "end_padded"] == 20
    history, tags, _ = n.build_hierarchy(filled, src.series_meta, params)
    future = n.build_future_features(history, feats, src.series_meta, gap_report, params)
    assert set(future["unique_id"]) == set(tags["unique_id"])
    assert (future.groupby("unique_id").size() == 7).all()
    assert (future.loc[future["unique_id"] == gone, "promo"] == last_promo).all()
    assert future["promo"].notna().all()
    padded = history[(history["unique_id"] == gone) & (history["ds"] > stop)]
    assert (padded["y"] == 0).all()

    other = src.series_meta["unique_id"].iloc[1]
    broken = feats[(feats["unique_id"] != other) | (feats["ds"] <= history["ds"].max())]
    with pytest.raises(ValueError, match="missing or incomplete"):
        n.build_future_features(history, broken, src.series_meta, gap_report, params)


def test_flat_runs_keep_series_ends(params: dict[str, Any]) -> None:
    target = pd.concat([_frame("early", [5.0, 6.0]), _frame("long", [1.0, 2.0, 3.0, 4.0])])
    out, report = n.fill_gaps(target, target[["unique_id", "ds"]].assign(promo=1.0), params)
    assert out.groupby("unique_id").size().to_dict() == {"early": 2, "long": 4}
    assert (report["end_padded"] == 0).all()


def test_fill_gaps_attaches_and_fills_features(params: dict[str, Any]) -> None:
    target = _frame("a", [1, 2, 3, 4])
    features = target[["unique_id", "ds"]].assign(promo=[1.0, np.nan, 0.0, 1.0])
    out, _ = n.fill_gaps(target, features, params)
    assert out["promo"].tolist() == [1.0, 1.0, 0.0, 1.0]  # ffill


# ----------------------------------------------------------------------------- frequency/window
def test_resample_identity_when_frequencies_match(
    make_params_fn: Any, history: pd.DataFrame, source: Any
) -> None:
    out, feats, report = n.resample_to_frequency(history, source.features, make_params_fn())
    assert out is history
    assert list(feats.columns) == ["unique_id", "ds", "promo"]
    assert (report["partial_periods_dropped"] == 0).all()


def test_enforce_history_window_drops_short_series(params: dict[str, Any]) -> None:
    # min history = 7 * 2 + 2 * 7 = 28
    hist = pd.concat([_frame("long", list(range(1, 41))), _frame("short", [1.0] * 10)])
    out, report = n.enforce_history_window(hist, params)
    assert set(out["unique_id"]) == {"long"}
    rep = report.set_index("unique_id")
    assert rep.loc["short", "short_history"] and rep.loc["short", "dropped_short_history"]
    assert not rep.loc["long", "short_history"]


def test_enforce_history_window_flag_and_cap(make_params_fn: Any) -> None:
    params = make_params_fn()
    params["ingestion"]["short_history"] = "flag"
    params["ingestion"]["max_history_periods"] = 30
    hist = pd.concat([_frame("long", list(range(1, 41))), _frame("short", [1.0] * 10)])
    out, report = n.enforce_history_window(hist, params)
    assert set(out["unique_id"]) == {"long", "short"}
    assert out.groupby("unique_id").size()["long"] == 30
    assert out.loc[out["unique_id"] == "long", "y"].min() == 11  # most recent kept
    assert report.set_index("unique_id").loc["short", "short_history"]


def test_enforce_history_window_all_short_raises(params: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="no series left"):
        n.enforce_history_window(_frame("s", [1.0] * 5), params)


# ----------------------------------------------------------------------------- hierarchy
def test_build_hierarchy_disabled_is_flat(
    params: dict[str, Any], history: pd.DataFrame, source: Any
) -> None:
    out, tags, s_matrix = n.build_hierarchy(
        history.drop(columns="hier_level"), source.series_meta, params
    )
    assert (out["hier_level"] == "bottom").all()
    assert set(tags["hier_level"]) == {"bottom"}
    assert "state_id" in tags.columns
    assert s_matrix.empty


def test_build_hierarchy_enabled_builds_every_level(hier_data: dict[str, Any]) -> None:
    history, tags = hier_data["history"], hier_data["tags"]
    counts = tags.groupby("hier_level").size().to_dict()
    assert counts == {
        "total": 1,
        "state_id": 2,
        "state_id/store_id": 2,
        "state_id/store_id/dept_id": 2,
        "state_id/store_id/dept_id/item_id": 4,
    }
    assert set(history["unique_id"]) == set(tags["unique_id"])
    assert list(history.columns) == ["unique_id", "ds", "y", "hier_level", "promo"]
    assert hier_data["S"].shape == (11, 1 + 4)


# ----------------------------------------------------------------------------- future features
def test_build_future_features_complete(
    params: dict[str, Any], history: pd.DataFrame, source: Any
) -> None:
    fut = n.build_future_features(
        history, source.features, source.series_meta, pd.DataFrame(), params
    )
    assert (fut.groupby("unique_id").size() == 7).all()
    assert (fut["ds"] > history["ds"].max()).all()
    assert list(fut.columns) == ["unique_id", "ds", "promo"]


def test_build_future_features_incomplete_fails_loudly(
    params: dict[str, Any], history: pd.DataFrame, source: Any
) -> None:
    feats = source.features[source.features["ds"] < source.features["ds"].max()]
    with pytest.raises(ValueError, match="missing or incomplete"):
        n.build_future_features(history, feats, source.series_meta, pd.DataFrame(), params)


def test_build_future_features_skipped_when_univariate(
    params_univariate: dict[str, Any], history: pd.DataFrame, source: Any
) -> None:
    fut = n.build_future_features(
        history,
        source.features[["unique_id", "ds"]],
        source.series_meta,
        pd.DataFrame(),
        params_univariate,
    )
    assert fut.empty and list(fut.columns) == ["unique_id", "ds"]


def test_build_ingestion_report_merges_parts() -> None:
    trim = pd.DataFrame({"unique_id": ["a", "z"], "leading_zeros_trimmed": [2, 5]})
    gaps = pd.DataFrame({"unique_id": ["a"], "gaps_filled": [1]})
    hist = pd.DataFrame(
        {"unique_id": ["a"], "history_length": [40], "short_history": [False],
         "dropped_short_history": [False]}
    )  # fmt: skip
    resample = pd.DataFrame({"unique_id": ["a"], "partial_periods_dropped": [1]})
    report = n.build_ingestion_report(trim, gaps, resample, hist).set_index("unique_id")
    assert report.loc["a", "partial_periods_dropped"] == 1
    assert report.loc["z", "partial_periods_dropped"] == 0
    assert report.loc["a", "used"] and not report.loc["z", "used"]
    assert report.loc["z", "all_zero_removed"]
