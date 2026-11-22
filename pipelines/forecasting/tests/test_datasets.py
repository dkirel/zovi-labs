from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from forecasting.config import RunConfig
from forecasting.datasets.base import get_source
from forecasting.datasets.m5 import M5Config, prepare_m5
from forecasting.datasets.synthetic import HIERARCHY_COLUMNS


# ----------------------------------------------------------------------------- synthetic
def test_synthetic_shapes_and_feature_horizon(synthetic_fn: Any) -> None:
    data = synthetic_fn()
    n = 1 * 2 * 1 * 3
    assert data.series_meta.shape[0] == n
    assert set(data.series_meta.columns) == {"unique_id", *HIERARCHY_COLUMNS}
    assert len(data.target) == n * 120
    # features cover history + 7-step horizon
    assert len(data.features) == n * (120 + 7)
    assert data.features["ds"].max() > data.target["ds"].max()
    assert (data.target["y"] >= 0).all()
    ids = data.series_meta["unique_id"]
    assert (ids == data.series_meta[HIERARCHY_COLUMNS].agg("/".join, axis=1)).all()


def test_synthetic_is_reproducible(synthetic_fn: Any) -> None:
    pd.testing.assert_frame_equal(synthetic_fn().target, synthetic_fn().target)


def test_synthetic_without_feature(synthetic_fn: Any) -> None:
    data = synthetic_fn(with_promo=False)
    assert list(data.features.columns) == ["unique_id", "ds"]


def test_synthetic_leading_zeros_intermittency_and_gaps(synthetic_fn: Any) -> None:
    data = synthetic_fn(
        leading_zeros_share=1.0,
        leading_zeros_max=10,
        intermittent_share=1.0,
        intermittent_occurrence=0.3,
        missing_rate=0.05,
    )
    first = data.target.sort_values("ds").groupby("unique_id")["y"].first()
    assert (first == 0).any()
    assert (data.target["y"] == 0).mean() > 0.5
    assert len(data.target) < 6 * 120  # some rows dropped as gaps


# ----------------------------------------------------------------------------- sources
def test_get_source_synthetic_and_unknown(params: dict[str, Any], tmp_path: Path) -> None:
    run = RunConfig.from_params(params)
    data = get_source("synthetic")(params["datasets"]["synthetic"], run, tmp_path)
    assert not data.target.empty
    with pytest.raises(ValueError, match="unknown dataset"):
        get_source("nope")


def test_favorita_is_a_stub(params: dict[str, Any], tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError, match="Favorita"):
        get_source("favorita")({}, RunConfig.from_params(params), tmp_path)


# ----------------------------------------------------------------------------- m5 (offline)
def _fake_m5() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Frames shaped like ``datasetsforecast.M5.load`` output."""
    dates = pd.date_range("2016-01-01", periods=40, freq="D")
    rows = [
        ("FOODS_1_001_CA_1", "FOODS_1_001", "FOODS_1", "FOODS", "CA_1", "CA", 5.0),
        ("FOODS_1_002_CA_1", "FOODS_1_002", "FOODS_1", "FOODS", "CA_1", "CA", 1.0),
        ("FOODS_1_001_TX_1", "FOODS_1_001", "FOODS_1", "FOODS", "TX_1", "TX", 3.0),
        ("HOBBIES_1_001_CA_1", "HOBBIES_1_001", "HOBBIES_1", "HOBBIES", "CA_1", "CA", 9.0),
    ]
    s_df = pd.DataFrame(
        [r[:6] for r in rows],
        columns=["unique_id", "item_id", "dept_id", "cat_id", "store_id", "state_id"],
    )
    y_df = pd.concat(
        [pd.DataFrame({"unique_id": r[0], "ds": dates, "y": r[6]}) for r in rows],
        ignore_index=True,
    )
    events = np.array(["nan"] * 40, dtype=object)
    events[3] = "Sporting"
    x_df = pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": r[0],
                    "ds": dates,
                    "event_name_1": events,
                    "event_type_1": events,
                    "event_name_2": "nan",
                    "event_type_2": "nan",
                    "snap_CA": (np.arange(40) % 2).astype(np.uint8),
                    "snap_TX": np.ones(40, dtype=np.uint8),
                    "snap_WI": np.zeros(40, dtype=np.uint8),
                    "sell_price": np.float32(2.5),
                }
            )
            for r in rows
        ],
        ignore_index=True,
    )
    return y_df, x_df, s_df


def test_prepare_m5_subset_features_and_holdout() -> None:
    y_df, x_df, s_df = _fake_m5()
    cfg = M5Config(category="FOODS", stores=["CA_1", "TX_1"], n_items=1, holdout_periods=10)
    data = prepare_m5(y_df, x_df, s_df, cfg)

    # top-volume item FOODS_1_001 in both stores; HOBBIES and FOODS_1_002 excluded
    assert sorted(data.series_meta["unique_id"]) == [
        "CA/CA_1/FOODS_1/FOODS_1_001",
        "TX/TX_1/FOODS_1/FOODS_1_001",
    ]
    assert data.target["ds"].max() == pd.Timestamp("2016-01-30")  # 40 days - 10 holdout
    assert data.features["ds"].max() == pd.Timestamp("2016-02-09")  # features cover holdout
    assert list(data.features.columns) == ["unique_id", "ds", "sell_price", "snap", "event_flag"]

    ca = data.features[data.features["unique_id"].str.startswith("CA/")]
    tx = data.features[data.features["unique_id"].str.startswith("TX/")]
    assert ca["snap"].tolist()[:4] == [0.0, 1.0, 0.0, 1.0]  # snap_CA for CA series
    assert (tx["snap"] == 1.0).all()  # snap_TX for TX series
    assert ca["event_flag"].sum() == 1.0
    assert (data.features["sell_price"] == 2.5).all()


def test_prepare_m5_random_selection_and_empty_subset() -> None:
    y_df, x_df, s_df = _fake_m5()
    data = prepare_m5(
        y_df, x_df, s_df, M5Config(stores=["CA_1"], n_items=1, item_selection="random")
    )
    assert data.series_meta.shape[0] == 1
    with pytest.raises(ValueError, match="no M5 series"):
        prepare_m5(y_df, x_df, s_df, M5Config(stores=["WI_9"]))
