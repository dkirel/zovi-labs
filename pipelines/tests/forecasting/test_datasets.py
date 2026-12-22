import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ml_pipelines.forecasting.config import RunConfig, loader_params
from ml_pipelines.forecasting.datasets.base import get_source
from ml_pipelines.forecasting.datasets.food_demand import FoodDemandConfig, prepare_food_demand
from ml_pipelines.forecasting.datasets.m5 import M5Config, prepare_m5
from ml_pipelines.forecasting.datasets.synthetic import HIERARCHY_COLUMNS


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
    data = get_source("synthetic")(loader_params(params, run), run, tmp_path)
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
    data = prepare_m5(y_df, x_df, s_df, cfg, horizon=10)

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
        y_df, x_df, s_df, M5Config(stores=["CA_1"], n_items=1, item_selection="random"), 7
    )
    assert data.series_meta.shape[0] == 1
    with pytest.raises(ValueError, match="no M5 series"):
        prepare_m5(y_df, x_df, s_df, M5Config(stores=["WI_9"]), 7)


def test_m5_holdout_auto_follows_horizon_and_must_cover_it() -> None:
    y_df, x_df, s_df = _fake_m5()
    data = prepare_m5(y_df, x_df, s_df, M5Config(stores=["CA_1"], n_items=1), horizon=12)
    assert data.target["ds"].max() == pd.Timestamp("2016-02-09") - pd.Timedelta(days=12)
    assert M5Config(holdout_periods=40).resolve_holdout(30) == 40
    with pytest.raises(ValueError, match="shorter than the horizon"):
        prepare_m5(y_df, x_df, s_df, M5Config(holdout_periods=5), horizon=30)


def test_m5_source_passes_horizon_to_loader(
    params: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The registered m5 source reads the cache via datasetsforecast (stubbed: no network)."""
    import datasetsforecast.m5 as dsf_m5

    calls: list[str] = []

    def fake_load(directory: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        calls.append(directory)
        return _fake_m5()

    monkeypatch.setattr(dsf_m5.M5, "load", staticmethod(fake_load))
    (tmp_path / "m5" / "m5" / "datasets").mkdir(parents=True)  # cached: no download
    run = RunConfig.from_params({**params, "dataset": "m5"})
    data = get_source("m5")({"stores": ["CA_1"], "n_items": 1}, run, tmp_path)
    assert calls == [str(tmp_path / "m5")]
    assert data.target["ds"].max() == pd.Timestamp("2016-02-09") - pd.Timedelta(days=7)


def test_load_m5_downloads_from_configured_url_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import datasetsforecast.m5 as dsf_m5
    import datasetsforecast.utils as dsf_utils

    from ml_pipelines.forecasting.datasets.m5 import load_m5

    downloads: list[tuple[str, str]] = []

    def fake_download(directory: str, source_url: str, decompress: bool) -> None:
        downloads.append((directory, source_url))
        Path(directory).mkdir(parents=True)

    monkeypatch.setattr(dsf_utils, "download_file", fake_download)
    monkeypatch.setattr(dsf_m5.M5, "load", staticmethod(lambda directory: _fake_m5()))
    cfg = M5Config(stores=["CA_1"], n_items=1, download_url="https://mirror.example/m5.zip")

    load_m5(cfg, tmp_path, horizon=7)
    load_m5(cfg, tmp_path, horizon=7)  # cache present: no second download

    assert downloads == [(str(tmp_path / "m5" / "datasets"), "https://mirror.example/m5.zip")]


# ----------------------------------------------------------------------------- tourism (offline)
def _fake_tourism() -> tuple[pd.DataFrame, list[str]]:
    bottom = ["AAAHol", "AAABus", "ABAHol", "BAAVis"]
    months = pd.date_range("1998-01-01", periods=6, freq="MS").strftime("%Y-%m-%d")
    wide = pd.DataFrame({c: np.arange(6.0) + i for i, c in enumerate(bottom)}, index=months)
    wide["TotalAll"] = wide[bottom].sum(axis=1)  # archive aggregates are ignored
    return wide, bottom


def test_prepare_tourism_ids_and_meta() -> None:
    from ml_pipelines.forecasting.datasets.tourism import TourismConfig, prepare_tourism

    wide, bottom = _fake_tourism()
    data = prepare_tourism(wide, bottom, TourismConfig())
    assert sorted(data.series_meta["unique_id"]) == [
        "A/AA/AAA/Bus",
        "A/AA/AAA/Hol",
        "A/AB/ABA/Hol",
        "B/BA/BAA/Vis",
    ]
    row = data.series_meta.set_index("unique_id").loc["A/AB/ABA/Hol"]
    assert (row["state"], row["zone"], row["region"], row["purpose"]) == ("A", "AB", "ABA", "Hol")
    assert len(data.target) == 4 * 6 and data.target["y"].dtype == float
    assert list(data.features.columns) == ["unique_id", "ds"]  # no features
    late = prepare_tourism(wide, bottom, TourismConfig(start_date="1998-03-01"))
    assert late.target["ds"].min() == pd.Timestamp("1998-03-01")
    with pytest.raises(ValueError, match="missing bottom series"):
        prepare_tourism(wide, [*bottom, "ZZZHol"], TourismConfig())


def test_tourism_source_downloads_once(
    params: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import datasetsforecast.utils as dsf_utils

    wide, bottom = _fake_tourism()
    downloads: list[str] = []

    def fake_download(directory: str, source_url: str, decompress: bool) -> None:
        downloads.append(source_url)
        folder = Path(directory) / "TourismLarge"
        folder.mkdir(parents=True)
        pd.DataFrame(np.eye(4), index=bottom, columns=bottom).to_csv(folder / "agg_mat.csv")
        wide.to_csv(folder / "data.csv")

    monkeypatch.setattr(dsf_utils, "download_file", fake_download)
    tour = {**params, "dataset": "tourism", "frequency": "monthly"}
    run = RunConfig.from_params(tour)
    source = get_source("tourism")
    source(loader_params(tour, run), run, tmp_path)
    data = source(loader_params(tour, run), run, tmp_path)  # cached: no second download
    assert downloads == ["https://nixtla-public.s3.amazonaws.com/hierarchical-data/datasets.zip"]
    assert data.series_meta.shape[0] == 4


def test_m5_holdout_zero_disables_it() -> None:
    y_df, x_df, s_df = _fake_m5()
    data = prepare_m5(y_df, x_df, s_df, M5Config(stores=["CA_1"], n_items=1, holdout_periods=0), 30)
    assert data.target["ds"].max() == pd.Timestamp("2016-02-09")
    assert M5Config(holdout_periods=0).resolve_holdout(30) == 0


# ----------------------------------------------------------------------------- food demand
def _food_demand_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.DataFrame(
        [
            (week, center, meal, 10.0 + week, 12.0, int(week % 2 == 0), 0, 100 + week)
            for week in range(1, 7)
            for center, meal in [(11, 1885), (11, 1993), (13, 1885)]
        ],
        columns=[
            "week",
            "center_id",
            "meal_id",
            "checkout_price",
            "base_price",
            "emailer_for_promotion",
            "homepage_featured",
            "num_orders",
        ],
    )
    test = pd.DataFrame(
        [
            (week, center, meal, 20.0, 21.0, 0, 1)
            for week in range(7, 9)
            for center, meal in [(11, 1885), (11, 1993), (13, 1885)]
        ],
        columns=[
            "week",
            "center_id",
            "meal_id",
            "checkout_price",
            "base_price",
            "emailer_for_promotion",
            "homepage_featured",
        ],
    )
    meals = pd.DataFrame(
        [(1885, "Beverages", "Thai"), (1993, "Rice", "Indian")],
        columns=["meal_id", "category", "cuisine"],
    )
    centers = pd.DataFrame(
        [(11, 56, 3.7), (13, 34, 5.1)],
        columns=["center_id", "region_code", "op_area"],
    )
    return train, test, meals, centers


def test_prepare_food_demand_features_holdout_and_hierarchy() -> None:
    train, test, meals, centers = _food_demand_frames()
    data = prepare_food_demand(
        train, test, meals, centers, FoodDemandConfig(selection="all"), horizon=2
    )

    assert data.series_meta.shape[0] == 3
    assert set(data.series_meta.columns) == {"unique_id", "region_code", "center_id", "meal_id"}
    assert data.target["ds"].max() == pd.Timestamp("2013-01-28")  # weeks 1-4; weeks 5-6 held out
    assert data.features["ds"].max() == pd.Timestamp("2013-02-25")  # Kaggle test weeks 7-8
    assert set(data.features.columns) == {
        "unique_id",
        "ds",
        "checkout_price",
        "base_price",
        "emailer_for_promotion",
        "homepage_featured",
        "op_area",
    }
    assert set(data.series_meta["unique_id"]) == {"56/11/1885", "56/11/1993", "34/13/1885"}
    assert (data.target["y"] >= 0).all()


def test_food_demand_holdout_zero_and_top_volume_selection() -> None:
    train, test, meals, centers = _food_demand_frames()
    data = prepare_food_demand(
        train,
        test,
        meals,
        centers,
        FoodDemandConfig(n_centers=1, n_meals=1, holdout_periods=0),
        horizon=2,
    )
    assert data.series_meta.shape[0] == 1
    assert data.target["ds"].max() == pd.Timestamp("2013-02-11")
    assert FoodDemandConfig(holdout_periods=0).resolve_holdout(10) == 0
    with pytest.raises(ValueError, match="shorter than the forecast horizon"):
        FoodDemandConfig(holdout_periods=1).resolve_holdout(2)


def test_food_demand_fills_missing_weeks_in_future_features(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="ml_pipelines.forecasting.datasets.food_demand")
    train, test, meals, centers = _food_demand_frames()
    train = train.loc[
        ~((train["week"] == 6) & (train["center_id"] == 11) & (train["meal_id"] == 1885))
    ]

    data = prepare_food_demand(
        train, test, meals, centers, FoodDemandConfig(selection="all"), horizon=2
    )

    missing_week = data.features.loc[
        (data.features["unique_id"] == "56/11/1885")
        & (data.features["ds"] == pd.Timestamp("2013-02-11"))
    ].iloc[0]
    assert missing_week["checkout_price"] == 15.0
    assert missing_week["base_price"] == 12.0
    assert missing_week["emailer_for_promotion"] == 0.0
    assert missing_week["homepage_featured"] == 0.0
    assert missing_week["op_area"] == 3.7
    assert "forecast horizon: 1 rows/1 series" in caplog.text
