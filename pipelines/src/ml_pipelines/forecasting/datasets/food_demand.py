"""Kaggle Food Demand Forecasting data (weekly meal orders by fulfillment center).

The Kaggle archive is downloaded once into ``data/01_raw/food_demand``. The original test
partition has no actual ``num_orders``; the final training weeks are withheld from model fitting
so their covariates cover the forecast horizon. They are not currently scored: reported metrics
come from rolling-origin backtests.
"""

from __future__ import annotations

import logging
import urllib.request
import zipfile
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from ml_pipelines.forecasting.datasets.base import SourceData

FOOD_DEMAND_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/kannanaikkal/food-demand-forecasting"
)
FOOD_DEMAND_FEATURES = [
    "checkout_price",
    "base_price",
    "emailer_for_promotion",
    "homepage_featured",
    "op_area",
]

logger = logging.getLogger(__name__)


class FoodDemandConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    download_url: str = FOOD_DEMAND_URL
    n_centers: int = Field(default=10, ge=1)
    n_meals: int = Field(default=10, ge=1)
    selection: Literal["top_volume", "all"] = "top_volume"
    holdout_periods: int | Literal["auto"] = "auto"

    def resolve_holdout(self, horizon: int) -> int:
        if self.holdout_periods == "auto":
            return horizon
        if self.holdout_periods == 0:
            return 0
        if self.holdout_periods < horizon:
            raise ValueError(
                f"food_demand.holdout_periods={self.holdout_periods} is shorter than the "
                f"forecast horizon ({horizon}); use 'auto', 0 (forecast Kaggle weeks 146-155), "
                f"or a value >= {horizon}."
            )
        return self.holdout_periods


def load_food_demand(cfg: FoodDemandConfig, raw_dir: Path, horizon: int) -> SourceData:
    """Download/cache the Kaggle archive and convert its CSVs into pipeline frames."""
    folder = raw_dir / "food_demand"
    required = ["train.csv", "test.csv", "meal_info.csv", "fulfilment_center_info.csv"]
    if not all((folder / name).is_file() for name in required):
        folder.mkdir(parents=True, exist_ok=True)
        archive = raw_dir / "food_demand.zip"
        if not archive.is_file():
            raw_dir.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(cfg.download_url, archive)
        try:
            with zipfile.ZipFile(archive) as zipped:
                for name in required:
                    if name not in zipped.namelist():
                        raise ValueError(f"Kaggle food-demand archive is missing {name}")
                for name in required:
                    (folder / name).write_bytes(zipped.read(name))
        except (OSError, zipfile.BadZipFile):
            archive.unlink(missing_ok=True)
            raise

    train = pd.read_csv(folder / "train.csv")
    test = pd.read_csv(folder / "test.csv")
    meals = pd.read_csv(folder / "meal_info.csv")
    centers = pd.read_csv(folder / "fulfilment_center_info.csv")
    return prepare_food_demand(train, test, meals, centers, cfg, horizon)


def prepare_food_demand(
    train: pd.DataFrame,
    test: pd.DataFrame,
    meals: pd.DataFrame,
    centers: pd.DataFrame,
    cfg: FoodDemandConfig,
    horizon: int,
) -> SourceData:
    """Map Kaggle's train/test tables to weekly long-form target and known-future features."""
    required_train = {
        "week",
        "center_id",
        "meal_id",
        "checkout_price",
        "base_price",
        "emailer_for_promotion",
        "homepage_featured",
        "num_orders",
    }
    required_test = required_train - {"num_orders"}
    for label, frame, required in (
        ("train", train, required_train),
        ("test", test, required_test),
        ("meal_info", meals, {"meal_id", "category", "cuisine"}),
        ("fulfilment_center_info", centers, {"center_id", "region_code", "op_area"}),
    ):
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"food-demand {label}.csv is missing columns: {missing}")

    holdout = cfg.resolve_holdout(horizon)
    train = train.copy()
    test = test.copy()
    train["week"] = pd.to_numeric(train["week"], errors="raise").astype(int)
    test["week"] = pd.to_numeric(test["week"], errors="raise").astype(int)

    if cfg.selection == "top_volume":
        centers_keep = train.groupby("center_id")["num_orders"].sum().nlargest(cfg.n_centers).index
        meals_keep = train.groupby("meal_id")["num_orders"].sum().nlargest(cfg.n_meals).index
        train = train[train["center_id"].isin(centers_keep) & train["meal_id"].isin(meals_keep)]
        test = test[test["center_id"].isin(centers_keep) & test["meal_id"].isin(meals_keep)]
    if train.empty:
        raise ValueError("food-demand selection produced no training rows")

    last_train_week = int(train["week"].max())
    target_end_week = last_train_week - holdout
    if target_end_week < int(train["week"].min()):
        raise ValueError("food-demand holdout leaves no training history")

    joined = pd.concat(
        [train.drop(columns="num_orders"), test],
        ignore_index=True,
    ).drop_duplicates(["week", "center_id", "meal_id"], keep="last")
    joined = joined.merge(meals, on="meal_id", how="left", validate="many_to_one")
    joined = joined.merge(centers, on="center_id", how="left", validate="many_to_one")
    if joined[["category", "cuisine", "region_code", "op_area"]].isna().any().any():
        raise ValueError("food-demand metadata has missing meal or fulfillment-center mappings")

    # Kaggle provides week numbers, not calendar dates. Use a consistent Monday-anchored index;
    # all forecasting and backtesting is based on the weekly spacing, not the calendar year.
    joined["ds"] = pd.Timestamp("2013-01-07") + pd.to_timedelta((joined["week"] - 1) * 7, unit="D")
    joined["unique_id"] = (
        joined["region_code"].astype(str)
        + "/"
        + joined["center_id"].astype(str)
        + "/"
        + joined["meal_id"].astype(str)
    )
    # Kaggle omits center-meal-week rows for meals that were not offered. Complete each series'
    # feature calendar through the last available week: carry prices/area forward and treat an
    # absent promotion row as no promotion. Do not backfill prices from future observations.
    last_week = int(joined["week"].max())
    first_weeks = joined.groupby("unique_id")["week"].min()
    feature_grid = pd.DataFrame(
        [
            (uid, week)
            for uid, first_week in first_weeks.items()
            for week in range(int(first_week), last_week + 1)
        ],
        columns=["unique_id", "week"],
    )
    observed_features = joined[["unique_id", "week", *FOOD_DEMAND_FEATURES]].copy()
    for column in FOOD_DEMAND_FEATURES:
        numeric = pd.to_numeric(observed_features[column], errors="raise")
        observed_features[column] = numeric.astype(float)
    features = feature_grid.merge(
        observed_features, on=["unique_id", "week"], how="left", validate="one_to_one"
    ).sort_values(["unique_id", "week"], ignore_index=True)
    incomplete = features[FOOD_DEMAND_FEATURES].isna().any(axis="columns")
    forecast_start_week = target_end_week + 1
    forecast_end_week = forecast_start_week + horizon - 1
    history_gaps = incomplete & (features["week"] <= target_end_week)
    horizon_gaps = incomplete & features["week"].between(forecast_start_week, forecast_end_week)
    if incomplete.any():
        logger.info(
            "Filling %d missing food-demand feature rows across %d series "
            "(history: %d rows/%d series; forecast horizon: %d rows/%d series)",
            int(incomplete.sum()),
            int(features.loc[incomplete, "unique_id"].nunique()),
            int(history_gaps.sum()),
            int(features.loc[history_gaps, "unique_id"].nunique()),
            int(horizon_gaps.sum()),
            int(features.loc[horizon_gaps, "unique_id"].nunique()),
        )
    carry_forward = ["checkout_price", "base_price", "op_area"]
    features[carry_forward] = features.groupby("unique_id")[carry_forward].ffill()
    features[["emailer_for_promotion", "homepage_featured"]] = features[
        ["emailer_for_promotion", "homepage_featured"]
    ].fillna(0.0)
    if features[FOOD_DEMAND_FEATURES].isna().any().any():
        raise ValueError("food-demand features have no prior value to fill a missing week")
    features["ds"] = pd.Timestamp("2013-01-07") + pd.to_timedelta(
        (features["week"] - 1) * 7, unit="D"
    )
    features = features[["unique_id", "ds", *FOOD_DEMAND_FEATURES]]

    train_selected = train.merge(
        joined[["week", "center_id", "meal_id", "unique_id", "ds"]],
        on=["week", "center_id", "meal_id"],
        how="inner",
        validate="one_to_one",
    )
    target = train_selected.loc[
        train_selected["week"] <= target_end_week, ["unique_id", "ds", "num_orders"]
    ].rename(columns={"num_orders": "y"})
    target["y"] = pd.to_numeric(target["y"], errors="raise").astype(float)

    meta = joined[["unique_id", "region_code", "center_id", "meal_id"]].drop_duplicates()
    return SourceData(
        target=target.sort_values(["unique_id", "ds"], ignore_index=True),
        features=features.drop_duplicates(["unique_id", "ds"]).sort_values(
            ["unique_id", "ds"], ignore_index=True
        ),
        series_meta=meta.sort_values("unique_id", ignore_index=True),
    )
