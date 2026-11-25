"""M5 daily subset via ``datasetsforecast`` (no Kaggle account needed); rolled up to monthly by
the ingestion pipeline when ``frequency=monthly``.

``prepare_m5`` is pure (tested offline with fake frames). ``load_m5`` downloads once into
``data/01_raw/m5`` and reuses the cache afterwards.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from ml_pipelines.forecasting.datasets.base import SourceData

M5_HIERARCHY = ["state_id", "store_id", "dept_id", "item_id"]
M5_FEATURES = ["sell_price", "snap", "event_flag"]


class M5Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: str = "FOODS"
    stores: list[str] = Field(default_factory=lambda: ["CA_1", "CA_2", "TX_1", "WI_1"])
    n_items: int = Field(default=25, ge=1)
    item_selection: Literal["top_volume", "random"] = "top_volume"
    seed: int = 42
    start_date: str | None = None
    download_url: str = "https://raw.githubusercontent.com/Nixtla/m5-forecasts/main/datasets/m5.zip"
    holdout_periods: int | Literal["auto"] = Field(
        default="auto",
        description=(
            "days cut from the end of the target so real future features cover the horizon; "
            "'auto' = the horizon. 0 disables it (univariate runs); otherwise it must be at "
            "least the horizon."
        ),
    )

    def resolve_holdout(self, horizon: int) -> int:
        """Holdout length for ``horizon``; fails if future features couldn't cover it.

        M5 has 28 days of calendar and prices past the last sales day, so the target must end
        at least ``horizon - 28`` days early; holding out the full horizon keeps it simple and
        leaves those days as genuine unseen actuals.
        """
        if self.holdout_periods == "auto":
            return horizon
        if 0 < self.holdout_periods < horizon:
            raise ValueError(
                f"m5.holdout_periods={self.holdout_periods} is shorter than the horizon "
                f"({horizon}); future features would not cover the horizon. Use 'auto' or a "
                f"value >= {horizon} (or 0 to disable the holdout for univariate runs)."
            )
        return self.holdout_periods


def load_m5(cfg: M5Config, raw_dir: Path, horizon: int) -> SourceData:
    # imported lazily: only needed for real runs
    from datasetsforecast.m5 import M5
    from datasetsforecast.utils import download_file

    raw_dir.mkdir(parents=True, exist_ok=True)
    files = raw_dir / "m5" / "datasets"
    if not files.exists():  # same layout datasetsforecast expects; it then skips its download
        download_file(directory=str(files), source_url=cfg.download_url, decompress=True)
    y_df, x_df, s_df = M5.load(directory=str(raw_dir))
    return prepare_m5(y_df, x_df, s_df, cfg, horizon)


def prepare_m5(
    y_df: pd.DataFrame, x_df: pd.DataFrame, s_df: pd.DataFrame, cfg: M5Config, horizon: int
) -> SourceData:
    """Select the subset, map features, and rename ids to ``state/store/dept/item``."""
    holdout = cfg.resolve_holdout(horizon)
    meta = s_df.astype({c: str for c in ["unique_id", "cat_id", *M5_HIERARCHY]})
    meta = meta[(meta["cat_id"] == cfg.category) & meta["store_id"].isin(cfg.stores)]
    if meta.empty:
        raise ValueError(f"no M5 series for category={cfg.category!r}, stores={cfg.stores}")

    y = y_df.astype({"unique_id": str})
    y = y[y["unique_id"].isin(meta["unique_id"]) & y["y"].notna()]
    items = _select_items(y.merge(meta[["unique_id", "item_id"]], on="unique_id"), cfg)
    meta = meta[meta["item_id"].isin(items)]
    ids = meta["unique_id"]

    y = y[y["unique_id"].isin(ids)].copy()
    y["ds"] = pd.to_datetime(y["ds"])
    if cfg.start_date:
        y = y[y["ds"] >= pd.Timestamp(cfg.start_date)]
    if holdout:
        last = y["ds"].max() - pd.Timedelta(days=holdout)
        y = y[y["ds"] <= last]

    x = x_df.astype({"unique_id": str})
    x = x[x["unique_id"].isin(ids)].merge(meta[["unique_id", "state_id"]], on="unique_id")
    x["ds"] = pd.to_datetime(x["ds"])
    if cfg.start_date:
        x = x[x["ds"] >= pd.Timestamp(cfg.start_date)]
    features = pd.DataFrame(
        {
            "unique_id": x["unique_id"].to_numpy(),
            "ds": x["ds"].to_numpy(),
            "sell_price": x["sell_price"].astype(float).to_numpy(),
            "snap": _snap_for_state(x),
            "event_flag": (_has_event(x["event_type_1"]) | _has_event(x["event_type_2"])).astype(
                float
            ),
        }
    )

    new_ids = meta.set_index("unique_id")[M5_HIERARCHY].agg("/".join, axis=1)
    y["unique_id"] = y["unique_id"].map(new_ids)
    features["unique_id"] = features["unique_id"].map(new_ids)
    out_meta = meta[M5_HIERARCHY].copy()
    out_meta.insert(0, "unique_id", meta["unique_id"].map(new_ids).to_numpy())
    return SourceData(
        target=y[["unique_id", "ds", "y"]].astype({"y": float}).reset_index(drop=True),
        features=features.sort_values(["unique_id", "ds"], ignore_index=True),
        series_meta=out_meta.reset_index(drop=True),
    )


def _select_items(y: pd.DataFrame, cfg: M5Config) -> list[str]:
    volume = y.groupby("item_id")["y"].sum().sort_values(ascending=False)
    if cfg.item_selection == "top_volume":
        return volume.index[: cfg.n_items].tolist()
    rng = np.random.default_rng(cfg.seed)
    n = min(cfg.n_items, len(volume))
    return sorted(rng.choice(volume.index.to_numpy(), size=n, replace=False).tolist())


def _snap_for_state(x: pd.DataFrame) -> np.ndarray:
    """``snap_CA``/``snap_TX``/``snap_WI`` -> one ``snap`` column for the series' own state."""
    states = x["state_id"].to_numpy()
    snap = np.zeros(len(x))
    for state in np.unique(states):  # three states, not series
        col = f"snap_{state}"
        if col in x:
            mask = states == state
            snap[mask] = x[col].to_numpy(dtype=float)[mask]
    return snap


def _has_event(col: pd.Series) -> pd.Series:
    s = col.astype("string")
    return s.notna() & (s != "nan") & (s != "")
