"""Tourism Large (monthly, 304 bottom series, no features) via the Nixtla hierarchical archive.

``prepare_tourism`` is pure (tested offline with fake frames). ``load_tourism`` downloads the
archive once into ``data/01_raw/tourism`` and reuses it afterwards.

Bottom ids in the archive are ``<state><zone><region><purpose>`` codes, e.g. ``AAAHol`` = state
A, zone AA, region AAA, purpose Hol(iday). They are split into ``state, zone, region, purpose``
and renamed ``A/AA/AAA/Hol`` so ``hierarchicalforecast.aggregate`` rebuilds the same ids. The
archive's own aggregates are dropped: the pipeline rebuilds them from the bottom series.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict

from ml_pipelines.forecasting.datasets.base import SourceData

TOURISM_HIERARCHY = ["state", "zone", "region", "purpose"]
GROUP = "TourismLarge"


class TourismConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    download_url: str = "https://nixtla-public.s3.amazonaws.com/hierarchical-data/datasets.zip"
    start_date: str | None = None


def load_tourism(cfg: TourismConfig, raw_dir: Path) -> SourceData:
    from datasetsforecast.utils import download_file  # lazily: only needed for real runs

    folder = raw_dir / "hierarchical"
    if not (folder / GROUP).exists():
        download_file(directory=str(folder), source_url=cfg.download_url, decompress=True)
    agg = pd.read_csv(folder / GROUP / "agg_mat.csv", index_col=0)
    wide = pd.read_csv(folder / GROUP / "data.csv", index_col=0)
    return prepare_tourism(wide, list(agg.columns), cfg)


def prepare_tourism(wide: pd.DataFrame, bottom_ids: list[str], cfg: TourismConfig) -> SourceData:
    """``wide``: one row per month, one column per series (the archive's ``data.csv``)."""
    missing = sorted(set(bottom_ids) - set(wide.columns))
    if missing:
        raise ValueError(f"Tourism data is missing bottom series {missing[:5]}")
    long = (
        wide[bottom_ids]
        .rename_axis("ds")
        .reset_index()
        .melt(id_vars="ds", var_name="code", value_name="y")
    )
    long["ds"] = pd.to_datetime(long["ds"]).astype("datetime64[ns]")
    if cfg.start_date:
        long = long[long["ds"] >= pd.Timestamp(cfg.start_date)]

    codes = pd.Series(bottom_ids, name="code")
    meta = pd.DataFrame(
        {
            "state": codes.str[0],
            "zone": codes.str[:2],
            "region": codes.str[:3],
            "purpose": codes.str[3:],
        }
    )
    meta.insert(0, "unique_id", meta[TOURISM_HIERARCHY].agg("/".join, axis=1))
    new_ids = pd.Series(meta["unique_id"].to_numpy(), index=codes)
    long["unique_id"] = long["code"].map(new_ids)
    target = long[["unique_id", "ds", "y"]].astype({"y": float})
    return SourceData(
        target=target.sort_values(["unique_id", "ds"], ignore_index=True),
        features=target[["unique_id", "ds"]].sort_values(["unique_id", "ds"], ignore_index=True),
        series_meta=meta.sort_values("unique_id", ignore_index=True),
    )
