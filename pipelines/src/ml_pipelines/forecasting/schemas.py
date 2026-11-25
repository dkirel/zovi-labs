"""Pandera schemas: raw inputs, the standard backend frame and the forecast contract."""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
from pandas.tseries.frequencies import to_offset
from pandas.tseries.offsets import Tick

from ml_pipelines.forecasting.columns import (
    CUTOFF,
    DS,
    HIER_LEVEL,
    ID,
    MODEL,
    RECONCILIATION_METHOD,
    YHAT,
    value_columns,
)
from ml_pipelines.forecasting.config import OutputConfig

CONTRACT_KEY_COLUMNS = [ID, DS, HIER_LEVEL, MODEL, RECONCILIATION_METHOD, "is_champion", "rank"]
CONTRACT_TRAILING_COLUMNS = ["forecast_origin", "frequency", "dataset", "contract_version"]


def on_frequency_grid(ds: pd.Series, freq: str) -> pd.Series:
    """Element-wise check that timestamps sit on the ``freq`` grid (vectorized)."""
    offset = to_offset(freq)
    if isinstance(offset, Tick):
        return pd.Series(ds.astype("int64") % offset.nanos == 0, index=ds.index)
    # Anchored offsets (MS, W-MON, ...): midnight, and rolling forward is a no-op.
    rolled = ds + offset * 0  # pyright: ignore[reportOperatorIssue]
    return (ds == ds.dt.normalize()) & (rolled == ds)


def input_schema(feature_names: list[str], freq: str, *, target: bool = True) -> pa.DataFrameSchema:
    """Raw target (``target=True``) or feature frame, before gap filling."""
    columns: dict[str, pa.Column] = {
        ID: pa.Column(str, nullable=False),
        DS: pa.Column(
            "datetime64[ns]",
            nullable=False,
            checks=pa.Check(
                lambda s: on_frequency_grid(s, freq),
                error=f"timestamps must be on the {freq!r} grid",
            ),
        ),
    }
    if target:
        columns["y"] = pa.Column(float, nullable=True, coerce=True)
    for name in feature_names:
        columns[name] = pa.Column(float, nullable=True, coerce=True, required=True)
    return pa.DataFrameSchema(
        columns,
        unique=[ID, DS],
        report_duplicates="exclude_first",
        strict=False,
        coerce=False,
    )


def standard_frame_schema(output: OutputConfig, *, forecast: bool) -> pa.DataFrameSchema:
    """The frame every ``ForecastBackend`` returns."""
    columns: dict[str, pa.Column] = {
        ID: pa.Column(str),
        DS: pa.Column("datetime64[ns]"),
        CUTOFF: pa.Column(
            "datetime64[ns]",
            nullable=True,
            checks=pa.Check(lambda s: s.isna().all()) if forecast else None,
        ),
        MODEL: pa.Column(str),
        "y": pa.Column(
            float, nullable=True, checks=pa.Check(lambda s: s.isna().all()) if forecast else None
        ),
        YHAT: pa.Column(float, nullable=False),
    }
    for col in value_columns(output):
        columns[col] = pa.Column(float, nullable=False)
    return pa.DataFrameSchema(columns, strict=True, ordered=True, unique=[ID, DS, CUTOFF, MODEL])


def contract_schema(output: OutputConfig) -> pa.DataFrameSchema:
    """The forecast output contract consumed by downstream pipelines (see README)."""
    columns: dict[str, pa.Column] = {
        ID: pa.Column(str),
        DS: pa.Column("datetime64[ns]"),
        HIER_LEVEL: pa.Column(str),
        MODEL: pa.Column(str),
        RECONCILIATION_METHOD: pa.Column(str),
        "is_champion": pa.Column(bool),
        "rank": pa.Column("int64", checks=pa.Check.ge(1)),
        YHAT: pa.Column(float),
    }
    for col in value_columns(output):
        columns[col] = pa.Column(float)
    columns.update(
        {
            "forecast_origin": pa.Column("datetime64[ns]"),
            "frequency": pa.Column(str),
            "dataset": pa.Column(str),
            "contract_version": pa.Column(str),
        }
    )
    return pa.DataFrameSchema(
        columns,
        strict=True,
        ordered=True,
        unique=[ID, DS, HIER_LEVEL, MODEL, RECONCILIATION_METHOD],
        checks=pa.Check(
            lambda df: df.groupby([ID, DS])["is_champion"].sum().eq(1).all(),
            error="exactly one is_champion row per unique_id and ds",
        ),
    )
