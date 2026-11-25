import pandas as pd
import pandera.pandas as pa
import pytest

from ml_pipelines.forecasting.columns import (
    level_for_quantile,
    quantile_col,
    required_levels,
    standard_columns,
    value_columns,
)
from ml_pipelines.forecasting.config import OutputConfig
from ml_pipelines.forecasting.schemas import input_schema, on_frequency_grid


def test_quantile_and_interval_columns_come_from_config() -> None:
    out = OutputConfig(quantiles=[0.9, 0.1, 0.5], interval_levels=[95, 80])
    assert value_columns(out) == ["q10", "q50", "q90", "lo_80", "hi_80", "lo_95", "hi_95"]
    assert standard_columns(out)[:6] == ["unique_id", "ds", "cutoff", "model", "y", "yhat"]
    assert quantile_col(0.025) == "q2.5"


@pytest.mark.parametrize(
    ("q", "expected"),
    [(0.1, ("lo", 80.0)), (0.9, ("hi", 80.0)), (0.025, ("lo", 95.0)), (0.5, None)],
)
def test_level_for_quantile(q: float, expected: tuple[str, float] | None) -> None:
    assert level_for_quantile(q) == expected


def test_required_levels_union_of_quantiles_and_levels() -> None:
    out = OutputConfig(quantiles=[0.05, 0.5], interval_levels=[80])
    assert required_levels(out) == [80, 90]


def test_frequency_grid_daily_monthly_weekly() -> None:
    daily = pd.Series(pd.to_datetime(["2024-01-01 00:00", "2024-01-02 12:00"]))
    assert on_frequency_grid(daily, "D").tolist() == [True, False]
    monthly = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-15"]))
    assert on_frequency_grid(monthly, "MS").tolist() == [True, False]
    weekly = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02"]))  # 2024-01-01 is a Monday
    assert on_frequency_grid(weekly, "W-MON").tolist() == [True, False]


def test_input_schema_rejects_duplicates_and_off_grid() -> None:
    schema = input_schema([], "D")
    dupes = pd.DataFrame(
        {"unique_id": ["a", "a"], "ds": pd.to_datetime(["2024-01-01"] * 2), "y": [1.0, 2.0]}
    )
    with pytest.raises(pa.errors.SchemaErrors):
        schema.validate(dupes, lazy=True)
    off = pd.DataFrame({"unique_id": ["a"], "ds": pd.to_datetime(["2024-01-01 06:00"]), "y": [1.0]})
    with pytest.raises(pa.errors.SchemaErrors, match="grid"):
        schema.validate(off, lazy=True)


def test_input_schema_requires_declared_features() -> None:
    schema = input_schema(["promo"], "D", target=False)
    frame = pd.DataFrame({"unique_id": ["a"], "ds": pd.to_datetime(["2024-01-01"])})
    with pytest.raises(pa.errors.SchemaErrors, match="promo"):
        schema.validate(frame, lazy=True)
