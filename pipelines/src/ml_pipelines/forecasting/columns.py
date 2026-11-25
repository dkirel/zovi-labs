"""Column names shared by every stage: the standard backend frame and the forecast contract.

This module imports no forecasting library, so metrics, selection and reporting can depend on it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml_pipelines.forecasting.config import OutputConfig

ID, DS, CUTOFF, MODEL, Y, YHAT = "unique_id", "ds", "cutoff", "model", "y", "yhat"
HIER_LEVEL = "hier_level"
RECONCILIATION_METHOD = "reconciliation_method"
BOTTOM_LEVEL = "bottom"
STANDARD_KEYS = [ID, DS, CUTOFF, MODEL, Y, YHAT]
FAILURE_COLUMNS = [ID, MODEL, "stage", "error"]


def _fmt(x: float) -> str:
    return f"{x:g}"


def quantile_col(q: float) -> str:
    """``0.1 -> "q10"``, ``0.025 -> "q2.5"``."""
    return f"q{_fmt(round(q * 100, 6))}"


def lo_col(level: float) -> str:
    return f"lo_{_fmt(level)}"


def hi_col(level: float) -> str:
    return f"hi_{_fmt(level)}"


def level_for_quantile(q: float) -> tuple[str, float] | None:
    """Map a quantile to the interval bound that equals it; ``None`` for the median.

    q < 0.5 is the lower bound of level ``100·(1−2q)``; q > 0.5 is the upper bound of level
    ``100·(2q−1)``. The median maps to ``yhat`` because both supported libraries produce
    intervals that are symmetric around the mean.
    """
    if np.isclose(q, 0.5):
        return None
    if q < 0.5:
        return "lo", round(100 * (1 - 2 * q), 6)
    return "hi", round(100 * (2 * q - 1), 6)


def required_levels(output: OutputConfig) -> list[float]:
    """Interval levels to request from a library: configured levels plus those implied by
    the quantiles."""
    levels = set(output.interval_levels)
    for q in output.quantiles:
        mapped = level_for_quantile(q)
        if mapped is not None:
            levels.add(mapped[1])
    return sorted(levels)


def interval_columns(output: OutputConfig) -> list[str]:
    cols: list[str] = []
    for lv in output.interval_levels:
        cols += [lo_col(lv), hi_col(lv)]
    return cols


def value_columns(output: OutputConfig) -> list[str]:
    """Configured uncertainty columns, in contract order: quantiles then intervals."""
    return [quantile_col(q) for q in output.quantiles] + interval_columns(output)


def standard_columns(output: OutputConfig) -> list[str]:
    return STANDARD_KEYS + value_columns(output)


def empty_failures() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in FAILURE_COLUMNS})
