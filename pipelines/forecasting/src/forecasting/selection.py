"""Champion selection per series, with a per-series fallback metric.

Consumes only the metrics table (no forecasting library imports).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from forecasting.columns import HIER_LEVEL, ID, MODEL
from forecasting.metrics.registry import get_metric

logger = logging.getLogger(__name__)


def _ranking_values(values: pd.Series, metric: str) -> pd.Series:
    direction = get_metric(metric).direction
    return values.abs() if direction == "abs_min" else values


def select_champions(
    metrics_by_window: pd.DataFrame, primary: str, tie_breaker: str
) -> pd.DataFrame:
    """Average metrics over windows and rank models per series.

    If the primary metric is undefined or infinite for any model of a series (e.g. MASE with a
    zero naive error), that whole series is ranked by the tie-breaker instead, so every model of
    the series is compared on the same metric. ``selection_metric`` records which one was used.
    """
    for metric in (primary, tie_breaker):
        if get_metric(metric).direction == "info":
            raise ValueError(f"metric {metric!r} is informational and cannot rank models")
    group = [ID, HIER_LEVEL, MODEL] if HIER_LEVEL in metrics_by_window else [ID, MODEL]
    numeric = metrics_by_window.select_dtypes("number").columns.difference(group)
    board = metrics_by_window.groupby(group, as_index=False)[list(numeric)].mean()
    board["n_windows"] = metrics_by_window.groupby(group).size().to_numpy()

    primary_ok = np.isfinite(board[primary].to_numpy(dtype=float))
    series_ok = pd.Series(primary_ok, index=board.index).groupby(board[ID]).transform("all")
    board["selection_metric"] = np.where(series_ok, primary, tie_breaker)

    prim = _ranking_values(board[primary], primary)
    tie = _ranking_values(board[tie_breaker], tie_breaker)
    score = np.where(series_ok, prim, tie)
    board["_score"] = np.where(np.isfinite(score), score, np.inf)
    board["_tie"] = np.where(np.isfinite(tie), tie, np.inf)
    board = board.sort_values([ID, "_score", "_tie", MODEL], ignore_index=True)
    board["rank"] = board.groupby(ID).cumcount() + 1
    board["is_champion"] = board["rank"] == 1
    board["selection_score"] = board.pop("_score")
    board = board.drop(columns="_tie")

    fallback = board.loc[board["is_champion"] & (board["selection_metric"] != primary), ID]
    if len(fallback):
        logger.warning(
            "%d series fell back from %s to %s for selection (primary undefined/infinite): %s",
            len(fallback),
            primary,
            tie_breaker,
            fallback.head(20).tolist(),
        )
    return board
