"""Champion selection per series, with a per-series fallback metric.

Consumes only the metrics table (no forecasting library imports).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ml_pipelines.forecasting.columns import HIER_LEVEL, ID, MODEL
from ml_pipelines.forecasting.metrics.registry import get_metric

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


def rank_available(pairs: pd.DataFrame, leaderboard: pd.DataFrame) -> pd.DataFrame:
    """Re-rank the models that actually produced output (``pairs``: ``unique_id, model``).

    Keeps the backtest order; models without a backtest rank go last. Returns
    ``unique_id, model, rank, backtest_rank`` where rank 1 is the champion to use: if the
    backtest champion produced no output, the next-best model is promoted.
    """
    out = pairs[[ID, MODEL]].drop_duplicates()
    out = out.merge(
        leaderboard[[ID, MODEL, "rank"]].rename(columns={"rank": "backtest_rank"}),
        on=[ID, MODEL],
        how="left",
    )
    out["_r"] = out["backtest_rank"].fillna(np.inf)
    out = out.sort_values([ID, "_r", MODEL], ignore_index=True)
    out["rank"] = (out.groupby(ID).cumcount() + 1).astype("int64")
    return out.drop(columns="_r")


def rank_reconciliation_methods(
    metrics: pd.DataFrame,
    primary: str,
    tie_breaker: str,
    selection_level: str,
    *,
    method_col: str = "reconciliation_method",
    all_levels: str = "all",
    baseline: str = "none",
) -> pd.DataFrame:
    """Leaderboard of reconciliation methods per hierarchy level (plus ``all`` levels).

    ``metrics``: one row per node × method × window. Metrics are averaged over every node and
    window of a level (finite values only, so a node with undefined MASE doesn't poison the
    mean). Within a level methods are ranked by the primary metric, or by the tie-breaker when
    the primary is undefined for any method. ``gain_vs_none`` compares each method's selection
    metric with the unreconciled base forecasts; ``is_selected`` marks the best method at
    ``selection_level``.
    """
    for metric in (primary, tie_breaker):
        if get_metric(metric).direction == "info":
            raise ValueError(f"metric {metric!r} is informational and cannot rank methods")
    numeric = [c for c in metrics.select_dtypes("number").columns if c not in ("window",)]
    finite = metrics[numeric].where(np.isfinite(metrics[numeric]))
    frame = pd.concat([metrics[[HIER_LEVEL, method_col]], finite], axis=1)
    per_level = frame.groupby([HIER_LEVEL, method_col], as_index=False)[numeric].mean()
    overall = frame.groupby(method_col, as_index=False)[numeric].mean()
    overall.insert(0, HIER_LEVEL, all_levels)
    counts = (
        metrics.groupby([HIER_LEVEL, method_col])[ID].nunique().rename("n_series").reset_index()
    )
    all_counts = metrics.groupby(method_col)[ID].nunique().rename("n_series").reset_index()
    all_counts.insert(0, HIER_LEVEL, all_levels)
    board = pd.concat([per_level, overall], ignore_index=True).merge(
        pd.concat([counts, all_counts], ignore_index=True), on=[HIER_LEVEL, method_col]
    )

    prim_ok = board.groupby(HIER_LEVEL)[primary].transform(lambda s: bool(np.isfinite(s).all()))
    board["selection_metric"] = np.where(prim_ok, primary, tie_breaker)
    prim = _ranking_values(board[primary], primary)
    tie = _ranking_values(board[tie_breaker], tie_breaker)
    score = np.where(prim_ok, prim, tie)
    board["selection_score"] = np.where(np.isfinite(score), score, np.inf)
    board["_tie"] = np.where(np.isfinite(tie), tie, np.inf)
    board = board.sort_values(
        [HIER_LEVEL, "selection_score", "_tie", method_col], ignore_index=True
    )
    board["rank"] = (board.groupby(HIER_LEVEL).cumcount() + 1).astype("int64")
    board["is_best"] = board["rank"] == 1
    base = board.loc[board[method_col] == baseline, [HIER_LEVEL, "selection_score"]].rename(
        columns={"selection_score": "_base"}
    )
    board = board.merge(base, on=HIER_LEVEL, how="left")
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = 1 - board["selection_score"] / board["_base"]
    board["gain_vs_none"] = np.where(np.isfinite(gain) & (board["_base"] > 0), gain, np.nan)
    board["is_selected"] = board["is_best"] & (board[HIER_LEVEL] == selection_level)
    return board.drop(columns=["_tie", "_base"])


def champion_frames(
    forecasts: pd.DataFrame, fitted: pd.DataFrame, leaderboard: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each node's champion rows of ``forecasts`` and ``fitted`` (standard / fitted frames).

    The champion is the best-ranked model that produced a forecast (:func:`rank_available`).
    """
    ranks = rank_available(forecasts[[ID, MODEL]], leaderboard)
    champs = ranks.loc[ranks["rank"] == 1, [ID, MODEL]]
    fc = forecasts.merge(champs, on=[ID, MODEL])
    fit = fitted.merge(champs, on=[ID, MODEL]) if not fitted.empty else fitted
    return fc, fit


def selected_method(
    reconciliation_leaderboard: pd.DataFrame,
    *,
    method_col: str = "reconciliation_method",
    baseline: str = "none",
) -> str:
    """The reconciliation method chosen for the forecasts (``none`` when nothing was selected)."""
    board = reconciliation_leaderboard
    if board.empty or "is_selected" not in board:
        return baseline
    chosen = board.loc[board["is_selected"].astype(bool), method_col]
    return str(chosen.iloc[0]) if len(chosen) else baseline
