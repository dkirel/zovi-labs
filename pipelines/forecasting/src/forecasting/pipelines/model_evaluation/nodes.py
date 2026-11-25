"""Rolling-origin backtests, metrics per window, and the per-series leaderboard."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from forecasting.columns import CUTOFF, DS, HIER_LEVEL, ID, MODEL, Y, empty_failures
from forecasting.config import RunConfig
from forecasting.metrics.registry import MetricContext, compute_metric_table, seasonal_naive_scale
from forecasting.models.base import empty_standard
from forecasting.models.registry import build_backends
from forecasting.selection import select_champions

logger = logging.getLogger(__name__)


def split_exog(history: pd.DataFrame, run: RunConfig) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Target frame and (only when features are used) the exogenous frame."""
    target = history[[ID, DS, Y]]
    if not run.has_features:
        return target, None
    return target, history[[ID, DS, *run.feature_names]]


def run_backtests(
    history: pd.DataFrame, parameters: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One ``cross_validate`` call per library over all series and models."""
    run = RunConfig.from_params(parameters)
    target, exog = split_exog(history, run)
    bt = run.frequency.backtest
    frames, failures = [], []
    for backend in build_backends(run):
        logger.info(
            "Backtesting %s models %s (h=%d, windows=%d, step=%d, exog=%s)",
            backend.name,
            [s.name for s in run.active_models if s.backend == backend.name],
            run.frequency.horizon,
            bt.n_windows,
            bt.step_size,
            exog is not None,
        )
        frames.append(
            backend.cross_validate(
                target, run.frequency.horizon, bt.n_windows, X=exog, step_size=bt.step_size
            )
        )
        failures.append(backend.failures)
    preds = pd.concat(frames, ignore_index=True) if frames else empty_standard(run.output)
    fails = pd.concat([f for f in failures if not f.empty] or [empty_failures()], ignore_index=True)
    levels = history[[ID, HIER_LEVEL]].drop_duplicates()
    preds = preds.merge(levels, on=ID, how="left")
    return preds, fails


def compute_metrics(
    backtest_forecasts: pd.DataFrame, history: pd.DataFrame, parameters: dict[str, Any]
) -> pd.DataFrame:
    """Every enabled metric per series × model × window."""
    run = RunConfig.from_params(parameters)
    scale = seasonal_naive_scale(history, backtest_forecasts, run.frequency.season_length)
    ctx = MetricContext(output=run.output, scale=scale)
    table = compute_metric_table(backtest_forecasts, run.metrics.enabled, ctx)
    table["window"] = table.groupby([ID, MODEL])[CUTOFF].rank(method="dense").astype("int64")
    levels = backtest_forecasts[[ID, HIER_LEVEL]].drop_duplicates()
    table = levels.merge(table, on=ID)
    front = [ID, HIER_LEVEL, MODEL, CUTOFF, "window"]
    return table[front + [c for c in table.columns if c not in front]].sort_values(
        [ID, MODEL, CUTOFF], ignore_index=True
    )


def build_leaderboard(metrics_by_window: pd.DataFrame, parameters: dict[str, Any]) -> pd.DataFrame:
    """Average metrics over windows and rank models per series (champion = rank 1)."""
    run = RunConfig.from_params(parameters)
    board = select_champions(
        metrics_by_window.drop(columns=["window"]), run.metrics.primary, run.metrics.tie_breaker
    )
    champs = board.loc[board["is_champion"], MODEL].value_counts()
    logger.info("Champions by model: %s", champs.to_dict())
    return board
