"""Summary table, forecast plots and headline metrics (logged to MLflow via the catalog)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from ml_pipelines.forecasting import plotting
from ml_pipelines.forecasting.columns import (
    CUTOFF,
    HIER_LEVEL,
    ID,
    MODEL,
    RECONCILIATION_METHOD,
)
from ml_pipelines.forecasting.config import ALL_LEVELS, NO_RECONCILIATION, RunConfig

logger = logging.getLogger(__name__)

BASELINE_MODEL = "seasonal_naive"


def build_summary(
    series_diagnostics: pd.DataFrame, leaderboard: pd.DataFrame, parameters: dict[str, Any]
) -> pd.DataFrame:
    """Per series: demand class, recommendations, champion, selection metric used, and the
    champion's primary metric vs the seasonal-naive baseline."""
    run = RunConfig.from_params(parameters)
    primary = run.metrics.primary
    champ = leaderboard.loc[
        leaderboard["is_champion"],
        [ID, MODEL, "selection_metric", primary, run.metrics.tie_breaker],
    ].rename(
        columns={
            MODEL: "champion_model",
            primary: f"champion_{primary}",
            run.metrics.tie_breaker: f"champion_{run.metrics.tie_breaker}",
        }
    )
    base = leaderboard.loc[leaderboard[MODEL] == BASELINE_MODEL, [ID, primary]].rename(
        columns={primary: f"{BASELINE_MODEL}_{primary}"}
    )
    diag_cols = [
        ID,
        HIER_LEVEL,
        "sbc_class",
        "recommended_families",
        "length",
        "pct_zeros",
        "seasonal_strength",
        "trend_strength",
        "spectral_entropy",
    ]
    summary = series_diagnostics[[c for c in diag_cols if c in series_diagnostics]].merge(
        champ, on=ID, how="left"
    )
    summary = summary.merge(base, on=ID, how="left")
    b, c = summary[f"{BASELINE_MODEL}_{primary}"], summary[f"champion_{primary}"]
    with np.errstate(divide="ignore", invalid="ignore"):
        summary[f"{primary}_gain_vs_{BASELINE_MODEL}"] = np.where(
            np.isfinite(b) & np.isfinite(c) & (b > 0), 1 - c / b, np.nan
        )
    summary["features_used"] = run.has_features
    return summary.sort_values(ID, ignore_index=True)


RECONCILIATION_SUMMARY_COLUMNS = [
    HIER_LEVEL,
    "n_series",
    "selection_metric",
    "best_method",
    "best_score",
    "none_score",
    "best_gain_vs_none",
    "selected_method",
    "selected_score",
    "selected_gain_vs_none",
]


def build_reconciliation_summary(
    reconciliation_leaderboard: pd.DataFrame, parameters: dict[str, Any]
) -> pd.DataFrame:
    """Per hierarchy level (and ``all``): the best reconciliation method and its gain over the
    unreconciled forecasts, next to the method selected for the forecasts."""
    run = RunConfig.from_params(parameters)
    board = reconciliation_leaderboard
    if board.empty:
        return pd.DataFrame({c: pd.Series(dtype=object) for c in RECONCILIATION_SUMMARY_COLUMNS})
    chosen = board.loc[board["is_selected"], RECONCILIATION_METHOD]
    selected = str(chosen.iloc[0]) if len(chosen) else NO_RECONCILIATION
    best = board.loc[board["is_best"]].set_index(HIER_LEVEL)
    none = board.loc[board[RECONCILIATION_METHOD] == NO_RECONCILIATION].set_index(HIER_LEVEL)
    sel = board.loc[board[RECONCILIATION_METHOD] == selected].set_index(HIER_LEVEL)
    out = pd.DataFrame(
        {
            "n_series": best["n_series"],
            "selection_metric": best["selection_metric"],
            "best_method": best[RECONCILIATION_METHOD],
            "best_score": best["selection_score"],
            "none_score": none["selection_score"].reindex(best.index),
            "best_gain_vs_none": best["gain_vs_none"],
            "selected_method": selected,
            "selected_score": sel["selection_score"].reindex(best.index),
            "selected_gain_vs_none": sel["gain_vs_none"].reindex(best.index),
        }
    ).reset_index()
    order = {name: i for i, name in enumerate([ALL_LEVELS, *run.hierarchy.level_names])}
    out = out.sort_values(HIER_LEVEL, key=lambda s: s.map(order).fillna(len(order)))
    return out[RECONCILIATION_SUMMARY_COLUMNS].reset_index(drop=True)


def _num(value: Any) -> float:
    return float(pd.to_numeric(value, errors="coerce"))


def headline_metrics(
    summary: pd.DataFrame,
    leaderboard: pd.DataFrame,
    reconciliation_summary: pd.DataFrame,
    parameters: dict[str, Any],
) -> dict[str, dict[str, float]]:
    """A few run-level numbers for MLflow (format: kedro-mlflow MlflowMetricsHistoryDataset)."""
    run = RunConfig.from_params(parameters)
    p, t = run.metrics.primary, run.metrics.tie_breaker

    def finite_mean(s: pd.Series) -> float:
        v = s.replace([np.inf, -np.inf], np.nan).dropna()
        return float(v.mean()) if len(v) else float("nan")

    metrics = {
        f"champion_mean_{p}": finite_mean(summary[f"champion_{p}"]),
        f"champion_mean_{t}": finite_mean(summary[f"champion_{t}"]),
        f"mean_{p}_gain_vs_{BASELINE_MODEL}": finite_mean(summary[f"{p}_gain_vs_{BASELINE_MODEL}"]),
        "n_series": float(summary[ID].nunique()),
        "n_series_metric_fallback": float((summary["selection_metric"] != p).sum()),
    }
    for model, count in leaderboard.loc[leaderboard["is_champion"], MODEL].value_counts().items():
        metrics[f"champion_share_{model}"] = float(count) / max(len(summary), 1)
    if not reconciliation_summary.empty:
        rows = reconciliation_summary.set_index(HIER_LEVEL)
        level = run.hierarchy.selection_level
        if level in rows.index:
            selected = rows.loc[level]
            metrics["reconciliation_selected_gain_vs_none"] = _num(
                selected["selected_gain_vs_none"]
            )
            metrics["reconciliation_selected_score"] = _num(selected["selected_score"])
        for lv, gain in rows["best_gain_vs_none"].items():
            metrics[f"reconciliation_best_gain_vs_none__{plotting.safe_name(str(lv))}"] = float(
                gain
            )
    return {k: {"value": v, "step": 0} for k, v in metrics.items() if np.isfinite(v)}


def combine_failures(
    backtest_failures: pd.DataFrame, forecast_failures: pd.DataFrame
) -> pd.DataFrame:
    frames = [f for f in (backtest_failures, forecast_failures) if not f.empty]
    if not frames:
        return backtest_failures.astype(str)
    return pd.concat(frames, ignore_index=True).astype(str)


def plot_forecasts(
    history: pd.DataFrame, forecasts: pd.DataFrame, parameters: dict[str, Any]
) -> dict[str, Figure]:
    """History tail + champion forecast + interval bands for a configurable sample of series.

    With the hierarchy enabled the sample is drawn per level (``plot_sample_size`` nodes from
    each level, seeded); the plotted forecast is the row marked ``is_champion`` (reconciled when
    a method was selected).
    """
    run = RunConfig.from_params(parameters)
    cfg = parameters.get("reporting") or {}
    rng = np.random.default_rng(int(cfg.get("plot_seed", 42)))
    size = int(cfg.get("plot_sample_size", 6))
    ids_by_level = forecasts.groupby(HIER_LEVEL)[ID].unique()
    all_ids = set(forecasts[ID])
    explicit = [i for i in cfg.get("plot_series", []) if i in all_ids]
    sample = list(explicit)
    for _, level_ids in ids_by_level.sort_index().items():  # one draw per level
        remaining = sorted(i for i in level_ids if i not in explicit)
        n = min(size, len(remaining))
        if n:
            sample += sorted(rng.choice(remaining, size=n, replace=False).tolist())
    champ = forecasts[forecasts["is_champion"] & forecasts[ID].isin(sample)]
    hist = history[history[ID].isin(sample)]
    levels = forecasts.drop_duplicates(ID).set_index(ID)[HIER_LEVEL]
    figures = {}
    for uid in sample:  # plotting a handful of sampled series
        rows = champ[champ[ID] == uid]
        method = rows[RECONCILIATION_METHOD].iloc[0] if len(rows) else NO_RECONCILIATION
        level = str(levels.get(uid, ""))
        suffix = f", {method}" if method != NO_RECONCILIATION else ""
        name = plotting.safe_name(uid)
        if run.hierarchy.enabled:
            name = f"{plotting.safe_name(level)}__{name}"
        figures[f"{name}.png"] = plotting.forecast_plot(
            hist[hist[ID] == uid],
            rows,
            title=f"{uid} ({run.dataset}, {run.frequency.name}, {run.features_tag}{suffix})",
            history_tail=int(cfg.get("history_tail", 120)),
            band_levels=run.output.interval_levels,
        )
    return figures


def plot_backtest_forecasts(
    history: pd.DataFrame,
    backtest_forecasts: pd.DataFrame,
    leaderboard: pd.DataFrame,
    reconciled_backtests: pd.DataFrame,
    reconciliation_leaderboard: pd.DataFrame,
    parameters: dict[str, Any],
) -> dict[str, Figure]:
    """Plot sampled champion forecasts against actuals for each rolling-origin backtest window."""
    run = RunConfig.from_params(parameters)
    cfg = parameters.get("reporting") or {}
    if backtest_forecasts.empty:
        return {}

    champions = leaderboard.loc[leaderboard["is_champion"], [ID, MODEL]]
    forecasts = backtest_forecasts.merge(champions, on=[ID, MODEL], how="inner")
    selected_rows = (
        reconciliation_leaderboard.loc[
            reconciliation_leaderboard["is_selected"], RECONCILIATION_METHOD
        ]
        if {"is_selected", RECONCILIATION_METHOD} <= set(reconciliation_leaderboard.columns)
        else pd.Series(dtype=str)
    )
    selected_method = str(selected_rows.iloc[0]) if len(selected_rows) else NO_RECONCILIATION
    if selected_method != NO_RECONCILIATION and not reconciled_backtests.empty:
        reconciled = reconciled_backtests.loc[
            reconciled_backtests[RECONCILIATION_METHOD] == selected_method
        ]
        if not reconciled.empty:
            forecasts = reconciled

    levels = forecasts.drop_duplicates(ID).set_index(ID)[HIER_LEVEL]
    rng = np.random.default_rng(int(cfg.get("plot_seed", 42)))
    size = int(cfg.get("plot_sample_size", 6))
    explicit = [uid for uid in cfg.get("plot_series", []) if uid in set(forecasts[ID])]
    sample = list(explicit)
    for _, ids in forecasts.groupby(HIER_LEVEL)[ID].unique().sort_index().items():
        remaining = sorted(uid for uid in ids if uid not in explicit)
        n = min(size, len(remaining))
        if n:
            sample.extend(sorted(rng.choice(remaining, size=n, replace=False).tolist()))

    figures: dict[str, Figure] = {}
    for uid in sample:
        rows = forecasts.loc[forecasts[ID] == uid].sort_values([CUTOFF, "ds"])
        if rows.empty:
            continue
        level = str(levels.get(uid, ""))
        name = plotting.safe_name(uid)
        if run.hierarchy.enabled:
            name = f"{plotting.safe_name(level)}__{name}"
        figures[f"{name}.png"] = plotting.backtest_plot(
            history.loc[history[ID] == uid],
            rows,
            title=f"{uid} ({run.dataset}, {run.frequency.name}) rolling backtests",
            history_tail=int(cfg.get("history_tail", 120)),
            period_origin=pd.Timestamp("2013-01-07") if run.dataset == "food_demand" else None,
        )
    return figures
