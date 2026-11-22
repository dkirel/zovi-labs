"""Summary table, forecast plots and headline metrics (logged to MLflow via the catalog)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from forecasting import plotting
from forecasting.columns import HIER_LEVEL, ID, MODEL
from forecasting.config import RunConfig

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


def headline_metrics(
    summary: pd.DataFrame, leaderboard: pd.DataFrame, parameters: dict[str, Any]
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
    """History tail + champion forecast + interval bands for a configurable sample of series."""
    run = RunConfig.from_params(parameters)
    cfg = parameters.get("reporting") or {}
    ids = sorted(forecasts[ID].unique())
    explicit = [i for i in cfg.get("plot_series", []) if i in ids]
    rng = np.random.default_rng(int(cfg.get("plot_seed", 42)))
    remaining = [i for i in ids if i not in explicit]
    n = min(int(cfg.get("plot_sample_size", 6)), len(remaining))
    sample = explicit + sorted(rng.choice(remaining, size=n, replace=False).tolist() if n else [])
    champ = forecasts[forecasts["is_champion"] & forecasts[ID].isin(sample)]
    hist = history[history[ID].isin(sample)]
    figures = {}
    for uid in sample:  # plotting a handful of sampled series
        figures[f"{plotting.safe_name(uid)}.png"] = plotting.forecast_plot(
            hist[hist[ID] == uid],
            champ[champ[ID] == uid],
            title=f"{uid} ({run.dataset}, {run.frequency.name}, {run.features_tag})",
            history_tail=int(cfg.get("history_tail", 120)),
            band_levels=run.output.interval_levels,
        )
    return figures
