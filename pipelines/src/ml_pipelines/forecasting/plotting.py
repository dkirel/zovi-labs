"""Matplotlib figures for diagnostics and forecasts (no forecasting-library imports)."""

from __future__ import annotations

from typing import cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from ml_pipelines.forecasting.columns import DS, YHAT, Y, hi_col, lo_col  # noqa: E402


def sbc_scatter(diag: pd.DataFrame, adi_threshold: float, cv2_threshold: float) -> Figure:
    fig, ax = plt.subplots(figsize=(7, 5))
    finite = diag[np.isfinite(diag["adi"]) & np.isfinite(diag["cv2"])]
    for cls, part in finite.groupby("sbc_class"):
        ax.scatter(part["adi"], part["cv2"], label=f"{cls} ({len(part)})", alpha=0.7, s=18)
    ax.axvline(adi_threshold, color="grey", ls="--", lw=1)
    ax.axhline(cv2_threshold, color="grey", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set(xlabel="ADI (log)", ylabel="CV²", title="Demand pattern (Syntetos-Boylan)")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def strength_scatter(diag: pd.DataFrame) -> Figure:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(diag["trend_strength"], diag["seasonal_strength"], alpha=0.7, s=18)
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Trend strength (STL)",
        ylabel="Seasonal strength (STL)",
        title="Trend vs seasonal strength",
    )
    fig.tight_layout()
    return fig


def class_counts(diag: pd.DataFrame) -> Figure:
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = diag["sbc_class"].value_counts().sort_index()
    ax.bar(counts.index.astype(str), counts.to_numpy())
    ax.set(ylabel="series", title="Series per demand class")
    fig.tight_layout()
    return fig


def forecast_plot(
    history: pd.DataFrame,
    forecast: pd.DataFrame,
    *,
    title: str,
    history_tail: int,
    band_levels: list[float],
) -> Figure:
    """History tail, champion forecast and interval bands for one series."""
    fig, ax = plt.subplots(figsize=(9, 4))
    hist = history.sort_values(DS).tail(history_tail)
    ax.plot(hist[DS], hist[Y], color="black", lw=1, label="history")
    fc = forecast.sort_values(DS)
    for i, lv in enumerate(sorted(band_levels, reverse=True)):
        if lo_col(lv) in fc and hi_col(lv) in fc:
            ax.fill_between(
                fc[DS],
                fc[lo_col(lv)],
                fc[hi_col(lv)],
                alpha=0.15 + 0.15 * i,
                color="tab:blue",
                lw=0,
                label=f"{lv:g}% interval",
            )
    model = fc["model"].iloc[0] if len(fc) else ""
    ax.plot(fc[DS], fc[YHAT], color="tab:blue", lw=1.5, label=f"forecast ({model})")
    ax.set(title=title, xlabel="", ylabel="y")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def backtest_plot(
    history: pd.DataFrame,
    forecasts: pd.DataFrame,
    *,
    title: str,
    history_tail: int = 120,
    period_origin: pd.Timestamp | None = None,
) -> Figure:
    """Plot a history lead-in and rolling-origin forecast windows with actual outcomes."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    hist = history.sort_values(DS)
    windows = forecasts.sort_values(["cutoff", DS])
    if not windows.empty:
        first_forecast = windows[DS].min()
        lead_in = hist.loc[hist[DS] < first_forecast].tail(history_tail)
        backtest_span = hist.loc[(hist[DS] >= first_forecast) & (hist[DS] <= windows[DS].max())]
        hist = pd.concat([lead_in, backtest_span], ignore_index=True)
    ax.plot(hist[DS], hist[Y], color="black", lw=1, label="actual")
    for window_no, (cutoff, window) in enumerate(windows.groupby("cutoff", sort=True), start=1):
        window = window.sort_values(DS)
        ax.plot(
            window[DS],
            window[YHAT],
            marker="o",
            ms=3,
            lw=1.5,
            label=f"forecast window {window_no}",
        )
        ax.scatter(
            window[DS],
            window[Y],
            marker="x",
            s=24,
            color="black",
            zorder=3,
            label="actual in forecast window" if window_no == 1 else None,
        )
        cutoff_date = cast(pd.Timestamp, cutoff)
        cutoff_x = float(mdates.date2num(cutoff_date.to_pydatetime()))
        ax.axvline(cutoff_x, color="grey", lw=0.8, ls=":")
    ax.set(title=title, xlabel="", ylabel="y")
    if period_origin is not None:
        origin = pd.Timestamp(period_origin)

        def period_label(value: float, _: float) -> str:
            timestamp = pd.Timestamp(mdates.num2date(value).replace(tzinfo=None))
            period = max(1, (timestamp - origin).days // 7 + 1)
            return f"W{period}"

        ax.xaxis.set_major_formatter(FuncFormatter(period_label))
        ax.set_xlabel("Kaggle week (calendar dates are not provided)")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def safe_name(unique_id: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in unique_id)


__all__ = [
    "class_counts",
    "backtest_plot",
    "forecast_plot",
    "safe_name",
    "sbc_scatter",
    "strength_scatter",
]
