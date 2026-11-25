"""Matplotlib figures for diagnostics and forecasts (no forecasting-library imports)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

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


def safe_name(unique_id: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in unique_id)


__all__ = [
    "class_counts",
    "forecast_plot",
    "safe_name",
    "sbc_scatter",
    "strength_scatter",
]
