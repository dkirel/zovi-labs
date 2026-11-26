"""Per-series diagnostics, feature-target correlations, model recommendations and plots."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.figure import Figure

from ml_pipelines.forecasting import plotting
from ml_pipelines.forecasting.columns import DS, HIER_LEVEL, ID, Y
from ml_pipelines.forecasting.config import RunConfig
from ml_pipelines.forecasting.diagnostics.series import diagnose_series

logger = logging.getLogger(__name__)


def _diag_params(parameters: dict[str, Any]) -> dict[str, Any]:
    return parameters.get("diagnostics") or {}


def compute_series_diagnostics(
    history: pd.DataFrame, ingestion_report: pd.DataFrame, parameters: dict[str, Any]
) -> pd.DataFrame:
    """One row per series: basics, demand pattern, STL strengths, stationarity, forecastability.

    These statistics are not vectorized by a library, so series are processed in parallel with
    joblib (the only per-series loop in the pipeline, as the spec allows).
    """
    run = RunConfig.from_params(parameters)
    cfg = _diag_params(parameters)
    sbc = cfg.get("sbc", {})
    kwargs = {
        "season_length": run.frequency.season_length,
        "outlier_z": float(cfg.get("outlier_z", 3.5)),
        "adi_threshold": float(sbc.get("adi_threshold", 1.32)),
        "cv2_threshold": float(sbc.get("cv2_threshold", 0.49)),
    }
    ordered = history.sort_values([ID, DS])
    groups = [(uid, g[DS].to_numpy(), g[Y].to_numpy(dtype=float)) for uid, g in ordered.groupby(ID)]
    rows = Parallel(n_jobs=run.n_jobs, batch_size="auto")(
        delayed(diagnose_series)(uid, ds, y, **kwargs) for uid, ds, y in groups
    )
    diag = pd.DataFrame(list(rows))
    levels = history[[ID, HIER_LEVEL]].drop_duplicates()
    report_cols = [ID, "leading_zeros_trimmed", "gaps_filled", "short_history"]
    diag = levels.merge(diag, on=ID).merge(
        ingestion_report[[c for c in report_cols if c in ingestion_report]], on=ID, how="left"
    )
    logger.info(
        "Diagnostics for %d series; demand classes: %s",
        len(diag),
        diag["sbc_class"].value_counts().to_dict(),
    )
    return diag


def compute_feature_correlations(history: pd.DataFrame, parameters: dict[str, Any]) -> pd.DataFrame:
    """Pearson correlation of each feature (at configured lags) with the target, per series.

    Vectorized with grouped shifts and grouped moments. Empty when there are no features.
    """
    run = RunConfig.from_params(parameters)
    cols = [ID, HIER_LEVEL, "feature", "lag", "correlation", "n_obs"]
    if not run.has_features:
        return pd.DataFrame({c: pd.Series(dtype=object) for c in cols})
    lags = _resolve_lags(_diag_params(parameters).get("correlation_lags", [0, 1, "auto"]), run)
    df = history.sort_values([ID, DS], ignore_index=True)
    out = []
    for feature in run.feature_names:  # loop over features × lags (config size), not series
        for lag in lags:
            x = df.groupby(ID)[feature].shift(lag) if lag else df[feature]
            frame = pd.DataFrame({ID: df[ID], "x": x, "y": df[Y]}).dropna()
            frame["xy"], frame["xx"], frame["yy"] = (
                frame["x"] * frame["y"],
                frame["x"] ** 2,
                frame["y"] ** 2,
            )
            m = frame.groupby(ID).agg(
                n=("x", "size"), x=("x", "mean"), y=("y", "mean"),
                xy=("xy", "mean"), xx=("xx", "mean"), yy=("yy", "mean"),
            )  # fmt: skip
            cov = m["xy"] - m["x"] * m["y"]
            var = (m["xx"] - m["x"] ** 2) * (m["yy"] - m["y"] ** 2)
            with np.errstate(invalid="ignore", divide="ignore"):
                corr = np.where(var > 1e-12, cov / np.sqrt(var.clip(lower=0)), np.nan)
            out.append(
                pd.DataFrame(
                    {
                        ID: m.index,
                        "feature": feature,
                        "lag": lag,
                        "correlation": corr,
                        "n_obs": m["n"],
                    }
                )
            )
    result = pd.concat(out, ignore_index=True)
    levels = history[[ID, HIER_LEVEL]].drop_duplicates()
    return levels.merge(result, on=ID)[cols]


def _resolve_lags(lags: list[Any], run: RunConfig) -> list[int]:
    resolved = [run.frequency.season_length if lag == "auto" else int(lag) for lag in lags]
    return sorted(set(resolved))


def recommend_models(
    diagnostics: pd.DataFrame, correlations: pd.DataFrame, parameters: dict[str, Any]
) -> pd.DataFrame:
    """Add ``recommended_families`` per series from rules in ``parameters_diagnostics.yml``."""
    run = RunConfig.from_params(parameters)
    cfg = _diag_params(parameters)
    rules = cfg.get("recommendations", {})
    th = cfg.get("thresholds", {})
    d = diagnostics.copy()
    short = d["length"] < float(th.get("short_series_seasons", 4)) * run.frequency.season_length
    noisy = d["spectral_entropy"].fillna(1.0) >= float(th.get("high_entropy", 0.95))
    seasonal = d["seasonal_strength"].fillna(0) >= float(th.get("seasonal_strength", 0.4))
    trended = d["trend_strength"].fillna(0) >= float(th.get("trend_strength", 0.4))
    sbc = d["sbc_class"]
    conditions = [
        short,
        sbc.eq("lumpy"),
        sbc.eq("intermittent"),
        sbc.eq("erratic"),
        noisy,
        seasonal & trended,
        seasonal,
        trended,
    ]
    keys = [
        "short",
        "lumpy",
        "intermittent",
        "erratic",
        "low_forecastability",
        "smooth_trend_seasonal",
        "smooth_seasonal",
        "smooth_trend",
    ]
    choices = [", ".join(rules.get(k, [])) for k in keys]
    d["recommendation_rule"] = np.select(conditions, keys, default="smooth")
    d["recommended_families"] = np.select(
        conditions, choices, default=", ".join(rules.get("smooth", []))
    )

    if run.has_features and not correlations.empty:
        thr = float(th.get("feature_correlation", 0.3))
        strong = (
            correlations.assign(abs_corr=correlations["correlation"].abs())
            .groupby(ID)["abs_corr"]
            .max()
            .ge(thr)
        )
        with_exog = d[ID].isin(strong.index[strong.to_numpy()])
        extra = ", ".join(rules.get("with_features", []))
        d.loc[with_exog, "recommended_families"] = (
            d.loc[with_exog, "recommended_families"] + (", " if extra else "") + extra
        )
        d["strong_feature_signal"] = with_exog
    d["recommended_families"] = (
        d["recommended_families"]
        .str.split(", ")
        .map(lambda fams: ", ".join(dict.fromkeys(f for f in fams if f)))
    )
    return d


def plot_diagnostics(diagnostics: pd.DataFrame, parameters: dict[str, Any]) -> dict[str, Figure]:
    sbc = _diag_params(parameters).get("sbc", {})
    return {
        "demand_pattern.png": plotting.sbc_scatter(
            diagnostics,
            float(sbc.get("adi_threshold", 1.32)),
            float(sbc.get("cv2_threshold", 0.49)),
        ),
        "trend_seasonal_strength.png": plotting.strength_scatter(diagnostics),
        "demand_class_counts.png": plotting.class_counts(diagnostics),
    }
