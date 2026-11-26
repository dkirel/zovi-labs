from typing import Any

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from ml_pipelines.forecasting.diagnostics.series import (
    demand_pattern,
    diagnose_series,
    robust_outliers,
    spectral,
    stl_strengths,
    tiled_variability,
)
from ml_pipelines.forecasting.pipelines.diagnostics import nodes as n

RNG = np.random.default_rng(0)


@pytest.mark.parametrize(
    ("y", "expected"),
    [
        (np.full(50, 10.0) + RNG.normal(0, 0.5, 50), "smooth"),
        (np.tile([0, 0, 0, 5.0], 12), "intermittent"),
        (np.abs(RNG.normal(10, 15, 50)) + 0.1, "erratic"),
        (np.tile([0, 0, 0, 1.0, 0, 0, 0, 40.0], 6), "lumpy"),
    ],
)
def test_syntetos_boylan_classes(y: np.ndarray, expected: str) -> None:
    assert demand_pattern(y, 1.32, 0.49)[2] == expected


def test_outliers_and_strengths() -> None:
    t = np.arange(140)
    seasonal = 10 + 5 * np.sin(2 * np.pi * t / 7) + RNG.normal(0, 0.2, 140)
    y = seasonal.copy()
    y[50] = 100
    assert robust_outliers(y, 3.5) >= 1
    trend_s, seas_s = stl_strengths(seasonal, 7)
    assert seas_s > 0.9
    noise = RNG.normal(0, 1, 140)
    assert stl_strengths(noise, 7)[1] < 0.5
    period, entropy = spectral(seasonal)
    assert period == pytest.approx(7, rel=0.05)
    assert entropy < spectral(noise)[1]
    lumpiness, stability = tiled_variability(seasonal, 7)
    assert np.isfinite(lumpiness) and np.isfinite(stability)


def test_diagnose_series_handles_constant_and_short() -> None:
    row = diagnose_series(
        "x", pd.date_range("2024-01-01", periods=5).to_numpy(), np.zeros(5),
        season_length=7, outlier_z=3.5, adi_threshold=1.32, cv2_threshold=0.49,
    )  # fmt: skip
    assert row["sbc_class"] == "lumpy"
    assert np.isnan(row["adf_pvalue"]) and np.isnan(row["seasonal_strength"])


def _report(history: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {"unique_id": history["unique_id"].unique(), "leading_zeros_trimmed": 0, "gaps_filled": 0,
         "short_history": False}
    )  # fmt: skip


def test_compute_series_diagnostics_one_row_per_series(
    params: dict[str, Any], history: pd.DataFrame
) -> None:
    diag = n.compute_series_diagnostics(history, _report(history), params)
    assert len(diag) == history["unique_id"].nunique()
    expected = {"length", "pct_zeros", "outliers", "adi", "cv2", "sbc_class", "trend_strength",
                "seasonal_strength", "dominant_period", "adf_pvalue", "kpss_pvalue", "lumpiness",
                "stability", "spectral_entropy", "hier_level", "leading_zeros_trimmed"}  # fmt: skip
    assert expected <= set(diag.columns)


def test_feature_correlations(
    params: dict[str, Any], params_univariate: dict[str, Any], history: pd.DataFrame
) -> None:
    corr = n.compute_feature_correlations(history, params)
    assert set(corr["lag"]) == {0, 1, 7}
    lag0 = corr[corr["lag"] == 0]["correlation"]
    assert (lag0 > 0.1).mean() > 0.5  # promo lifts demand in the generator
    assert n.compute_feature_correlations(history, params_univariate).empty


def test_recommend_models_rules(params: dict[str, Any]) -> None:
    diag = pd.DataFrame(
        {
            "unique_id": ["short", "lumpy", "seasonal"],
            "length": [10, 400, 400],
            "sbc_class": ["smooth", "lumpy", "smooth"],
            "spectral_entropy": [0.5, 0.5, 0.5],
            "seasonal_strength": [0.0, 0.0, 0.8],
            "trend_strength": [0.0, 0.0, 0.0],
        }
    )
    corr = pd.DataFrame(
        {"unique_id": ["seasonal"], "feature": ["promo"], "lag": [0], "correlation": [0.9]}
    )
    out = n.recommend_models(diag, corr, params).set_index("unique_id")
    assert out.loc["short", "recommendation_rule"] == "short"
    assert "croston" in str(out.loc["lumpy", "recommended_families"])
    fams = str(out.loc["seasonal", "recommended_families"]).split(", ")
    assert fams[0] == "seasonal_naive" and "lgbm_global" in fams
    assert len(fams) == len(set(fams))  # no duplicates


def test_plot_diagnostics(params: dict[str, Any], history: pd.DataFrame) -> None:
    diag = n.compute_series_diagnostics(history, _report(history), params)
    figs = n.plot_diagnostics(diag, params)
    assert set(figs) == {
        "demand_pattern.png",
        "trend_seasonal_strength.png",
        "demand_class_counts.png",
    }
    assert all(isinstance(f, Figure) for f in figs.values())
