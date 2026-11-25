"""Per-series diagnostics (computed in parallel with joblib; these aren't library-vectorized)."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from scipy.signal import periodogram

SBC_CLASSES = ("smooth", "intermittent", "erratic", "lumpy")


def robust_outliers(y: np.ndarray, z: float) -> int:
    """Count points with robust z-score ``|y - median| / (1.4826 * MAD)`` above ``z``."""
    finite = y[np.isfinite(y)]
    if finite.size == 0:
        return 0
    med = np.median(finite)
    mad = 1.4826 * np.median(np.abs(finite - med))
    if mad == 0:
        return int(np.sum(finite != med)) if np.std(finite) > 0 else 0
    return int(np.sum(np.abs(finite - med) / mad > z))


def demand_pattern(
    y: np.ndarray, adi_threshold: float, cv2_threshold: float
) -> tuple[float, float, str]:
    """ADI, CV² of non-zero demand, and the Syntetos-Boylan class."""
    finite = y[np.isfinite(y)]
    nz = finite[finite != 0]
    if nz.size == 0:
        return float("inf"), float("nan"), "lumpy"
    adi = finite.size / nz.size
    cv2 = float((np.std(nz) / np.mean(nz)) ** 2) if np.mean(nz) != 0 else float("nan")
    intermittent = adi >= adi_threshold
    variable = cv2 >= cv2_threshold if np.isfinite(cv2) else False
    cls = {
        (False, False): "smooth",
        (True, False): "intermittent",
        (False, True): "erratic",
        (True, True): "lumpy",
    }[(bool(intermittent), bool(variable))]
    return float(adi), cv2, cls


def stl_strengths(y: np.ndarray, period: int) -> tuple[float, float]:
    """Trend and seasonal strength (Wang, Smith & Hyndman 2006) from an STL decomposition."""
    from statsmodels.tsa.seasonal import STL

    if period < 2 or y.size < 2 * period + 1 or np.nanstd(y) == 0:
        return float("nan"), float("nan")
    res = STL(y, period=period, robust=True).fit()
    resid, trend, seas = res.resid, res.trend, res.seasonal
    var_r = np.var(resid)
    trend_strength = max(0.0, 1 - var_r / np.var(trend + resid)) if np.var(trend + resid) else 0.0
    seas_strength = max(0.0, 1 - var_r / np.var(seas + resid)) if np.var(seas + resid) else 0.0
    return float(trend_strength), float(seas_strength)


def spectral(y: np.ndarray) -> tuple[float, float]:
    """Dominant period (from the periodogram) and normalized spectral entropy (0..1).

    Entropy near 1 means a flat spectrum (noise-like, hard to forecast).
    """
    if y.size < 4 or np.nanstd(y) == 0:
        return float("nan"), float("nan")
    freqs, power = periodogram(y, detrend="constant")
    freqs, power = freqs[1:], power[1:]
    if power.sum() <= 0:
        return float("nan"), float("nan")
    p = power / power.sum()
    entropy = float(-(p * np.log(p + 1e-300)).sum() / np.log(len(p))) if len(p) > 1 else 0.0
    dominant = float(1 / freqs[np.argmax(power)])
    return dominant, entropy


def tiled_variability(y: np.ndarray, width: int) -> tuple[float, float]:
    """Lumpiness (variance of tile variances) and stability (variance of tile means)."""
    width = max(width, 2)
    n_tiles = y.size // width
    if n_tiles < 2:
        return float("nan"), float("nan")
    tiles = y[: n_tiles * width].reshape(n_tiles, width)
    return float(np.var(tiles.var(axis=1))), float(np.var(tiles.mean(axis=1)))


def stationarity(y: np.ndarray) -> tuple[float, float]:
    """ADF and KPSS p-values (NaN when a test can't run)."""
    from statsmodels.tsa.stattools import adfuller, kpss

    if y.size < 10 or np.nanstd(y) == 0:
        return float("nan"), float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            adf_p = float(adfuller(y, autolag="AIC")[1])
        except Exception:
            adf_p = float("nan")
        try:
            kpss_p = float(kpss(y, regression="c", nlags="auto")[1])
        except Exception:
            kpss_p = float("nan")
    return adf_p, kpss_p


def diagnose_series(
    unique_id: str,
    ds: np.ndarray,
    y: np.ndarray,
    *,
    season_length: int,
    outlier_z: float,
    adi_threshold: float,
    cv2_threshold: float,
) -> dict[str, Any]:
    """All per-series diagnostics in one dict (one row of the diagnostics table)."""
    y = y.astype(float)
    finite = y[np.isfinite(y)]
    filled = np.where(np.isfinite(y), y, np.nanmean(y) if finite.size else 0.0)
    adi, cv2, sbc = demand_pattern(y, adi_threshold, cv2_threshold)
    trend_s, seas_s = stl_strengths(filled, season_length)
    dominant, entropy = spectral(filled)
    lumpiness, stability = tiled_variability(filled, season_length)
    adf_p, kpss_p = stationarity(filled)
    return {
        "unique_id": unique_id,
        "length": int(y.size),
        "start": ds.min() if ds.size else None,
        "end": ds.max() if ds.size else None,
        "pct_missing": float(np.mean(~np.isfinite(y))) if y.size else float("nan"),
        "pct_zeros": float(np.mean(finite == 0)) if finite.size else float("nan"),
        "outliers": robust_outliers(y, outlier_z),
        "adi": adi,
        "cv2": cv2,
        "sbc_class": sbc,
        "trend_strength": trend_s,
        "seasonal_strength": seas_s,
        "dominant_period": dominant,
        "adf_pvalue": adf_p,
        "kpss_pvalue": kpss_p,
        "lumpiness": lumpiness,
        "stability": stability,
        "spectral_entropy": entropy,
    }
