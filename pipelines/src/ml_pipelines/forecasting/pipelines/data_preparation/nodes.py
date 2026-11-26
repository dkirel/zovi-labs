"""Dataset source -> raw Parquet (target, features covering the horizon, series metadata)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from ml_pipelines.forecasting.config import RunConfig, loader_params
from ml_pipelines.forecasting.datasets.base import get_source

logger = logging.getLogger(__name__)


def load_source(parameters: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the configured dataset. Downloads (M5, Tourism) are cached under ``paths.raw_dir``."""
    run = RunConfig.from_params(parameters)
    dataset_params = loader_params(parameters, run)
    raw_dir = Path((parameters.get("paths") or {}).get("raw_dir", "data/01_raw"))
    data = get_source(run.dataset)(dataset_params, run, raw_dir)
    logger.info(
        "Loaded dataset %r: %d series, %d target rows, feature columns %s",
        run.dataset,
        data.series_meta.shape[0],
        len(data.target),
        [c for c in data.features.columns if c not in ("unique_id", "ds")],
    )
    return data.target, data.features, data.series_meta
