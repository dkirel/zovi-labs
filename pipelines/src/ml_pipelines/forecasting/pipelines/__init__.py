"""Forecasting stages, in run order. Each runs alone with ``kedro run -p forecasting.<stage>``."""

from __future__ import annotations

from kedro.pipeline import Pipeline

from ml_pipelines.forecasting.pipelines import (
    data_ingestion,
    data_preparation,
    diagnostics,
    forecasting,
    model_evaluation,
    reporting,
)

STAGES = {
    "data_preparation": data_preparation,
    "data_ingestion": data_ingestion,
    "diagnostics": diagnostics,
    "model_evaluation": model_evaluation,
    "forecasting": forecasting,
    "reporting": reporting,
}


def create_pipelines() -> dict[str, Pipeline]:
    """Stage name -> pipeline, in run order."""
    return {name: module.create_pipeline() for name, module in STAGES.items()}
