"""Project pipelines."""

from __future__ import annotations

from kedro.pipeline import Pipeline

from forecasting.pipelines import (
    data_ingestion,
    data_preparation,
    diagnostics,
    forecasting,
    model_evaluation,
    reporting,
)

ORDER = {
    "data_preparation": data_preparation,
    "data_ingestion": data_ingestion,
    "diagnostics": diagnostics,
    "model_evaluation": model_evaluation,
    "forecasting": forecasting,
    "reporting": reporting,
}


def register_pipelines() -> dict[str, Pipeline]:
    """Each pipeline runs alone (``kedro run -p <name>``); ``__default__`` runs them all."""
    pipelines = {name: module.create_pipeline() for name, module in ORDER.items()}
    default = Pipeline([])
    for p in pipelines.values():
        default += p
    pipelines["__default__"] = default
    return pipelines
