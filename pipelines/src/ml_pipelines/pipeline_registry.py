"""Project pipelines: one family per subpackage of ``ml_pipelines``."""

from __future__ import annotations

from collections.abc import Callable

from kedro.pipeline import Pipeline

from ml_pipelines.forecasting import pipelines as forecasting

#: family name -> factory returning that family's stages (stage name -> pipeline), in run order
FAMILIES: dict[str, Callable[[], dict[str, Pipeline]]] = {
    "forecasting": forecasting.create_pipelines,
}


def register_pipelines() -> dict[str, Pipeline]:
    """Register each family and each of its stages.

    ``kedro run -p <family>`` runs a whole family, ``kedro run -p <family>.<stage>`` one stage,
    and ``__default__`` runs every family.
    """
    pipelines: dict[str, Pipeline] = {}
    default = Pipeline([])
    for family, create in FAMILIES.items():
        whole = Pipeline([])
        for stage, pipeline in create().items():
            pipelines[f"{family}.{stage}"] = pipeline
            whole += pipeline
        pipelines[family] = whole
        default += whole
    pipelines["__default__"] = default
    return pipelines
