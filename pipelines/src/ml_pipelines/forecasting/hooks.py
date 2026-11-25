"""Project hooks."""

from __future__ import annotations

import logging
from typing import Any

import mlflow
from kedro.framework.hooks import hook_impl
from kedro.pipeline.node import Node

from ml_pipelines.forecasting.config import RunConfig
from ml_pipelines.forecasting.run_context import set_active_run

logger = logging.getLogger(__name__)


class RunContextHook:
    """Resolve the run config once per session; drive catalog paths and MLflow tags from it.

    ``after_context_created`` runs before the catalog is built, so the catalog's ``${run:...}``
    paths use the same dataset / frequency / feature mode as the nodes. Invalid parameters fail
    here, before any node runs.

    kedro-mlflow starts its run in ``before_pipeline_run``; tags are set on the first node so
    they land on that run regardless of hook ordering.
    """

    def __init__(self) -> None:
        self._run: RunConfig | None = None
        self._tagged = False

    @hook_impl
    def after_context_created(self, context: Any) -> None:
        self._run = RunConfig.from_params(context.params)
        set_active_run(self._run)
        self._tagged = False
        logger.info(
            "Run: dataset=%s frequency=%s features=%s hierarchy=%s",
            self._run.dataset,
            self._run.frequency.name,
            self._run.feature_names or "none",
            self._run.hierarchy.enabled,
        )
        for message in self._run.conformal_coverage_warnings():
            logger.warning("%s (raise intervals.conformal_windows in parameters.yml)", message)

    @hook_impl
    def before_node_run(self, node: Node) -> None:
        if self._tagged or self._run is None or mlflow.active_run() is None:
            return
        run = self._run
        mlflow.set_tags(
            {
                "dataset": run.dataset,
                "frequency": run.frequency.name,
                "use_features": str(run.has_features).lower(),
                "features": ",".join(run.feature_names) or "none",
                "hierarchy_enabled": str(run.hierarchy.enabled).lower(),
            }
        )
        self._tagged = True
