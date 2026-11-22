"""Project hooks."""

from __future__ import annotations

import logging
from typing import Any

import mlflow
from kedro.framework.hooks import hook_impl
from kedro.pipeline.node import Node

from forecasting.config import RunConfig

logger = logging.getLogger(__name__)


class MlflowRunTagsHook:
    """Tag the kedro-mlflow run with dataset, frequency and whether features were used.

    kedro-mlflow starts the run in ``before_pipeline_run``; tags are set on the first node so
    they land on that run regardless of hook ordering.
    """

    def __init__(self) -> None:
        self._params: dict[str, Any] | None = None
        self._tagged = False

    @hook_impl
    def after_context_created(self, context: Any) -> None:
        self._params = dict(context.params)
        self._tagged = False

    @hook_impl
    def before_node_run(self, node: Node) -> None:
        if self._tagged or self._params is None or mlflow.active_run() is None:
            return
        try:
            run = RunConfig.from_params(self._params)
        except Exception as exc:  # tagging must never break a run
            logger.warning("could not resolve run config for MLflow tags: %s", exc)
            return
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
