"""Kedro project settings."""

from typing import Any

from forecasting.hooks import MlflowRunTagsHook

HOOKS = (MlflowRunTagsHook(),)


def _features_tag(use_features: Any) -> str:
    """Catalog path segment for the feature mode: ``features`` or ``univariate``."""
    flag = str(use_features).strip().lower() not in {"false", "0", "no"}
    return "features" if flag else "univariate"


CONFIG_LOADER_ARGS = {
    "base_env": "base",
    "default_run_env": "local",
    "custom_resolvers": {"features_tag": _features_tag},
}
