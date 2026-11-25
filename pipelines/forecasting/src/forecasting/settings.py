"""Kedro project settings."""

from forecasting.hooks import RunContextHook
from forecasting.run_context import partition

HOOKS = (RunContextHook(),)

CONFIG_LOADER_ARGS = {
    "base_env": "base",
    "default_run_env": "local",
    # ${run:dataset} / ${run:partition} in catalog.yml come from the resolved RunConfig
    "custom_resolvers": {"run": partition},
}
