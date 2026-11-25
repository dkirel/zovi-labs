"""Kedro project settings (shared by every pipeline family)."""

from ml_pipelines.forecasting.hooks import RunContextHook
from ml_pipelines.forecasting.run_context import partition

HOOKS = (RunContextHook(),)

CONFIG_LOADER_ARGS = {
    "base_env": "base",
    "default_run_env": "local",
    # ${run:...} in conf/base/forecasting/catalog.yml comes from the resolved forecasting RunConfig
    "custom_resolvers": {"run": partition},
}
