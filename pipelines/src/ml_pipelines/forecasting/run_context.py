"""The active run, resolved once per Kedro session, and the catalog resolver built on it.

Catalog paths and node logic must agree on dataset, frequency and feature mode. Both derive from
:class:`~ml_pipelines.forecasting.config.RunConfig`:
:class:`~ml_pipelines.forecasting.hooks.RunContextHook` resolves it from the session's final
parameters (``parameters*.yml`` + ``conf/local`` + ``--params``) and
the catalog reads its partition through the ``${run:...}`` resolver, so there is no second copy
of the run selectors to keep in sync.
"""

from __future__ import annotations

from ml_pipelines.forecasting.config import RunConfig

_ACTIVE: RunConfig | None = None


def set_active_run(run: RunConfig | None) -> None:
    global _ACTIVE
    _ACTIVE = run


def active_run() -> RunConfig:
    if _ACTIVE is None:
        raise RuntimeError(
            "No active forecasting run: the catalog's ${run:...} paths are resolved by "
            "ml_pipelines.forecasting.hooks.RunContextHook. Load the catalog through a "
            "KedroSession for this project (e.g. `kedro run`), with the project's settings.py "
            "hooks registered."
        )
    return _ACTIVE


def partition(part: str) -> str:
    """Catalog resolver ``${run:<part>}``.

    - ``dataset``: the dataset name
    - ``raw``: ``<dataset>/<frequency>``, the prepared raw frames. They depend on the run
      frequency (``frequency_overrides``, a horizon in source periods), so a monthly run must not
      overwrite what a daily run prepared (``SKIP_PREP`` reuses them). Downloads are cached once
      per dataset under ``paths.raw_dir`` regardless.
    - ``partition``: ``<dataset>/<frequency>/<features|univariate>``, where ``features`` means
      features are actually used (declared for the dataset and ``use_features`` is on)
    """
    run = active_run()
    if part == "dataset":
        return run.dataset
    if part == "raw":
        return f"{run.dataset}/{run.frequency.name}"
    if part == "partition":
        return f"{run.dataset}/{run.frequency.name}/{run.features_tag}"
    raise ValueError(f"unknown ${{run:...}} key {part!r}; use 'dataset', 'raw' or 'partition'")
