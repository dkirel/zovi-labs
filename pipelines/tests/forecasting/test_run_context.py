from collections.abc import Iterator
from typing import Any

import pytest

from ml_pipelines.forecasting.config import RunConfig
from ml_pipelines.forecasting.run_context import active_run, partition, set_active_run


@pytest.fixture(autouse=True)
def _reset() -> Iterator[None]:
    set_active_run(None)
    yield
    set_active_run(None)


def test_partition_requires_an_active_run() -> None:
    with pytest.raises(RuntimeError, match="RunContextHook"):
        partition("partition")


def test_partition_values(make_params_fn: Any) -> None:
    set_active_run(RunConfig.from_params(make_params_fn(use_features=False)))
    assert partition("dataset") == "synthetic"
    assert partition("raw") == "synthetic/daily"
    assert partition("partition") == "synthetic/daily/univariate"
    assert active_run().dataset == "synthetic"
    with pytest.raises(ValueError, match="unknown"):
        partition("nope")


def test_hook_resolves_run_and_warns_on_conformal_coverage(
    make_params_fn: Any, caplog: pytest.LogCaptureFixture
) -> None:
    from types import SimpleNamespace

    from ml_pipelines.forecasting.hooks import RunContextHook

    params = make_params_fn()
    params["intervals"] = {"conformal_windows": 2}
    RunContextHook().after_context_created(SimpleNamespace(params=params))
    assert partition("partition") == "synthetic/daily/features"
    assert "conformal_windows >= 19" in caplog.text and "conformal_windows >= 4" in caplog.text
