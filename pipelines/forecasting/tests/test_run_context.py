from collections.abc import Iterator
from typing import Any

import pytest

from forecasting.config import RunConfig
from forecasting.run_context import active_run, partition, set_active_run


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
    assert partition("partition") == "synthetic/daily/univariate"
    assert active_run().dataset == "synthetic"
    with pytest.raises(ValueError, match="unknown"):
        partition("nope")
