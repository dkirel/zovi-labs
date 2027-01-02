"""Pytest setup for every project in the repo."""

import pytest


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Run the `postgres` tests on one worker: they share a database, and each one resets it."""
    for item in items:
        if item.get_closest_marker("postgres"):
            item.add_marker(pytest.mark.xdist_group("postgres"))


@pytest.fixture(autouse=True)
def no_langfuse_keys(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Offline tests must never send traces, even if the developer's `.env` has real keys."""
    if not request.node.get_closest_marker("live"):
        # An empty variable wins over `.env`.
        monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")
