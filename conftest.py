"""Pytest setup for every project in the repo."""

import pytest


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Run the `postgres` tests on one worker: they share a database, and each one resets it."""
    for item in items:
        if item.get_closest_marker("postgres"):
            item.add_marker(pytest.mark.xdist_group("postgres"))
