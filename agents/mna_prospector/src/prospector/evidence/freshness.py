"""Decide whether a claim is still current."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date


def is_stale(
    temporal_kind: str,
    topic: str,
    as_of: date | None,
    max_age_days: Mapping[str, int],
    today: date,
) -> bool:
    """A dated state goes stale. An event never does, and an undated page is handled apart."""
    if temporal_kind == "event" or as_of is None:
        return False
    limit = max_age_days.get(topic, max_age_days["default"])
    return (today - as_of).days > limit
