"""What one discovery run did."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DiscoveryReport:
    """Counts at each step, so that nothing is lost silently."""

    places: dict[str, int] = field(default_factory=dict)
    web_search_off: bool = False
    searches: int = 0
    searches_failed: int = 0
    pages_read: int = 0
    pages_skipped: int = 0
    leads_by_anchor: dict[str, int] = field(default_factory=dict)
    matching: dict[str, int] = field(default_factory=dict)
    shared_hosts: int = 0
    brands_created: int = 0
    candidates_created: int = 0
    stopped_early: str | None = None
