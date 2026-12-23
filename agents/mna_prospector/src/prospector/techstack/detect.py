"""Match a site's third-party hosts against known tools. No model is involved."""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import yaml

from prospector.sources.urls import host_matches

SIGNATURES = Path(__file__).with_name("signatures.yaml")


@lru_cache
def _signatures() -> dict[str, dict[str, list[str]]]:
    return yaml.safe_load(SIGNATURES.read_text(encoding="utf-8"))


def detect_tools(hosts: Iterable[str]) -> list[tuple[str, str, str]]:
    """Return (category, tool, matching host) for each recognized tool."""
    seen = sorted(set(hosts))
    found: list[tuple[str, str, str]] = []
    for category, tools in _signatures().items():
        for tool, domains in tools.items():
            match = next((host for host in seen if host_matches(host, domains)), None)
            if match:
                found.append((category, tool, match))
    return found


def scan_report(domain: str, pages: int, hosts: Iterable[str]) -> str:
    """Findings as text that a claim can quote."""
    found = detect_tools(hosts)
    lines = [f"Automated scan of {pages} stored page(s) from {domain}."]
    lines += [f"Detected {tool} ({category}) through {host}." for category, tool, host in found]
    if not found:
        lines.append("No known tool was detected. That does not show that none is in use.")
    return "\n".join(lines)
