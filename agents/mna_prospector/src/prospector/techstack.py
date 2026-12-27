"""Match a site's third-party hosts against known tools. No model is involved."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from agents_common.utils.urls import registrable_domain
from prospector.sources.technologies import Technology


def scan_report(
    domain: str, pages: int, hosts: Iterable[str], tools: Mapping[str, Technology]
) -> str:
    """Findings as text that a claim can quote. `tools` is keyed by domain."""
    found: dict[str, tuple[Technology, str]] = {}
    for host in sorted(set(hosts)):
        tool = tools.get(registrable_domain(host) or "")
        if tool:
            found.setdefault(tool.name, (tool, host))
    lines = [f"Automated scan of {pages} stored page(s) from {domain}."]
    lines += [
        f"Detected {tool.name} ({tool.category}) through {host}." for tool, host in found.values()
    ]
    if not found:
        lines.append("No known tool was detected. That does not show that none is in use.")
    return "\n".join(lines)
