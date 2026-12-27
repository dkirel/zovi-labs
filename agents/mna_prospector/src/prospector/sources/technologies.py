"""Which website tool a third-party host belongs to, from an open technology catalogue."""

from __future__ import annotations

import re
import string
from collections import defaultdict
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import urlsplit

import httpx

from agents_common.schemas import StrictModel
from agents_common.utils.urls import registrable_domain
from prospector.config import TechnologiesConfig

# A script pattern that names a host and nothing after it, such as `\.example\.com/`.
_HOST_ONLY = re.compile(r"((?:[a-z0-9-]+\\\.)+[a-z]{2,})/?$", re.IGNORECASE)


class Technology(StrictModel):
    name: str
    category: str
    domains: list[str]


def download_technologies(
    config: TechnologiesConfig, transport: httpx.BaseTransport | None = None
) -> list[Technology]:
    """Read the catalogue, which is split into one file per first letter."""
    with httpx.Client(transport=transport, timeout=30, follow_redirects=True) as client:

        def read(name: str) -> dict[str, Any]:
            response = client.get(f"{config.url}/{name}.json")
            response.raise_for_status()
            return response.json()

        try:
            with ThreadPoolExecutor(max_workers=6) as pool:
                categories, *parts = pool.map(
                    read,
                    ["categories", *(f"technologies/{c}" for c in f"_{string.ascii_lowercase}")],
                )
        except (httpx.HTTPError, ValueError) as error:
            raise ValueError(f"could not download the technology catalogue: {error}") from error
    names = {key: category["name"] for key, category in categories.items()}
    unknown = set(config.categories) - set(names.values())
    if unknown:
        raise ValueError(f"the technology catalogue has no category {sorted(unknown)[0]!r}")
    catalogue = {name: entry for part in parts for name, entry in part.items()}
    return parse_technologies(catalogue, names, config.categories)


def parse_technologies(
    catalogue: Mapping[str, Mapping[str, Any]],
    category_names: Mapping[str, str],
    wanted: Iterable[str],
) -> list[Technology]:
    """Keep the wanted categories, with the domains that point to one tool only."""
    domains: dict[str, list[str]] = defaultdict(list)
    for domain, name in _owners(catalogue).items():
        domains[name].append(domain)
    order = list(wanted)
    technologies = []
    for name in sorted(domains):
        own = {category_names.get(str(key)) for key in catalogue[name].get("cats", [])}
        category = next((item for item in order if item in own), None)
        if category:
            technologies.append(
                Technology(name=name, category=category, domains=sorted(domains[name]))
            )
    return technologies


def _owners(catalogue: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """Give each domain to one tool, and leave out a domain that several could claim."""
    homes: dict[str, set[str]] = defaultdict(set)
    mentions: dict[str, set[str]] = defaultdict(set)
    for name, entry in catalogue.items():
        website = entry.get("website") or ""
        domain = registrable_domain(website) if website else None
        if domain:
            mentions[domain].add(name)
            if urlsplit(website).path in ("", "/"):
                homes[domain].add(name)
        for host in _script_hosts(entry):
            if script_domain := registrable_domain(host):
                mentions[script_domain].add(name)
    owners: dict[str, str] = {}
    for domain, claimants in mentions.items():
        label = domain.split(".")[0]
        namesakes = {name for name in claimants if re.sub(r"\W", "", name).lower() == label}
        for group in (namesakes, homes[domain], claimants):
            if len(group) == 1:
                owners[domain] = next(iter(group))
                break
    return owners


def _script_hosts(entry: Mapping[str, Any]) -> list[str]:
    patterns = entry.get("scriptSrc") or []
    if isinstance(patterns, str):
        patterns = [patterns]
    # Text after `\;` is a tag for the catalogue's own tools.
    found = (_HOST_ONLY.search(pattern.split("\\;")[0]) for pattern in patterns)
    return [match.group(1).replace("\\", "") for match in found if match]
