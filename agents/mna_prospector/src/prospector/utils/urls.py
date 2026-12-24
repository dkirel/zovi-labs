"""URL and domain helpers."""

from __future__ import annotations

from collections.abc import Iterable
from urllib.parse import urlsplit, urlunsplit

from tld import get_fld


def _with_scheme(url: str) -> str:
    return url if "://" in url else f"https://{url}"


def host_of(url: str) -> str:
    try:
        return (urlsplit(_with_scheme(url)).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def registrable_domain(url: str) -> str | None:
    """`https://book.studio.co.uk/x` -> `studio.co.uk`. Uses the bundled public suffix list."""
    return get_fld(_with_scheme(url), fail_silently=True)


def host_matches(host: str, domains: Iterable[str]) -> bool:
    """True when `host` is one of `domains` or a subdomain of one."""
    return any(host == domain or host.endswith(f".{domain}") for domain in domains)


def url_matches(url: str, domains: Iterable[str]) -> bool:
    """True when the URL is on one of `domains` or a subdomain of one."""
    return host_matches(host_of(url), domains)


def normalize_url(url: str) -> str:
    """Drop fragments and default a missing scheme and path, so that one page has one URL."""
    parts = urlsplit(_with_scheme(url.strip()))
    return urlunsplit(
        (parts.scheme.lower(), parts.netloc.lower(), parts.path or "/", parts.query, "")
    )


def canonical_url(url: str) -> str:
    """Looser form for comparing pages: no scheme, `www.`, query or trailing slash."""
    parts = urlsplit(normalize_url(url))
    return f"{parts.netloc.removeprefix('www.')}{parts.path.rstrip('/')}"
